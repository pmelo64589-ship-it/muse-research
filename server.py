import asyncio
import base64
import hashlib
import hmac
import io
import os
import re
import secrets
import threading
import time
import warnings
from dataclasses import dataclass, field

import uvicorn
from ddgs import DDGS
from mcp.server.fastmcp import FastMCP, Image
from mcp.server.transport_security import TransportSecuritySettings
from PIL import Image as PILImage
from PIL import UnidentifiedImageError
from starlette.requests import Request
from starlette.responses import HTMLResponse, JSONResponse
from starlette.routing import Route


DEFAULT_PUBLIC_BASE_URL = "https://muse-research.onrender.com"

# Another domain may be used only after it is explicitly approved
# and added here in a reviewed code change.
APPROVED_PUBLIC_BASE_URLS = frozenset(
    {
        DEFAULT_PUBLIC_BASE_URL,
    }
)


def _validated_public_base_url() -> str:
    candidate = os.environ.get(
        "PUBLIC_BASE_URL",
        DEFAULT_PUBLIC_BASE_URL,
    ).rstrip("/")

    if candidate in APPROVED_PUBLIC_BASE_URLS:
        return candidate

    return DEFAULT_PUBLIC_BASE_URL


PUBLIC_BASE_URL = _validated_public_base_url()

CAPTURE_SESSION_TTL_SECONDS = 15 * 60
CAPTURE_IMAGE_TTL_SECONDS = 10 * 60
CAPTURE_CLEANUP_INTERVAL_SECONDS = 30
MAX_ACTIVE_CAPTURE_SESSIONS = 3
MAX_PHOTOS_PER_SESSION = 10
MAX_QUEUED_IMAGES_PER_SESSION = 3
MAX_IMAGE_BYTES = 8 * 1024 * 1024
MAX_IMAGE_DIMENSION = 12000
MAX_IMAGE_PIXELS = 40_000_000
CAPTURE_CLIP_TTL_SECONDS = 10 * 60
MAX_CLIPS_PER_SESSION = 5
MAX_QUEUED_CLIPS_PER_SESSION = 2
MAX_CLIP_BYTES = 16 * 1024 * 1024
# Enforced by the capture page (auto-stop). The server cannot verify
# duration without ffprobe; see v3-design.md for that tradeoff.
MAX_CLIP_SECONDS = 15
# Call companion (v4): the page sends a still every 4 seconds while
# the user has companion mode running during a voice call. Frames
# are capped separately from photos, only the latest few are kept,
# and they expire quickly so Muse never reacts to a stale frame.
CAPTURE_FRAME_TTL_SECONDS = 2 * 60
MAX_FRAMES_PER_SESSION = 200
MAX_QUEUED_FRAMES_PER_SESSION = 3
MAX_FRAME_BYTES = 1 * 1024 * 1024
COMPANION_FRAME_INTERVAL_SECONDS = 4
# Companion counts as active if a frame arrived this recently
# (about three missed intervals of slack for upload jitter).
COMPANION_ACTIVE_WINDOW_SECONDS = 12

CAPTURE_TOKEN_RE = re.compile(r"^[A-Za-z0-9_-]{43}$")
CAPTURE_ID_RE = re.compile(r"^[A-Za-z0-9_-]{20,64}$")

CAPTURE_SECURITY_HEADERS = {
    "Cache-Control": "no-store",
    "Content-Security-Policy": (
        "default-src 'none'; "
        "script-src 'unsafe-inline'; "
        "style-src 'unsafe-inline'; "
        "connect-src 'self'; "
        # blob: lets the page show the live/recorded clip preview.
        # It does not allow loading media from any network origin.
        "media-src blob:; "
        "base-uri 'none'; "
        "form-action 'none'; "
        "frame-ancestors 'none'"
    ),
    "Referrer-Policy": "no-referrer",
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "DENY",
    # Only this page may ask for camera/microphone, and only after
    # the user taps Record Clip (getUserMedia still prompts).
    "Permissions-Policy": "camera=(self), microphone=(self)",
}


@dataclass
class QueuedImage:
    data: bytes
    image_format: str
    expires_at: float
    # "photo" (user took it) or "frame" (companion snapshot).
    kind: str = "photo"
    queued_at: float = 0.0


@dataclass
class QueuedClip:
    data: bytes
    clip_format: str  # "webm" or "mp4"
    expires_at: float


@dataclass
class CaptureSession:
    token_hash: bytes
    session_expires_at: float
    photos_sent: int = 0
    queue: list[QueuedImage] = field(default_factory=list)
    clips_sent: int = 0
    clip_queue: list[QueuedClip] = field(default_factory=list)
    frames_sent: int = 0
    frame_queue: list[QueuedImage] = field(default_factory=list)
    companion_last_frame_at: float | None = None


_capture_sessions: dict[str, CaptureSession] = {}
_capture_lock = threading.Lock()
_capture_cleanup_started = False

# Only one phone-photo upload may read, decode, and store an image
# at a time. Additional concurrent uploads are rejected with 503.
_capture_upload_lock = asyncio.Lock()


def _cleanup_capture_sessions_locked(now: float) -> None:
    expired_ids = []

    for capture_id, session in _capture_sessions.items():
        # Each queued image expires on its own 10-minute clock.
        session.queue = [
            image for image in session.queue if now < image.expires_at
        ]
        session.clip_queue = [
            clip for clip in session.clip_queue if now < clip.expires_at
        ]
        session.frame_queue = [
            frame for frame in session.frame_queue
            if now < frame.expires_at
        ]

        # The session stops accepting uploads 15 minutes after
        # creation, but already-queued images stay retrievable
        # until they expire or are retrieved.
        if (
            now >= session.session_expires_at
            and not session.queue
            and not session.clip_queue
            and not session.frame_queue
        ):
            expired_ids.append(capture_id)

    for capture_id in expired_ids:
        del _capture_sessions[capture_id]


def _capture_cleanup_loop() -> None:
    while True:
        time.sleep(CAPTURE_CLEANUP_INTERVAL_SECONDS)
        with _capture_lock:
            _cleanup_capture_sessions_locked(time.time())


def _start_capture_cleanup_thread() -> None:
    global _capture_cleanup_started

    with _capture_lock:
        if _capture_cleanup_started:
            return
        _capture_cleanup_started = True

    thread = threading.Thread(
        target=_capture_cleanup_loop,
        name="capture-session-cleanup",
        daemon=True,
    )
    thread.start()


def _find_capture_by_token_locked(token: str) -> CaptureSession | None:
    if not CAPTURE_TOKEN_RE.fullmatch(token):
        return None

    supplied_hash = hashlib.sha256(token.encode("utf-8")).digest()

    for session in _capture_sessions.values():
        if hmac.compare_digest(supplied_hash, session.token_hash):
            return session

    return None


def _detect_image_format(data: bytes) -> str | None:
    if (
        len(data) >= 4
        and data.startswith(b"\xff\xd8\xff")
        and data.endswith(b"\xff\xd9")
    ):
        return "jpeg"

    if (
        len(data) >= 20
        and data.startswith(b"\x89PNG\r\n\x1a\n")
        and data.endswith(b"\x00\x00\x00\x00IEND\xaeB`\x82")
    ):
        return "png"

    if (
        len(data) >= 12
        and data[:4] == b"RIFF"
        and data[8:12] == b"WEBP"
        and int.from_bytes(data[4:8], "little") == len(data) - 8
    ):
        return "webp"

    return None


def _validate_image_data(data: bytes) -> str | None:
    """
    Return jpeg, png, or webp only if Pillow can genuinely decode
    the complete image. Return None for malformed, truncated,
    animated, oversized-dimension, or mismatched images.
    """
    detected_format = _detect_image_format(data)

    if detected_format is None:
        return None

    expected_pillow_format = {
        "jpeg": "JPEG",
        "png": "PNG",
        "webp": "WEBP",
    }[detected_format]

    PILImage.MAX_IMAGE_PIXELS = MAX_IMAGE_PIXELS

    try:
        with warnings.catch_warnings():
            warnings.simplefilter(
                "error",
                PILImage.DecompressionBombWarning,
            )

            # First pass: verify file structure and integrity.
            with PILImage.open(io.BytesIO(data)) as image:
                if image.format != expected_pillow_format:
                    return None

                width, height = image.size

                if (
                    width <= 0
                    or height <= 0
                    or width > MAX_IMAGE_DIMENSION
                    or height > MAX_IMAGE_DIMENSION
                    or width * height > MAX_IMAGE_PIXELS
                ):
                    return None

                if getattr(image, "is_animated", False):
                    return None

                if getattr(image, "n_frames", 1) != 1:
                    return None

                image.verify()

            # Pillow requires reopening after verify(). Second pass:
            # fully decode the pixels so truncated data is rejected.
            with PILImage.open(io.BytesIO(data)) as image:
                if image.format != expected_pillow_format:
                    return None

                image.load()

                if image.size != (width, height):
                    return None

    except (
        UnidentifiedImageError,
        OSError,
        ValueError,
        SyntaxError,
        PILImage.DecompressionBombError,
        PILImage.DecompressionBombWarning,
    ):
        return None

    return detected_format


_MP4_MAJOR_BRANDS = {
    b"isom", b"iso2", b"iso5", b"iso6", b"avc1",
    b"mp41", b"mp42", b"dash", b"M4V ", b"M4VH", b"M4VP",
}


def _detect_clip_format(data: bytes) -> str | None:
    """
    Container sniff only: WebM (EBML header) or MP4 (ftyp box with a
    known major brand). Without ffprobe/ffmpeg on the server this
    cannot verify codec, duration, or that the stream decodes; the
    byte limit, session caps, and client-side 15-second auto-stop
    bound the risk. See v3-design.md.
    """
    if len(data) >= 4 and data.startswith(b"\x1a\x45\xdf\xa3"):
        return "webm"

    if (
        len(data) >= 12
        and data[4:8] == b"ftyp"
        and data[8:12] in _MP4_MAJOR_BRANDS
    ):
        return "mp4"

    return None


mcp = FastMCP(
    "Muse Research",
    transport_security=TransportSecuritySettings(
        allowed_hosts=[
            "muse-research.onrender.com",
            "muse-research.onrender.com:*",
        ],
    ),
)


@mcp.tool()
async def search_web(query: str) -> dict:
    """Search DuckDuckGo and return up to five public web results."""
    query = query.strip()

    if not query or len(query) > 400:
        raise ValueError("Query must be between 1 and 400 characters.")

    try:
        results = await asyncio.to_thread(
            lambda: DDGS(timeout=8).text(
                query,
                region="us-en",
                safesearch="moderate",
                max_results=5,
            )
        )

        return {
            "query": query,
            "results": [
                {
                    "title": item.get("title", ""),
                    "url": item.get("href", ""),
                    "snippet": item.get("body", ""),
                }
                for item in (results or [])[:5]
            ],
        }
    except Exception as e:
        raise RuntimeError(f"Search error: {type(e).__name__}: {e}")


@mcp.tool()
def research_health() -> dict:
    """Return basic service status."""
    return {
        "service": "Muse Research",
        "status": "online",
        "research_tools_enabled": True,
        "tor_enabled": False,
    }


@mcp.tool()
def request_phone_photo() -> dict:
    """
    Create a phone-camera capture session link.

    The link stays usable for up to 10 photos, 5 short video
    clips (15 seconds each), and one call-companion run (a still
    every 4 seconds, up to 200 frames) over 15 minutes. The camera
    does not open until the user taps Open Camera, Record Clip, or
    Start Companion on the capture page and grants any permission
    Android or the browser requests; each picture/clip/frame then
    sends automatically. Companion sends no audio.
    """
    now = time.time()
    capture_id = secrets.token_urlsafe(18)
    capture_token = secrets.token_urlsafe(32)

    with _capture_lock:
        _cleanup_capture_sessions_locked(now)

        if len(_capture_sessions) >= MAX_ACTIVE_CAPTURE_SESSIONS:
            raise RuntimeError(
                "Too many active phone-photo requests. "
                "Wait for an existing request to expire."
            )

        while capture_id in _capture_sessions:
            capture_id = secrets.token_urlsafe(18)

        _capture_sessions[capture_id] = CaptureSession(
            token_hash=hashlib.sha256(
                capture_token.encode("utf-8")
            ).digest(),
            session_expires_at=now + CAPTURE_SESSION_TTL_SECONDS,
        )

    return {
        "capture_id": capture_id,
        # The token is in the fragment, so browsers do not send it
        # to the server when loading the capture page.
        "capture_url": f"{PUBLIC_BASE_URL}/capture#{capture_token}",
        "expires_in_seconds": CAPTURE_SESSION_TTL_SECONDS,
        "max_photos": MAX_PHOTOS_PER_SESSION,
        "max_clips": MAX_CLIPS_PER_SESSION,
        "max_clip_seconds": MAX_CLIP_SECONDS,
        "max_frames": MAX_FRAMES_PER_SESSION,
        "companion_frame_interval_seconds": (
            COMPANION_FRAME_INTERVAL_SECONDS
        ),
        "instructions": (
            "Open the capture link on your phone. Tap Open Camera "
            "for a photo, Record Clip for a video up to 15 seconds, "
            "or Start Companion during a voice call to send Muse a "
            "still every 4 seconds until you tap Stop. Each sends "
            "automatically. The link works for 15 minutes."
        ),
    }


@mcp.tool()
def phone_photo_status(capture_id: str) -> dict:
    """Check how many phone photos are queued for retrieval."""
    if not CAPTURE_ID_RE.fullmatch(capture_id):
        raise ValueError("Invalid capture_id.")

    now = time.time()

    with _capture_lock:
        _cleanup_capture_sessions_locked(now)
        session = _capture_sessions.get(capture_id)

        if session is None:
            return {
                "capture_id": capture_id,
                "status": "expired_or_not_found",
                "queued": 0,
                "queued_clips": 0,
                "queued_frames": 0,
                "companion_active": False,
                "frames_sent": 0,
            }

        # get_phone_photo returns the oldest of photo/frame; the
        # Image content type cannot carry a kind field, so status
        # reports which kind is next without breaking v3 clients.
        next_kind = None
        candidates = []
        if session.queue:
            candidates.append((session.queue[0].queued_at, "photo"))
        if session.frame_queue:
            candidates.append(
                (session.frame_queue[0].queued_at, "frame")
            )
        if candidates:
            next_kind = min(candidates)[1]

        companion_active = (
            session.companion_last_frame_at is not None
            and now - session.companion_last_frame_at
            <= COMPANION_ACTIVE_WINDOW_SECONDS
            and now < session.session_expires_at
        )

        return {
            "capture_id": capture_id,
            "status": (
                "ready"
                if session.queue
                or session.clip_queue
                or session.frame_queue
                else "waiting_for_photo"
            ),
            "queued": len(session.queue),
            "queued_clips": len(session.clip_queue),
            "queued_frames": len(session.frame_queue),
            "next_queued_kind": next_kind,
            "companion_active": companion_active,
            "frames_sent": session.frames_sent,
            "frames_remaining": max(
                0, MAX_FRAMES_PER_SESSION - session.frames_sent
            ),
            "companion_last_frame_seconds_ago": (
                max(
                    0,
                    int(now - session.companion_last_frame_at),
                )
                if session.companion_last_frame_at is not None
                else None
            ),
            "photos_sent": session.photos_sent,
            "photos_remaining": max(
                0, MAX_PHOTOS_PER_SESSION - session.photos_sent
            ),
            "clips_sent": session.clips_sent,
            "clips_remaining": max(
                0, MAX_CLIPS_PER_SESSION - session.clips_sent
            ),
            "session_expires_in_seconds": max(
                0, int(session.session_expires_at - now)
            ),
            "oldest_image_expires_in_seconds": (
                max(0, int(session.queue[0].expires_at - now))
                if session.queue
                else None
            ),
            "oldest_clip_expires_in_seconds": (
                max(0, int(session.clip_queue[0].expires_at - now))
                if session.clip_queue
                else None
            ),
            "oldest_frame_expires_in_seconds": (
                max(
                    0,
                    int(session.frame_queue[0].expires_at - now),
                )
                if session.frame_queue
                else None
            ),
        }


@mcp.tool()
def get_phone_photo(capture_id: str) -> Image:
    """
    Retrieve the oldest queued phone photo or companion frame.

    Companion frames (v4) share this tool so no new allowlist entry
    is needed; check phone_photo_status.next_queued_kind first if
    the distinction matters, since Image content carries no kind
    field. The server deletes its in-memory copy after verifying
    that FastMCP can convert it to MCP image content. Nothing is
    stored permanently.
    """
    if not CAPTURE_ID_RE.fullmatch(capture_id):
        raise ValueError("Invalid capture_id.")

    now = time.time()

    with _capture_lock:
        _cleanup_capture_sessions_locked(now)
        session = _capture_sessions.get(capture_id)

        if session is None:
            raise ValueError("Capture session expired or was not found.")

        if not session.queue and not session.frame_queue:
            raise ValueError("No phone photo is waiting yet.")

        # Oldest first across deliberate photos and companion
        # frames, so a photo taken mid-call is not starved by
        # frames and frames are not starved by photos.
        if session.frame_queue and (
            not session.queue
            or session.frame_queue[0].queued_at
            < session.queue[0].queued_at
        ):
            source_queue = session.frame_queue
        else:
            source_queue = session.queue

        queued = source_queue[0]
        image = Image(
            data=queued.data,
            format=queued.image_format,
        )

        # Verified with MCP SDK 1.30.0, the newest version allowed
        # by mcp>=1.12,<2. This confirms conversion before deleting
        # the only server copy.
        image.to_image_content()

        source_queue.pop(0)
        _cleanup_capture_sessions_locked(now)

    return image


@mcp.tool()
def get_phone_clip(capture_id: str) -> dict:
    """
    Retrieve the oldest queued phone video clip.

    MCP has no video content type comparable to Image, so the clip
    is returned base64-encoded in a dict (about 33% larger than
    the raw bytes; a 16 MB clip becomes roughly 21 MB of text).
    The client decodes it to a file and extracts frames locally.
    The server deletes its in-memory copy after encoding.
    """
    if not CAPTURE_ID_RE.fullmatch(capture_id):
        raise ValueError("Invalid capture_id.")

    now = time.time()

    with _capture_lock:
        _cleanup_capture_sessions_locked(now)
        session = _capture_sessions.get(capture_id)

        if session is None:
            raise ValueError("Capture session expired or was not found.")

        if not session.clip_queue:
            raise ValueError("No phone clip is waiting yet.")

        queued = session.clip_queue[0]
        encoded = base64.b64encode(queued.data).decode("ascii")

        # Verify the encoding round-trips before deleting the only
        # server copy, mirroring get_phone_photo's conversion check.
        if len(base64.b64decode(encoded)) != len(queued.data):
            raise RuntimeError("Clip encoding verification failed.")

        result = {
            "capture_id": capture_id,
            "format": queued.clip_format,
            "mime_type": (
                "video/webm" if queued.clip_format == "webm"
                else "video/mp4"
            ),
            "size_bytes": len(queued.data),
            "data_base64": encoded,
        }

        session.clip_queue.pop(0)
        _cleanup_capture_sessions_locked(now)

    return result


CAPTURE_PAGE = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta
    name="viewport"
    content="width=device-width, initial-scale=1, viewport-fit=cover"
  >
  <title>Send photos and clips to Muse</title>
  <style>
    :root {
      color-scheme: light dark;
      font-family:
        system-ui,
        -apple-system,
        BlinkMacSystemFont,
        "Segoe UI",
        sans-serif;
    }

    * {
      box-sizing: border-box;
    }

    body {
      margin: 0;
      padding: 24px 18px 40px;
      background: Canvas;
      color: CanvasText;
    }

    main {
      width: min(100%, 560px);
      margin: 0 auto;
    }

    h1 {
      margin: 0 0 12px;
      font-size: 1.8rem;
      line-height: 1.15;
    }

    p {
      line-height: 1.5;
    }

    .privacy {
      padding: 14px 16px;
      border: 1px solid GrayText;
      border-radius: 14px;
    }

    button {
      display: block;
      width: 100%;
      min-height: 56px;
      margin: 14px 0;
      padding: 14px 18px;
      border: 0;
      border-radius: 14px;
      font: inherit;
      font-size: 1.05rem;
      font-weight: 700;
      cursor: pointer;
    }

    button:disabled {
      cursor: not-allowed;
      opacity: 0.45;
    }

    #openCamera,
    #recordClip,
    #startCompanion,
    #retrySend,
    #retryClip {
      background: Highlight;
      color: HighlightText;
    }

    #retrySend[hidden],
    #retryClip[hidden],
    #stopClip[hidden],
    #stopCompanion[hidden],
    #preview[hidden],
    #companionPreview[hidden],
    #companionBar[hidden],
    #recording[hidden],
    #photoInput {
      display: none;
    }

    #stopClip,
    #stopCompanion {
      background: #b00020;
      color: #fff;
    }

    #stopCompanion {
      min-height: 72px;
      font-size: 1.25rem;
    }

    /* Persistent companion indicator: stays pinned at the top
       of the screen for the whole run so it cannot be missed. */
    #companionBar {
      position: sticky;
      top: 0;
      z-index: 10;
      margin: 0 0 14px;
      padding: 12px 16px;
      border-radius: 14px;
      background: #b00020;
      color: #fff;
      font-weight: 700;
      line-height: 1.4;
    }

    #preview,
    #companionPreview {
      width: 100%;
      border-radius: 14px;
      background: #000;
    }

    #recording {
      font-weight: 700;
      color: #b00020;
    }

    #status {
      min-height: 1.5em;
      font-weight: 600;
    }
  </style>
</head>
<body>
  <main>
    <h1>Send photos and clips to Muse</h1>

    <div id="companionBar" hidden>
      &#9679; Companion ON &mdash; Muse can see you.
      <span id="companionElapsed">0:00</span> elapsed,
      <span id="companionCount">0</span> frames sent.
      Tap Stop Companion to end it.
    </div>

    <p class="privacy">
      Your camera opens only after you tap
      <strong>Open Camera</strong>, <strong>Record Clip</strong>,
      or <strong>Start Companion</strong>.
      Each picture or clip sends to Muse automatically &mdash;
      there is no preview step. Clips record video and sound for
      up to 15 seconds, stop on their own, and you can stop early.
      <strong>Companion</strong> is for voice calls: it keeps your
      front camera on and sends Muse a still picture every
      4 seconds until you tap Stop or the link expires. It sends
      no sound (the call carries that). While it runs, whatever
      the camera sees goes to Muse, including other people and
      anything behind you. This link works for up to 10 photos,
      5 clips, and 200 companion frames for 15 minutes.
    </p>

    <input
      id="photoInput"
      type="file"
      accept="image/*"
      capture="environment"
    >

    <button id="openCamera" type="button" disabled>
      Open Camera
    </button>

    <button id="retrySend" type="button" hidden>
      Retry Sending
    </button>

    <button id="recordClip" type="button" disabled>
      Record Clip (up to 15 seconds)
    </button>

    <p id="recording" hidden>
      &#9679; Recording&hellip; <span id="countdown">15</span>s left
    </p>

    <video id="preview" hidden autoplay muted playsinline></video>

    <button id="stopClip" type="button" hidden>
      Stop and Send
    </button>

    <button id="retryClip" type="button" hidden>
      Retry Sending Clip
    </button>

    <button id="startCompanion" type="button" disabled>
      Start Companion (for voice calls)
    </button>

    <video
      id="companionPreview"
      hidden
      autoplay
      muted
      playsinline
    ></video>

    <button id="stopCompanion" type="button" hidden>
      Stop Companion
    </button>

    <p id="status" role="status" aria-live="polite">
      Checking this link...
    </p>
  </main>
  <script>
    const photoInput = document.getElementById("photoInput");
    const openCameraButton = document.getElementById("openCamera");
    const retryButton = document.getElementById("retrySend");
    const status = document.getElementById("status");

    const MAX_IMAGE_BYTES = 8 * 1024 * 1024;
    const MAX_IMAGE_DIMENSION = 1600;
    const TOKEN_PATTERN = /^[A-Za-z0-9_-]{43}$/;

    // The token arrives in the URL fragment, which browsers do not
    // send to the server. Remove it from the address bar immediately.
    const captureToken = window.location.hash.slice(1);
    history.replaceState(null, "", window.location.pathname);

    let pendingBlob = null;
    let sending = false;
    let sessionSecondsLeft = 15 * 60;

    function setStatus(message) {
      status.textContent = message;
    }

    async function validateCaptureToken() {
      if (!TOKEN_PATTERN.test(captureToken)) {
        setStatus("This photo link is invalid or has expired.");
        return;
      }

      try {
        const response = await fetch("/capture/validate", {
          method: "POST",
          headers: {
            "X-Capture-Token": captureToken
          }
        });

        if (!response.ok) {
          throw new Error("Invalid capture token");
        }

        const result = await response.json().catch(() => ({}));
        if (typeof result.session_expires_in_seconds === "number") {
          sessionSecondsLeft = result.session_expires_in_seconds;
        }
        openCameraButton.disabled = false;
        recordClipButton.disabled = false;
        startCompanionButton.disabled = false;
        setStatus(
          "Link ready. Tap Open Camera for a photo, Record " +
          "Clip for a short video, or Start Companion on a call."
        );
      } catch (error) {
        setStatus(
          "This photo link is invalid or expired. " +
          "Ask Muse for a new link."
        );
      }
    }

    async function prepareImage(file) {
      if (!window.createImageBitmap) {
        throw new Error("Image preparation is not supported");
      }

      let bitmap;

      try {
        bitmap = await createImageBitmap(file, {
          imageOrientation: "from-image"
        });
      } catch (error) {
        bitmap = await createImageBitmap(file);
      }

      try {
        const scale = Math.min(
          1,
          MAX_IMAGE_DIMENSION / Math.max(bitmap.width, bitmap.height)
        );

        const width = Math.max(1, Math.round(bitmap.width * scale));
        const height = Math.max(1, Math.round(bitmap.height * scale));

        const canvas = document.createElement("canvas");
        canvas.width = width;
        canvas.height = height;

        const context = canvas.getContext("2d");
        if (!context) {
          throw new Error("Canvas is not available");
        }

        context.drawImage(bitmap, 0, 0, width, height);

        const resized = await new Promise((resolve) => {
          canvas.toBlob(resolve, "image/jpeg", 0.85);
        });

        if (!resized) {
          throw new Error("Image could not be re-encoded");
        }

        // Re-encoding also removes EXIF and GPS metadata.
        return resized;
      } finally {
        bitmap.close();
      }
    }

    async function sendPending() {
      if (!pendingBlob || sending) {
        return;
      }

      sending = true;
      openCameraButton.disabled = true;
      retryButton.hidden = true;
      setStatus("Sending picture securely...");

      try {
        const response = await fetch("/capture/upload", {
          method: "POST",
          headers: {
            "Content-Type": pendingBlob.type || "image/jpeg",
            "X-Capture-Token": captureToken
          },
          body: pendingBlob
        });

        const result = await response.json().catch(() => ({}));

        if (!response.ok) {
          throw new Error(result.error || "Upload failed");
        }

        pendingBlob = null;

        if (result.photos_remaining > 0) {
          openCameraButton.textContent = "Take Another Photo";
          openCameraButton.disabled = false;
          setStatus(
            "Sent \u2713 (" + result.photos_sent + " of 10). " +
            "Tap Take Another Photo for another, or return to Muse."
          );
        } else {
          openCameraButton.hidden = true;
          setStatus(
            "Sent \u2713. That was the last photo for this link. " +
            "Return to Muse."
          );
        }
      } catch (error) {
        retryButton.hidden = false;
        openCameraButton.disabled = false;
        setStatus(
          "The picture could not be sent: " + error.message +
          " Tap Retry Sending to try again."
        );
      } finally {
        sending = false;
      }
    }

    openCameraButton.addEventListener("click", () => {
      photoInput.click();
    });

    retryButton.addEventListener("click", () => {
      sendPending();
    });

    photoInput.addEventListener("change", async () => {
      const file = photoInput.files && photoInput.files[0];

      if (!file) {
        return;
      }

      openCameraButton.disabled = true;
      retryButton.hidden = true;
      setStatus("Preparing picture...");

      try {
        const prepared = await prepareImage(file);

        if (prepared.size > MAX_IMAGE_BYTES) {
          openCameraButton.disabled = false;
          setStatus(
            "That picture is too large. Please take another."
          );
          return;
        }

        // Auto-send: no preview or Send tap. The user already
        // chose to open the camera and take this picture.
        pendingBlob = prepared;
        await sendPending();
      } catch (error) {
        openCameraButton.disabled = false;
        setStatus(
          "The picture could not be prepared safely. " +
          "Please take another and try again."
        );
      } finally {
        photoInput.value = "";
      }
    });

    // ---- Short video clips (v3) ----
    const recordClipButton = document.getElementById("recordClip");
    const stopClipButton = document.getElementById("stopClip");
    const retryClipButton = document.getElementById("retryClip");
    const preview = document.getElementById("preview");
    const recordingNote = document.getElementById("recording");
    const countdown = document.getElementById("countdown");

    const MAX_CLIP_BYTES = 16 * 1024 * 1024;
    const MAX_CLIP_MS = 15000;

    let mediaStream = null;
    let mediaRecorder = null;
    let clipChunks = [];
    let clipTimer = null;
    let countdownTimer = null;
    let pendingClip = null;
    let sendingClip = false;

    function pickClipMimeType() {
      const candidates = [
        "video/webm;codecs=vp9,opus",
        "video/webm;codecs=vp8,opus",
        "video/webm",
        "video/mp4"
      ];
      for (const type of candidates) {
        if (window.MediaRecorder &&
            MediaRecorder.isTypeSupported(type)) {
          return type;
        }
      }
      return "";
    }

    function stopTracks() {
      if (mediaStream) {
        mediaStream.getTracks().forEach((track) => track.stop());
        mediaStream = null;
      }
      preview.srcObject = null;
      preview.hidden = true;
      recordingNote.hidden = true;
      stopClipButton.hidden = true;
      if (clipTimer) { clearTimeout(clipTimer); clipTimer = null; }
      if (countdownTimer) {
        clearInterval(countdownTimer);
        countdownTimer = null;
      }
    }

    async function sendPendingClip() {
      if (!pendingClip || sendingClip) {
        return;
      }
      sendingClip = true;
      recordClipButton.disabled = true;
      openCameraButton.disabled = true;
      retryClipButton.hidden = true;
      setStatus("Sending clip securely...");

      try {
        const response = await fetch("/capture/upload-clip", {
          method: "POST",
          headers: {
            "Content-Type": pendingClip.type || "video/webm",
            "X-Capture-Token": captureToken
          },
          body: pendingClip
        });
        const result = await response.json().catch(() => ({}));
        if (!response.ok) {
          throw new Error(result.error || "Upload failed");
        }
        pendingClip = null;
        openCameraButton.disabled = false;
        if (result.clips_remaining > 0) {
          recordClipButton.textContent =
            "Record Another Clip (up to 15 seconds)";
          recordClipButton.disabled = false;
          setStatus(
            "Clip sent \u2713 (" + result.clips_sent + " of 5). " +
            "Record another, take a photo, or return to Muse."
          );
        } else {
          recordClipButton.hidden = true;
          setStatus(
            "Clip sent \u2713. That was the last clip for this " +
            "link. Return to Muse."
          );
        }
      } catch (error) {
        retryClipButton.hidden = false;
        recordClipButton.disabled = false;
        openCameraButton.disabled = false;
        setStatus(
          "The clip could not be sent: " + error.message +
          " Tap Retry Sending Clip to try again."
        );
      } finally {
        sendingClip = false;
      }
    }

    async function startClip() {
      if (!navigator.mediaDevices ||
          !navigator.mediaDevices.getUserMedia ||
          !window.MediaRecorder) {
        setStatus(
          "Video recording is not supported in this browser. " +
          "Photos still work."
        );
        return;
      }

      recordClipButton.disabled = true;
      openCameraButton.disabled = true;
      startCompanionButton.disabled = true;
      retryClipButton.hidden = true;
      setStatus("Asking for camera and microphone...");

      try {
        // Camera+mic open only here, after the tap, and Android/
        // the browser still shows its own permission prompt.
        mediaStream = await navigator.mediaDevices.getUserMedia({
          video: {
            facingMode: "user",
            width: { ideal: 1280, max: 1280 },
            height: { ideal: 720, max: 720 }
          },
          audio: true
        });
      } catch (error) {
        recordClipButton.disabled = false;
        openCameraButton.disabled = false;
        setStatus(
          "Camera/microphone permission was not granted, so " +
          "nothing recorded."
        );
        return;
      }

      preview.srcObject = mediaStream;
      preview.hidden = false;
      recordingNote.hidden = false;
      stopClipButton.hidden = false;
      clipChunks = [];

      const mimeType = pickClipMimeType();
      mediaRecorder = new MediaRecorder(mediaStream, {
        mimeType: mimeType || undefined,
        // ~6 Mbps video + 128 kbps audio stays under 8 Mbps;
        // 15 seconds at that rate is roughly 11-12 MB.
        videoBitsPerSecond: 6000000,
        audioBitsPerSecond: 128000
      });

      mediaRecorder.addEventListener("dataavailable", (event) => {
        if (event.data && event.data.size > 0) {
          clipChunks.push(event.data);
        }
      });

      mediaRecorder.addEventListener("stop", async () => {
        const type = mediaRecorder.mimeType || mimeType ||
          "video/webm";
        const clip = new Blob(clipChunks, { type: type });
        clipChunks = [];
        stopTracks();

        if (clip.size === 0) {
          recordClipButton.disabled = false;
          openCameraButton.disabled = false;
          setStatus("That clip was empty. Please try again.");
          return;
        }
        if (clip.size > MAX_CLIP_BYTES) {
          recordClipButton.disabled = false;
          openCameraButton.disabled = false;
          setStatus("That clip is too large. Please record again.");
          return;
        }

        // Auto-send, same as photos: no preview/Send tap. The
        // user chose to record and could stop it early.
        pendingClip = clip;
        await sendPendingClip();
      });

      mediaRecorder.start(1000);

      let secondsLeft = 15;
      countdown.textContent = String(secondsLeft);
      setStatus("Recording. Tap Stop and Send when you are done.");
      countdownTimer = setInterval(() => {
        secondsLeft -= 1;
        countdown.textContent = String(Math.max(0, secondsLeft));
      }, 1000);
      clipTimer = setTimeout(() => {
        if (mediaRecorder && mediaRecorder.state === "recording") {
          mediaRecorder.stop();
        }
      }, MAX_CLIP_MS);
    }

    recordClipButton.addEventListener("click", startClip);
    retryClipButton.addEventListener("click", sendPendingClip);
    stopClipButton.addEventListener("click", () => {
      if (mediaRecorder && mediaRecorder.state === "recording") {
        mediaRecorder.stop();
      }
    });


    // ---- Call companion (v4) ----
    // One tap starts it; the front camera stays on (video only,
    // no audio - the voice call carries sound) and a still is
    // sent every 4 seconds until Stop, page close, frame limit,
    // or session expiry. A pinned red indicator, elapsed timer,
    // frame count, and big Stop button stay on screen throughout.
    const startCompanionButton =
      document.getElementById("startCompanion");
    const stopCompanionButton =
      document.getElementById("stopCompanion");
    const companionBar = document.getElementById("companionBar");
    const companionElapsed =
      document.getElementById("companionElapsed");
    const companionCount =
      document.getElementById("companionCount");
    const companionPreview =
      document.getElementById("companionPreview");

    const COMPANION_INTERVAL_MS = 4000;
    const COMPANION_MAX_DIMENSION = 960;
    const COMPANION_MAX_FAILURES = 5;

    let companionStream = null;
    let companionTimer = null;
    let companionClockTimer = null;
    let companionStartedAt = 0;
    let companionFramesSent = 0;
    let companionSending = false;
    let companionFailures = 0;
    let companionLastVideoTime = -1;
    let companionFrozenTicks = 0;
    let wakeLock = null;

    function formatElapsed(ms) {
      const total = Math.floor(ms / 1000);
      const minutes = Math.floor(total / 60);
      const seconds = String(total % 60).padStart(2, "0");
      return minutes + ":" + seconds;
    }

    function stopCompanion(reason) {
      if (companionTimer) {
        clearInterval(companionTimer);
        companionTimer = null;
      }
      if (companionClockTimer) {
        clearInterval(companionClockTimer);
        companionClockTimer = null;
      }
      if (companionStream) {
        companionStream.getTracks().forEach((track) => track.stop());
        companionStream = null;
      }
      if (wakeLock) {
        wakeLock.release().catch(() => {});
        wakeLock = null;
      }
      companionPreview.srcObject = null;
      companionPreview.hidden = true;
      companionBar.hidden = true;
      stopCompanionButton.hidden = true;
      startCompanionButton.hidden = false;
      startCompanionButton.disabled = false;
      openCameraButton.disabled = false;
      recordClipButton.disabled = false;
      setStatus(reason);
    }

    async function sendCompanionFrame() {
      // Skip a tick rather than pile up uploads; the next frame
      // is only 4 seconds away and fresher anyway.
      if (!companionStream || companionSending) {
        return;
      }
      if (companionPreview.readyState < 2 ||
          companionPreview.videoWidth === 0) {
        return;
      }

      // If the browser froze the video (tab hidden, app
      // switched, screen locked), currentTime stops advancing.
      // Do not send the same frozen frame over and over.
      if (companionPreview.currentTime ===
          companionLastVideoTime) {
        companionFrozenTicks += 1;
        if (companionFrozenTicks === 3) {
          setStatus(
            "Companion is on but the camera picture looks " +
            "paused (page hidden or screen locked?). Frames " +
            "resume when this page is visible again."
          );
        }
        return;
      }
      companionFrozenTicks = 0;
      companionLastVideoTime = companionPreview.currentTime;

      const scale = Math.min(
        1,
        COMPANION_MAX_DIMENSION /
          Math.max(
            companionPreview.videoWidth,
            companionPreview.videoHeight
          )
      );
      const canvas = document.createElement("canvas");
      canvas.width = Math.max(
        1, Math.round(companionPreview.videoWidth * scale)
      );
      canvas.height = Math.max(
        1, Math.round(companionPreview.videoHeight * scale)
      );
      const context = canvas.getContext("2d");
      if (!context) {
        return;
      }
      context.drawImage(
        companionPreview, 0, 0, canvas.width, canvas.height
      );

      // Canvas JPEG has no EXIF/GPS by construction.
      const blob = await new Promise((resolve) => {
        canvas.toBlob(resolve, "image/jpeg", 0.7);
      });
      if (!blob) {
        return;
      }

      companionSending = true;
      try {
        const response = await fetch("/capture/upload", {
          method: "POST",
          headers: {
            "Content-Type": "image/jpeg",
            "X-Capture-Token": captureToken,
            "X-Capture-Kind": "frame"
          },
          body: blob
        });
        const result = await response.json().catch(() => ({}));
        if (response.status === 410) {
          stopCompanion(
            "Companion stopped: " +
            (result.error || "this link has expired.")
          );
          return;
        }
        if (!response.ok) {
          // 503 (another upload busy) and transient errors just
          // drop this frame; only repeated failure stops the run.
          throw new Error(result.error || "Upload failed");
        }
        companionFailures = 0;
        companionFramesSent = result.frames_sent;
        companionCount.textContent = String(companionFramesSent);
      } catch (error) {
        companionFailures += 1;
        if (companionFailures >= COMPANION_MAX_FAILURES) {
          stopCompanion(
            "Companion stopped: frames could not be sent (" +
            error.message + ")."
          );
        }
      } finally {
        companionSending = false;
      }
    }

    async function startCompanion() {
      if (!navigator.mediaDevices ||
          !navigator.mediaDevices.getUserMedia) {
        setStatus(
          "Camera is not supported in this browser. " +
          "Photos still work."
        );
        return;
      }

      startCompanionButton.disabled = true;
      openCameraButton.disabled = true;
      recordClipButton.disabled = true;
      setStatus("Asking for camera...");

      try {
        // Video only: the voice call carries audio, and asking
        // for the microphone here could fight the call for it.
        companionStream =
          await navigator.mediaDevices.getUserMedia({
            video: {
              facingMode: "user",
              width: { ideal: 1280, max: 1280 },
              height: { ideal: 720, max: 720 }
            },
            audio: false
          });
      } catch (error) {
        startCompanionButton.disabled = false;
        openCameraButton.disabled = false;
        recordClipButton.disabled = false;
        setStatus(
          "Camera permission was not granted, so companion " +
          "did not start."
        );
        return;
      }

      // Best effort: keep the screen awake so frames keep
      // flowing during the call. Failure is not fatal.
      if (navigator.wakeLock) {
        try {
          wakeLock = await navigator.wakeLock.request("screen");
        } catch (error) {
          wakeLock = null;
        }
      }

      companionPreview.srcObject = companionStream;
      companionPreview.hidden = false;
      companionBar.hidden = false;
      stopCompanionButton.hidden = false;
      startCompanionButton.hidden = true;
      companionStartedAt = Date.now();
      companionFramesSent = 0;
      companionFailures = 0;
      companionFrozenTicks = 0;
      companionLastVideoTime = -1;
      companionCount.textContent = "0";
      companionElapsed.textContent = "0:00";
      setStatus(
        "Companion on. Muse gets a still every 4 seconds. " +
        "Tap Stop Companion anytime to end it."
      );

      companionClockTimer = setInterval(() => {
        const elapsed = Date.now() - companionStartedAt;
        companionElapsed.textContent = formatElapsed(elapsed);
        if (elapsed / 1000 >= sessionSecondsLeft) {
          stopCompanion(
            "Companion stopped: this link's 15 minutes are up. " +
            "Ask Muse for a new link to continue."
          );
        }
      }, 1000);

      sendCompanionFrame();
      companionTimer = setInterval(
        sendCompanionFrame, COMPANION_INTERVAL_MS
      );
    }

    startCompanionButton.addEventListener(
      "click", startCompanion
    );
    stopCompanionButton.addEventListener("click", () => {
      stopCompanion(
        "Companion stopped. Muse no longer sees you. " +
        companionFramesSent + " frames were sent."
      );
    });

    // Closing/navigating away stops the camera tracks. Hiding
    // the page does NOT stop companion by design (Paul switches
    // to the Muse app for the call), but Android/Chrome may
    // pause or freeze the video while hidden - the frozen-frame
    // check above handles that, and Android shows its own
    // camera-in-use indicator meanwhile. This needs a real
    // on-device test; see v4-design.md.
    window.addEventListener("pagehide", () => {
      if (companionStream) {
        companionStream.getTracks().forEach((track) => track.stop());
        companionStream = null;
      }
    });
    document.addEventListener("visibilitychange", () => {
      if (!companionStream) {
        return;
      }
      if (document.hidden) {
        setStatus(
          "Companion still on. If the browser pauses the " +
          "camera while this page is hidden, frames resume " +
          "when you come back."
        );
      } else {
        companionFrozenTicks = 0;
        setStatus("Companion on. Muse can see you again.");
      }
    });

    validateCaptureToken();
  </script>
</body>
</html>
"""


async def health(request: Request):
    return JSONResponse(
        {
            "service": "Muse Research",
            "status": "online",
            "research_tools_enabled": True,
            "tor_enabled": False,
        }
    )


def _capture_error(message: str, status_code: int) -> JSONResponse:
    return JSONResponse(
        {"error": message},
        status_code=status_code,
        headers=CAPTURE_SECURITY_HEADERS,
    )


def _capture_session_for_request(
    request: Request,
) -> CaptureSession | None:
    token = request.headers.get("x-capture-token", "")
    now = time.time()

    with _capture_lock:
        _cleanup_capture_sessions_locked(now)
        return _find_capture_by_token_locked(token)


async def capture_page(request: Request):
    return HTMLResponse(
        CAPTURE_PAGE,
        headers=CAPTURE_SECURITY_HEADERS,
    )


def _capture_upload_blocker(
    session: CaptureSession,
    kind: str = "photo",
) -> JSONResponse | None:
    """Return an error if this session cannot take a photo/frame."""
    if time.time() >= session.session_expires_at:
        return _capture_error(
            "This photo link has expired. Ask Muse for a new link.",
            410,
        )

    if kind == "frame":
        # No queue-full error for frames: the queue keeps only the
        # latest few and drops older unretrieved frames instead.
        if session.frames_sent >= MAX_FRAMES_PER_SESSION:
            return _capture_error(
                "This link has reached its companion frame limit. "
                "Ask Muse for a new link.",
                410,
            )
        return None

    if session.photos_sent >= MAX_PHOTOS_PER_SESSION:
        return _capture_error(
            "This link has reached its 10-photo limit. "
            "Ask Muse for a new link.",
            410,
        )

    if len(session.queue) >= MAX_QUEUED_IMAGES_PER_SESSION:
        return _capture_error(
            "Muse has not picked up the last photos yet. "
            "Wait a moment and try again.",
            409,
        )

    return None


def _capture_clip_blocker(
    session: CaptureSession,
) -> JSONResponse | None:
    """Return an error response if this session cannot take a clip."""
    if time.time() >= session.session_expires_at:
        return _capture_error(
            "This link has expired. Ask Muse for a new link.",
            410,
        )

    if session.clips_sent >= MAX_CLIPS_PER_SESSION:
        return _capture_error(
            "This link has reached its 5-clip limit. "
            "Ask Muse for a new link.",
            410,
        )

    if len(session.clip_queue) >= MAX_QUEUED_CLIPS_PER_SESSION:
        return _capture_error(
            "Muse has not picked up the last clips yet. "
            "Wait a moment and try again.",
            409,
        )

    return None


async def capture_validate(request: Request):
    session = _capture_session_for_request(request)

    if session is None:
        return _capture_error(
            "This link is invalid or has expired.",
            404,
        )

    if time.time() >= session.session_expires_at:
        return _capture_error(
            "This link has expired. Ask Muse for a new link.",
            410,
        )

    return JSONResponse(
        {
            "status": "ready",
            "photos_sent": session.photos_sent,
            "photos_remaining": max(
                0, MAX_PHOTOS_PER_SESSION - session.photos_sent
            ),
            "clips_sent": session.clips_sent,
            "clips_remaining": max(
                0, MAX_CLIPS_PER_SESSION - session.clips_sent
            ),
            "frames_sent": session.frames_sent,
            "frames_remaining": max(
                0, MAX_FRAMES_PER_SESSION - session.frames_sent
            ),
            "session_expires_in_seconds": max(
                0, int(session.session_expires_at - time.time())
            ),
            "companion_frame_interval_seconds": (
                COMPANION_FRAME_INTERVAL_SECONDS
            ),
        },
        headers=CAPTURE_SECURITY_HEADERS,
    )


def _capture_kind(request: Request) -> str | None:
    """
    Companion frames reuse POST /capture/upload with an
    X-Capture-Kind: frame header instead of adding a new public
    route: same token check, same single-upload lock, same Pillow
    validation, one less exact-route bypass to audit. A missing
    header means "photo", so v3 pages/clients keep working.
    """
    kind = request.headers.get("x-capture-kind", "photo")
    return kind if kind in ("photo", "frame") else None


async def _capture_upload_inner(request: Request, kind: str):
    # Revalidate after acquiring the upload lock and before reading
    # the request body.
    session = _capture_session_for_request(request)

    if session is None:
        return _capture_error(
            "This photo link is invalid or has expired.",
            404,
        )

    blocker = _capture_upload_blocker(session, kind)
    if blocker is not None:
        return blocker

    max_bytes = (
        MAX_FRAME_BYTES if kind == "frame" else MAX_IMAGE_BYTES
    )
    content_length = request.headers.get("content-length")

    if content_length is not None:
        try:
            declared_bytes = int(content_length)
        except ValueError:
            return _capture_error("Invalid Content-Length.", 400)

        if declared_bytes < 0:
            return _capture_error("Invalid Content-Length.", 400)

        if declared_bytes > max_bytes:
            return _capture_error(
                "The uploaded image is too large.",
                413,
            )

    chunks = []
    total_bytes = 0

    async for chunk in request.stream():
        total_bytes += len(chunk)

        if total_bytes > max_bytes:
            return _capture_error(
                "The uploaded image is too large.",
                413,
            )

        chunks.append(chunk)

    image_data = b"".join(chunks)

    # Decode in a worker thread so image validation does not block
    # the MCP server's event loop. The upload lock remains held during
    # decoding, preventing another upload from using memory meanwhile.
    image_format = await asyncio.to_thread(
        _validate_image_data,
        image_data,
    )

    if image_format is None:
        return _capture_error(
            "Only complete, valid JPEG, PNG, or WebP images "
            "are accepted.",
            415,
        )

    token = request.headers.get("x-capture-token", "")
    now = time.time()

    with _capture_lock:
        _cleanup_capture_sessions_locked(now)
        session = _find_capture_by_token_locked(token)

        if session is None:
            return _capture_error(
                "This photo link is invalid or has expired.",
                404,
            )

        blocker = _capture_upload_blocker(session, kind)
        if blocker is not None:
            return blocker

        if kind == "frame":
            session.frame_queue.append(
                QueuedImage(
                    data=image_data,
                    image_format=image_format,
                    expires_at=now + CAPTURE_FRAME_TTL_SECONDS,
                    kind="frame",
                    queued_at=now,
                )
            )
            # Keep only the latest frames; older unretrieved
            # frames are dropped (deleted) so Muse reacts to
            # what is happening now, not a backlog.
            del session.frame_queue[
                :-MAX_QUEUED_FRAMES_PER_SESSION
            ]
            session.frames_sent += 1
            # Frame uploads double as the companion heartbeat.
            session.companion_last_frame_at = now
            frames_sent = session.frames_sent
            photos_sent = session.photos_sent
        else:
            session.queue.append(
                QueuedImage(
                    data=image_data,
                    image_format=image_format,
                    expires_at=now + CAPTURE_IMAGE_TTL_SECONDS,
                    kind="photo",
                    queued_at=now,
                )
            )
            session.photos_sent += 1
            photos_sent = session.photos_sent
            frames_sent = session.frames_sent

    return JSONResponse(
        {
            "status": "received",
            "kind": kind,
            "photos_sent": photos_sent,
            "photos_remaining": (
                MAX_PHOTOS_PER_SESSION - photos_sent
            ),
            "frames_sent": frames_sent,
            "frames_remaining": (
                MAX_FRAMES_PER_SESSION - frames_sent
            ),
            "message": (
                "Received. It will be deleted after Muse "
                "retrieves it or when it expires."
            ),
        },
        headers=CAPTURE_SECURITY_HEADERS,
    )


async def capture_upload(request: Request):
    kind = _capture_kind(request)
    if kind is None:
        return _capture_error("Invalid X-Capture-Kind.", 400)

    # Validate the session token before considering the upload slot.
    session = _capture_session_for_request(request)

    if session is None:
        return _capture_error(
            "This photo link is invalid or has expired.",
            404,
        )

    blocker = _capture_upload_blocker(session, kind)
    if blocker is not None:
        return blocker

    # Reject instead of queueing so concurrent uploads cannot pile up
    # request bodies or decoded images in memory. When the lock is
    # free, acquire() completes without yielding to the event loop,
    # so no other upload can interleave between the check and the
    # acquisition.
    if _capture_upload_lock.locked():
        return _capture_error(
            "Another photo upload is already in progress. "
            "Please retry in a few seconds.",
            503,
        )

    await _capture_upload_lock.acquire()

    try:
        return await _capture_upload_inner(request, kind)
    finally:
        _capture_upload_lock.release()


async def _capture_upload_clip_inner(request: Request):
    session = _capture_session_for_request(request)

    if session is None:
        return _capture_error(
            "This link is invalid or has expired.",
            404,
        )

    blocker = _capture_clip_blocker(session)
    if blocker is not None:
        return blocker

    content_length = request.headers.get("content-length")

    if content_length is not None:
        try:
            declared_bytes = int(content_length)
        except ValueError:
            return _capture_error("Invalid Content-Length.", 400)

        if declared_bytes < 0:
            return _capture_error("Invalid Content-Length.", 400)

        if declared_bytes > MAX_CLIP_BYTES:
            return _capture_error(
                "The uploaded clip is too large.",
                413,
            )

    chunks = []
    total_bytes = 0

    async for chunk in request.stream():
        total_bytes += len(chunk)

        if total_bytes > MAX_CLIP_BYTES:
            return _capture_error(
                "The uploaded clip is too large.",
                413,
            )

        chunks.append(chunk)

    clip_data = b"".join(chunks)
    clip_format = _detect_clip_format(clip_data)

    if clip_format is None:
        return _capture_error(
            "Only WebM or MP4 video clips are accepted.",
            415,
        )

    token = request.headers.get("x-capture-token", "")
    now = time.time()

    with _capture_lock:
        _cleanup_capture_sessions_locked(now)
        session = _find_capture_by_token_locked(token)

        if session is None:
            return _capture_error(
                "This link is invalid or has expired.",
                404,
            )

        blocker = _capture_clip_blocker(session)
        if blocker is not None:
            return blocker

        session.clip_queue.append(
            QueuedClip(
                data=clip_data,
                clip_format=clip_format,
                expires_at=now + CAPTURE_CLIP_TTL_SECONDS,
            )
        )
        session.clips_sent += 1
        clips_sent = session.clips_sent

    return JSONResponse(
        {
            "status": "received",
            "clips_sent": clips_sent,
            "clips_remaining": MAX_CLIPS_PER_SESSION - clips_sent,
            "message": (
                "Clip received. It will be deleted after Muse "
                "retrieves it or when it expires."
            ),
        },
        headers=CAPTURE_SECURITY_HEADERS,
    )


async def capture_upload_clip(request: Request):
    session = _capture_session_for_request(request)

    if session is None:
        return _capture_error(
            "This link is invalid or has expired.",
            404,
        )

    blocker = _capture_clip_blocker(session)
    if blocker is not None:
        return blocker

    # Same single-upload lock as photos: one upload (photo or
    # clip) at a time, concurrent uploads get 503.
    if _capture_upload_lock.locked():
        return _capture_error(
            "Another upload is already in progress. "
            "Please retry in a few seconds.",
            503,
        )

    await _capture_upload_lock.acquire()

    try:
        return await _capture_upload_clip_inner(request)
    finally:
        _capture_upload_lock.release()


class BearerAuth:
    def __init__(self, app, token: str):
        self.app = app
        self.token = token.encode("utf-8")

    async def __call__(self, scope, receive, send):
        if scope["type"] in ("http", "websocket"):
            path = scope.get("path", "")
            method = scope.get("method", "")

            # /health remains public for Render.
            # The capture page itself contains no secret. Its
            # validation and upload endpoints require the random,
            # short-lived capture session token (capped at 10
            # photos, 5 clips, 200 companion frames, 15 minutes;
            # frames reuse /capture/upload, no new public route).
            # Every other
            # path, including /mcp, requires bearer authentication.
            is_public_health = (
                scope["type"] == "http"
                and method == "GET"
                and path == "/health"
            )
            is_capture_request = scope["type"] == "http" and (
                (method == "GET" and path == "/capture")
                or (method == "POST" and path == "/capture/validate")
                or (method == "POST" and path == "/capture/upload")
                or (method == "POST" and path == "/capture/upload-clip")
            )

            if not is_public_health and not is_capture_request:
                authorization_values = [
                    value
                    for name, value in scope.get("headers", [])
                    if name.lower() == b"authorization"
                ]

                supplied = (
                    authorization_values[0]
                    if len(authorization_values) == 1
                    else b""
                )
                expected = b"Bearer " + self.token

                if not hmac.compare_digest(supplied, expected):
                    if scope["type"] == "websocket":
                        await send(
                            {
                                "type": "websocket.close",
                                "code": 1008,
                            }
                        )
                    else:
                        response = JSONResponse(
                            {"error": "Unauthorized"},
                            status_code=401,
                        )
                        await response(scope, receive, send)

                    return

        await self.app(scope, receive, send)


def main():
    token = os.environ.get("MUSE_MCP_TOKEN", "")

    if len(token) < 32:
        raise RuntimeError(
            "MUSE_MCP_TOKEN must be at least 32 characters."
        )

    _start_capture_cleanup_thread()

    app = mcp.streamable_http_app()

    app.routes.append(
        Route("/health", health, methods=["GET"])
    )
    app.routes.append(
        Route(
            "/capture",
            capture_page,
            methods=["GET"],
        )
    )
    app.routes.append(
        Route(
            "/capture/validate",
            capture_validate,
            methods=["POST"],
        )
    )
    app.routes.append(
        Route(
            "/capture/upload",
            capture_upload,
            methods=["POST"],
        )
    )
    app.routes.append(
        Route(
            "/capture/upload-clip",
            capture_upload_clip,
            methods=["POST"],
        )
    )

    protected_app = BearerAuth(app, token)
    port = int(os.environ.get("PORT", "10000"))

    uvicorn.run(
        protected_app,
        host="0.0.0.0",
        port=port,
    )


if __name__ == "__main__":
    main()
