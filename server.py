import asyncio
import hashlib
import hmac
import io
import os
import re
import secrets
import threading
import time
import warnings
from dataclasses import dataclass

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

CAPTURE_REQUEST_TTL_SECONDS = 5 * 60
CAPTURE_IMAGE_TTL_SECONDS = 10 * 60
CAPTURE_CLEANUP_INTERVAL_SECONDS = 30
MAX_ACTIVE_CAPTURE_SESSIONS = 3
MAX_IMAGE_BYTES = 8 * 1024 * 1024
MAX_IMAGE_DIMENSION = 12000
MAX_IMAGE_PIXELS = 40_000_000

CAPTURE_TOKEN_RE = re.compile(r"^[A-Za-z0-9_-]{43}$")
CAPTURE_ID_RE = re.compile(r"^[A-Za-z0-9_-]{20,64}$")

CAPTURE_SECURITY_HEADERS = {
    "Cache-Control": "no-store",
    "Content-Security-Policy": (
        "default-src 'none'; "
        "script-src 'unsafe-inline'; "
        "style-src 'unsafe-inline'; "
        "img-src blob:; "
        "connect-src 'self'; "
        "base-uri 'none'; "
        "form-action 'none'; "
        "frame-ancestors 'none'"
    ),
    "Referrer-Policy": "no-referrer",
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "DENY",
}


@dataclass
class CaptureSession:
    token_hash: bytes
    request_expires_at: float
    image: bytes | None = None
    image_format: str | None = None
    image_expires_at: float | None = None


_capture_sessions: dict[str, CaptureSession] = {}
_capture_lock = threading.Lock()
_capture_cleanup_started = False

# Only one phone-photo upload may read, decode, and store an image
# at a time. Additional concurrent uploads are rejected with 503.
_capture_upload_lock = asyncio.Lock()


def _cleanup_capture_sessions_locked(now: float) -> None:
    expired_ids = []

    for capture_id, session in _capture_sessions.items():
        if session.image is None and now >= session.request_expires_at:
            expired_ids.append(capture_id)
        elif (
            session.image is not None
            and session.image_expires_at is not None
            and now >= session.image_expires_at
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
    Create a one-time phone-camera capture request.

    The returned link must be opened by the user. The camera does not open
    until the user taps Open Camera on the capture page and grants any
    permission Android or the browser requests.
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
            request_expires_at=now + CAPTURE_REQUEST_TTL_SECONDS,
        )

    return {
        "capture_id": capture_id,
        # The token is in the fragment, so browsers do not send it
        # to the server when loading the capture page.
        "capture_url": f"{PUBLIC_BASE_URL}/capture#{capture_token}",
        "expires_in_seconds": CAPTURE_REQUEST_TTL_SECONDS,
        "instructions": (
            "Open the capture link on your phone, tap Open Camera, "
            "take the picture, preview it, and tap Send to Muse."
        ),
    }


@mcp.tool()
def phone_photo_status(capture_id: str) -> dict:
    """Check whether a requested phone photo is waiting or ready."""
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
            }

        if session.image is None:
            return {
                "capture_id": capture_id,
                "status": "waiting_for_photo",
                "expires_in_seconds": max(
                    0,
                    int(session.request_expires_at - now),
                ),
            }

        return {
            "capture_id": capture_id,
            "status": "ready",
            "image_format": session.image_format,
            "expires_in_seconds": max(
                0,
                int((session.image_expires_at or now) - now),
            ),
        }


@mcp.tool()
def get_phone_photo(capture_id: str) -> Image:
    """
    Retrieve a phone photo once for analysis.

    The server deletes its in-memory copy after verifying that FastMCP
    can convert it to MCP image content. The photo is not stored
    permanently.
    """
    if not CAPTURE_ID_RE.fullmatch(capture_id):
        raise ValueError("Invalid capture_id.")

    now = time.time()

    with _capture_lock:
        _cleanup_capture_sessions_locked(now)
        session = _capture_sessions.get(capture_id)

        if session is None:
            raise ValueError("Capture request expired or was not found.")

        if session.image is None or session.image_format is None:
            raise ValueError("The phone photo has not been sent yet.")

        image = Image(
            data=session.image,
            format=session.image_format,
        )

        # Verified with MCP SDK 1.30.0, the newest version allowed
        # by mcp>=1.12,<2. This confirms conversion before deleting
        # the only server copy.
        image.to_image_content()

        del _capture_sessions[capture_id]

    return image


CAPTURE_PAGE = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta
    name="viewport"
    content="width=device-width, initial-scale=1, viewport-fit=cover"
  >
  <title>Send a photo to Muse</title>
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
    #sendPhoto {
      background: Highlight;
      color: HighlightText;
    }

    #retakePhoto {
      background: ButtonFace;
      color: ButtonText;
      border: 1px solid GrayText;
    }

    #preview {
      display: block;
      width: 100%;
      max-height: 62vh;
      margin: 18px 0;
      border-radius: 16px;
      object-fit: contain;
      background: #000;
    }

    #preview[hidden],
    #retakePhoto[hidden],
    #photoInput {
      display: none;
    }

    #status {
      min-height: 1.5em;
      font-weight: 600;
    }
  </style>
</head>
<body>
  <main>
    <h1>Send a photo to Muse</h1>

    <p class="privacy">
      Your camera will open only after you tap
      <strong>Open Camera</strong>. Nothing is sent until you preview
      the picture and tap <strong>Send to Muse</strong>.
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

    <img
      id="preview"
      alt="Preview of the picture you selected"
      hidden
    >

    <button id="retakePhoto" type="button" hidden>
      Retake Picture
    </button>

    <button id="sendPhoto" type="button" disabled>
      Send to Muse
    </button>

    <p id="status" role="status" aria-live="polite">
      Checking this photo link...
    </p>
  </main>
  <script>
    const photoInput = document.getElementById("photoInput");
    const openCameraButton = document.getElementById("openCamera");
    const retakeButton = document.getElementById("retakePhoto");
    const sendButton = document.getElementById("sendPhoto");
    const preview = document.getElementById("preview");
    const status = document.getElementById("status");

    const MAX_IMAGE_BYTES = 8 * 1024 * 1024;
    const MAX_IMAGE_DIMENSION = 1600;
    const TOKEN_PATTERN = /^[A-Za-z0-9_-]{43}$/;

    // The token arrives in the URL fragment, which browsers do not
    // send to the server. Remove it from the address bar immediately.
    const captureToken = window.location.hash.slice(1);
    history.replaceState(null, "", window.location.pathname);

    let uploadBlob = null;
    let previewUrl = null;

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

        openCameraButton.disabled = false;
        setStatus("Photo link ready. Tap Open Camera when you are ready.");
      } catch (error) {
        setStatus(
          "This photo link is invalid, expired, or already used. " +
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

    openCameraButton.addEventListener("click", () => {
      photoInput.click();
    });

    retakeButton.addEventListener("click", () => {
      photoInput.click();
    });

    photoInput.addEventListener("change", async () => {
      const file = photoInput.files && photoInput.files[0];

      if (!file) {
        return;
      }

      uploadBlob = null;
      sendButton.disabled = true;
      setStatus("Preparing picture...");

      try {
        const prepared = await prepareImage(file);

        if (prepared.size > MAX_IMAGE_BYTES) {
          setStatus(
            "That picture is too large. Please retake it or choose " +
            "a smaller image."
          );
          return;
        }

        uploadBlob = prepared;

        if (previewUrl) {
          URL.revokeObjectURL(previewUrl);
        }

        previewUrl = URL.createObjectURL(uploadBlob);
        preview.src = previewUrl;
        preview.hidden = false;
        retakeButton.hidden = false;
        sendButton.disabled = false;

        setStatus(
          "Preview ready. Nothing has been sent yet. " +
          "Tap Send to Muse when you are ready."
        );
      } catch (error) {
        setStatus(
          "The picture could not be prepared safely. " +
          "Please retake it and try again."
        );
      } finally {
        photoInput.value = "";
      }
    });

    sendButton.addEventListener("click", async () => {
      if (!uploadBlob) {
        return;
      }

      sendButton.disabled = true;
      openCameraButton.disabled = true;
      retakeButton.disabled = true;
      setStatus("Sending picture securely...");

      try {
        const response = await fetch("/capture/upload", {
          method: "POST",
          headers: {
            "Content-Type": uploadBlob.type || "image/jpeg",
            "X-Capture-Token": captureToken
          },
          body: uploadBlob
        });

        if (!response.ok) {
          throw new Error("Upload failed");
        }

        uploadBlob = null;
        openCameraButton.hidden = true;
        retakeButton.hidden = true;
        sendButton.hidden = true;

        setStatus(
          "Picture sent. You can return to Muse and ask it " +
          "to analyze the photo."
        );
      } catch (error) {
        openCameraButton.disabled = false;
        retakeButton.disabled = false;
        sendButton.disabled = false;

        setStatus(
          "The picture could not be sent. Check your connection " +
          "and try again before this link expires."
        );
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


async def capture_validate(request: Request):
    session = _capture_session_for_request(request)

    if session is None:
        return _capture_error(
            "This photo link is invalid or has expired.",
            404,
        )

    if session.image is not None:
        return _capture_error(
            "A photo has already been sent for this request.",
            410,
        )

    return JSONResponse(
        {"status": "ready"},
        headers=CAPTURE_SECURITY_HEADERS,
    )


async def _capture_upload_inner(request: Request):
    # Revalidate after acquiring the upload lock and before reading
    # the request body.
    session = _capture_session_for_request(request)

    if session is None:
        return _capture_error(
            "This photo link is invalid or has expired.",
            404,
        )

    if session.image is not None:
        return _capture_error(
            "A photo has already been sent for this request.",
            409,
        )

    content_length = request.headers.get("content-length")

    if content_length is not None:
        try:
            declared_bytes = int(content_length)
        except ValueError:
            return _capture_error("Invalid Content-Length.", 400)

        if declared_bytes < 0:
            return _capture_error("Invalid Content-Length.", 400)

        if declared_bytes > MAX_IMAGE_BYTES:
            return _capture_error(
                "The uploaded image is too large.",
                413,
            )

    chunks = []
    total_bytes = 0

    async for chunk in request.stream():
        total_bytes += len(chunk)

        if total_bytes > MAX_IMAGE_BYTES:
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

        if session.image is not None:
            return _capture_error(
                "A photo has already been sent for this request.",
                409,
            )

        session.image = image_data
        session.image_format = image_format
        session.image_expires_at = now + CAPTURE_IMAGE_TTL_SECONDS

    return JSONResponse(
        {
            "status": "received",
            "message": (
                "Photo received. It will be deleted after Muse "
                "retrieves it or when it expires."
            ),
        },
        headers=CAPTURE_SECURITY_HEADERS,
    )


async def capture_upload(request: Request):
    # Validate the one-time token before considering the upload slot.
    session = _capture_session_for_request(request)

    if session is None:
        return _capture_error(
            "This photo link is invalid or has expired.",
            404,
        )

    if session.image is not None:
        return _capture_error(
            "A photo has already been sent for this request.",
            409,
        )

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
        return await _capture_upload_inner(request)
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
            # single-use, short-lived capture token. Every other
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

    protected_app = BearerAuth(app, token)
    port = int(os.environ.get("PORT", "10000"))

    uvicorn.run(
        protected_app,
        host="0.0.0.0",
        port=port,
    )


if __name__ == "__main__":
    main()
