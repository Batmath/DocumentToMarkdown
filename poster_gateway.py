"""Poster-only adapter for a gateway that exposes models at ``/model/{model}``.

The gateway's host name is not written here: it is read from POSTER_API_HOST, and the route is only available where that is set.

Importing this module does not load credentials, httpx, or the Anthropic SDK.
The caller must choose this client with ``uses_model_route()``; all other routes
remain the responsibility of ``auth``. Only native, non-streaming messages are
supported. Environment configuration is frozen on first cached-client use;
changing it requires a new session (including for previously obtained clients).

POSTER_API_TIMEOUT_SECONDS defaults to 300 and must be finite, positive, and at
most 600. HTTP transport streaming (not model streaming) checks this deadline
before/after headers and between raw body chunks. Synchronous I/O cannot be
interrupted: an in-progress read can overshoot by its idle-read timeout, and
httpx may perform multiple reads before exposing headers. This is not a
mathematically strict wall-clock bound. No partial model content is returned.
"""
from __future__ import annotations

import math
import os
import re
import threading
from dataclasses import dataclass, field
from time import monotonic
from urllib.parse import quote, urlsplit

from auth import LazyModel

__all__ = ["uses_model_route", "get_model_route_client", "PosterModel"]

_HOST_RE = re.compile(r"(?=.{1,253}\Z)[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?(?:\.[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?)+\Z")
_MODEL_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:-]{0,255}\Z")
_HEADER_RE = re.compile(r"[!#$%&'*+.^_`|~0-9A-Za-z-]+\Z")
_RESERVED_HEADERS = frozenset({
    "authorization", "proxy-authorization", "host", "content-type",
    "content-length", "content-encoding", "transfer-encoding", "connection",
    "keep-alive", "proxy-connection", "te", "trailer", "upgrade", "cookie",
    "set-cookie", "accept", "accept-encoding", "user-agent", "anthropic-version",
    "anthropic-beta",
})


def _allowed_host(*, required: bool = False):
    """The one host the model route may talk to, from POSTER_API_HOST (a bare DNS name, lower-cased); None when it is not set.

    The host is deliberately not written in the source: the route is only available where it is configured.
    With required=True an unset or malformed value is an error that says what to set."""
    raw = os.environ.get("POSTER_API_HOST", "").strip()
    if not raw:
        if required:
            raise ValueError("Model route requires POSTER_API_HOST, the host name of the route (for example api.example.org).")
        return None
    host = raw.lower().rstrip(".")
    if not _HOST_RE.fullmatch(host) or host.replace(".", "").isdigit():
        raise ValueError("POSTER_API_HOST must be a plain host name: no scheme, port, path, credentials or spaces.")
    return host


def uses_model_route() -> bool:
    """Select the model route only when POSTER_API_ROUTING says so, or, in auto mode, when ANTHROPIC_BASE_URL points at the
    configured host. Without POSTER_API_HOST, auto mode never selects it; never discover models."""
    routing = os.environ.get("POSTER_API_ROUTING", "auto")
    if routing not in {"auto", "model", "anthropic"}:
        raise ValueError("POSTER_API_ROUTING must be auto, model, or anthropic.")
    if routing != "auto":
        return routing == "model"
    host = _allowed_host()
    if host is None:
        return False
    try:
        return urlsplit(os.environ.get("ANTHROPIC_BASE_URL", "")).hostname == host
    except ValueError:
        # Non-model configuration remains wholly delegated to auth.
        return False


def _validate_base_url(value: str) -> str:
    error = "Model route requires HTTPS on the configured host (POSTER_API_HOST) with no unsafe base path."
    host = _allowed_host(required=True)
    if (not isinstance(value, str) or not value or len(value) > 2048
            or any(ord(c) <= 32 or ord(c) >= 127 for c in value)
            or any(c in value for c in ("?", "#", "%", "\\"))):
        raise ValueError(error)
    try:
        parsed = urlsplit(value)
        valid = (
            parsed.scheme == "https"
            and parsed.hostname == host
            and parsed.netloc.lower() in {host, host + ":443"}
            and parsed.port in {None, 443}
            and parsed.username is None and parsed.password is None
            and not parsed.query and not parsed.fragment
            and parsed.path in {"", "/", "/model", "/model/"}
        )
    except ValueError:
        valid = False
    if not valid:
        raise ValueError(error)
    return "https://" + host + "/model"


def _validate_model(value: str) -> str:
    if not value:
        raise ValueError("Model route requires an explicit VISION_MODEL.")
    if not isinstance(value, str) or not _MODEL_RE.fullmatch(value) or ".." in value:
        raise ValueError("Model route model must be a safe single path segment.")
    return value


def _validate_header(value: str) -> str:
    if (not isinstance(value, str) or len(value) > 128
            or not _HEADER_RE.fullmatch(value)
            or value.lower() in _RESERVED_HEADERS):
        raise ValueError("POSTER_API_KEY_HEADER must be a non-reserved HTTP header name.")
    return value.lower()


def _validate_api_key(value: str) -> str:
    if not value:
        raise ValueError("Model route requires ANTHROPIC_API_KEY; bearer tokens are not used.")
    if (not isinstance(value, str) or len(value) > 4096
            or any(ord(c) <= 32 or ord(c) >= 127 for c in value)):
        raise ValueError("Model route API key must be a nonempty printable header value.")
    return value


def _validate_timeout(value) -> float:
    error = "POSTER_API_TIMEOUT_SECONDS must be finite, positive, and at most 600 seconds."
    if isinstance(value, bool) or not isinstance(value, (str, int, float)):
        raise ValueError(error)
    try:
        timeout = float(value)
    except (TypeError, ValueError, OverflowError):
        raise ValueError(error) from None
    if not math.isfinite(timeout) or not 0 < timeout <= 600:
        raise ValueError(error)
    return timeout


@dataclass(frozen=True)
class _Configuration:
    base_url: str
    api_key: str = field(repr=False)
    api_key_header: str
    model: str
    timeout_seconds: float = 300.0


def _configuration_from_environment() -> _Configuration:
    # Deliberately no dotenv, registry, credential loader, or auth-token access.
    return _Configuration(
        _validate_base_url(os.environ.get("ANTHROPIC_BASE_URL", "")),
        _validate_api_key(os.environ.get("ANTHROPIC_API_KEY", "")),
        _validate_header(os.environ.get("POSTER_API_KEY_HEADER", "x-api-key")),
        _validate_model(os.environ.get("VISION_MODEL", "")),
        _validate_timeout(os.environ.get("POSTER_API_TIMEOUT_SECONDS", "300")),
    )


class _ResponseDeadlineExceeded(TimeoutError):
    """Internal marker, distinct from an httpx idle timeout."""


class _GatewayError(RuntimeError):
    """Sanitized failure; expose only actual status and exception class name."""

    def __init__(self, message: str, *, status_code: int | None = None,
                 error_type: str | None = None):
        super().__init__(message)
        self.status_code = status_code
        self.error_type = error_type


class _Messages:
    def __init__(self, client):
        self._client = client

    def create(self, *, model, max_tokens, messages):
        """The exact subset used by poster calls; no body model or SDK retries."""
        return self._client._create(model=model, max_tokens=max_tokens, messages=messages)


class _ModelRouteClient:
    def __init__(self, configuration: _Configuration, *, transport=None,
                 environment_bound: bool = False):
        import httpx

        # Validate even when constructed directly for transport-injected tests.
        self._configuration = _Configuration(
            _validate_base_url(configuration.base_url),
            _validate_api_key(configuration.api_key),
            _validate_header(configuration.api_key_header),
            _validate_model(configuration.model),
            _validate_timeout(configuration.timeout_seconds),
        )
        self._environment_bound = environment_bound
        limit = self._configuration.timeout_seconds
        self._http = httpx.Client(
            headers={self._configuration.api_key_header: self._configuration.api_key,
                     "Content-Type": "application/json"},
            timeout=httpx.Timeout(min(300.0, limit), connect=min(10.0, limit),
                                  read=min(300.0, limit), write=min(30.0, limit),
                                  pool=min(10.0, limit)),
            follow_redirects=False,
            # Keep httpx's trust_env=True: configured proxies and CA bundles apply.
            transport=transport,  # httpx's default transport has zero retries.
        )
        self.messages = _Messages(self)

    def _check_configuration(self):
        if not self._environment_bound:
            return
        if not uses_model_route() or _configuration_from_environment() != self._configuration:
            raise RuntimeError("Poster model-route configuration changed; start a new session.")

    def _create(self, *, model, max_tokens, messages):
        import httpx
        from anthropic.types import Message

        self._check_configuration()
        model = _validate_model(model)
        if isinstance(max_tokens, bool) or not isinstance(max_tokens, int) or max_tokens <= 0:
            raise ValueError("Model route max_tokens must be a positive integer.")
        # Preserve native text/image messages verbatim; the model lives only in
        # the path. No gateway-schema wrapping, fabricated content, or token estimates.
        body = {"anthropic_version": "bedrock-2023-05-31", "max_tokens": max_tokens,
                "messages": messages}
        deadline = monotonic() + self._configuration.timeout_seconds
        response = None
        status_code = None

        def check_deadline():
            if monotonic() >= deadline:
                raise _ResponseDeadlineExceeded

        try:
            try:
                check_deadline()
                request = self._http.build_request(
                    "POST", self._configuration.base_url + "/" + quote(model, safe=""),
                    json=body,
                )
                check_deadline()
                response = self._http.send(request, stream=True)
                status_code = response.status_code
                check_deadline()
                if status_code != 200:
                    raise _GatewayError(
                        f"Poster model-route request failed (HTTP {status_code}).",
                        status_code=status_code,
                    ) from None
                # Preloaded responses (e.g. MockTransport) are already decoded.
                body_response = response
                if not response.is_stream_consumed:
                    chunks = []
                    iterator = response.iter_raw()
                    while True:
                        check_deadline()
                        try:
                            chunk = next(iterator)
                        except StopIteration:
                            break
                        check_deadline()
                        chunks.append(chunk)
                    check_deadline()
                    # Observe raw chunks even when gzip decoding would buffer
                    # them. Then use httpx's complete native decoding/JSON path.
                    body_response = httpx.Response(
                        status_code, headers=response.headers, content=b"".join(chunks),
                    )
                check_deadline()
                try:
                    payload = body_response.json()
                    # Pydantic 1 and 2 APIs, not alternative gateway schemas.
                    if hasattr(Message, "model_validate"):
                        result = Message.model_validate(payload)
                    else:
                        result = Message.parse_obj(payload)
                except Exception as exc:
                    raise _GatewayError(
                        "Poster model-route returned an invalid Anthropic message.",
                        status_code=status_code, error_type=type(exc).__name__,
                    ) from None
                check_deadline()
            finally:
                # Never close the cached client or another concurrent response.
                if response is not None:
                    response.close()
            check_deadline()
            return result
        except _ResponseDeadlineExceeded as exc:
            raise _GatewayError(
                "Poster model-route response deadline exceeded.",
                status_code=status_code, error_type=type(exc).__name__,
            ) from None
        except (httpx.HTTPError, TypeError, ValueError, OverflowError) as exc:
            if status_code is None and isinstance(exc, httpx.HTTPStatusError):
                status_code = exc.response.status_code
            raise _GatewayError("Poster model-route request failed.",
                                status_code=status_code, error_type=type(exc).__name__) from None

    def close(self):
        self._http.close()


_model_route_client = None
_client_lock = threading.Lock()


def get_model_route_client():
    """Return a separate, thread-safe cached client, never auth's SDK cache.

    Configure the environment before use and do not mutate it during parallel
    requests. A later changed configuration fails closed until a new session.
    """
    global _model_route_client
    if not uses_model_route():
        raise RuntimeError("Poster model route is not selected; use the shared auth client.")
    configuration = _configuration_from_environment()
    with _client_lock:
        if _model_route_client is None:
            _model_route_client = _ModelRouteClient(configuration, environment_bound=True)
        elif configuration != _model_route_client._configuration:
            raise RuntimeError("Poster model-route configuration changed; start a new session.")
        return _model_route_client


class PosterModel(LazyModel):
    """Use explicit VISION_MODEL in model mode, otherwise exactly LazyModel."""

    def __get__(self, obj, objtype=None):
        if uses_model_route():
            return _validate_model(os.environ.get("VISION_MODEL", ""))
        return super().__get__(obj, objtype)
