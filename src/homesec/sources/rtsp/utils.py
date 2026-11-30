from __future__ import annotations


def bounded_rtsp_timeout(seconds: float) -> float:
    """Resolve the configured timeout within the native media protocol's limit."""
    return min(seconds, 120.0) if seconds > 0 else 120.0


def _redact_rtsp_url(url: str) -> str:
    if "://" not in url:
        return url
    scheme, rest = url.split("://", 1)
    if "@" not in rest:
        return url
    _creds, host = rest.split("@", 1)
    return f"{scheme}://***:***@{host}"


def _next_backoff(backoff_s: float, cap_s: float, *, factor: float = 1.6) -> float:
    return min(backoff_s * factor, cap_s)
