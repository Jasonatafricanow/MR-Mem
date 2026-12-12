"""Shared HTTP/TLS helpers for outbound API clients (compiler, embedding, decision)."""

from __future__ import annotations

import os
import ssl
import urllib.error
import urllib.request


def _ssl_context(*, force_certifi: bool = False) -> ssl.SSLContext | None:
    """Return an SSLContext for HTTPS requests.

    Honors explicit ``SSL_CERT_FILE`` / ``SSL_CERT_DIR``. When unset and the system CA store is
    empty or unavailable (common on macOS python.org installs without Install Certificates),
    automatically falls back to ``certifi.where()`` when ``certifi`` is installed.
    """
    if os.environ.get("SSL_CERT_FILE") or os.environ.get("SSL_CERT_DIR"):
        return None
    if force_certifi:
        try:
            import certifi

            return ssl.create_default_context(cafile=certifi.where())
        except Exception:  # noqa: BLE001
            return None
    try:
        ctx = ssl.create_default_context()
        if ctx.cert_store_stats().get("x509_ca", 0) > 0:
            return ctx
    except Exception:  # noqa: BLE001
        ctx = None
    try:
        import certifi

        return ssl.create_default_context(cafile=certifi.where())
    except Exception:  # noqa: BLE001
        return ctx


def _is_ssl_verify_error(exc: BaseException) -> bool:
    if isinstance(exc, ssl.SSLCertVerificationError | ssl.SSLError):
        return True
    reason = getattr(exc, "reason", None)
    return isinstance(reason, ssl.SSLCertVerificationError | ssl.SSLError)


def _urlopen(request: urllib.request.Request, *, timeout: float):
    ctx = _ssl_context() if request.type == "https" else None
    try:
        return urllib.request.urlopen(request, timeout=timeout, context=ctx)
    except (urllib.error.URLError, ssl.SSLError) as exc:
        if (
            request.type == "https"
            and not (os.environ.get("SSL_CERT_FILE") or os.environ.get("SSL_CERT_DIR"))
            and _is_ssl_verify_error(exc)
        ):
            fallback = _ssl_context(force_certifi=True)
            if fallback is not None:
                return urllib.request.urlopen(request, timeout=timeout, context=fallback)
        raise
