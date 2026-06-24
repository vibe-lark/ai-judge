from __future__ import annotations

import os
import ssl
from typing import Any, Dict


FALSE_VALUES = {"0", "false", "no", "off", "disable", "disabled"}


def httpx_verify() -> bool | str:
    """Return the TLS verify setting shared by HTTP clients.

    Default is secure certificate verification. For corporate proxies that
    replace TLS certificates, prefer INSIGHTTALK_CA_BUNDLE=/path/to/ca.pem.
    INSIGHTTALK_SSL_VERIFY=false is a local-dev escape hatch only.
    """

    if _ssl_verify_disabled():
        return False
    ca_bundle = _ca_bundle()
    if ca_bundle:
        return ca_bundle
    return True


def websocket_connect_kwargs(url: str) -> Dict[str, Any]:
    if not url.lower().startswith("wss://"):
        return {}
    if _ssl_verify_disabled():
        return {"ssl": ssl._create_unverified_context()}
    ca_bundle = _ca_bundle()
    if ca_bundle:
        return {"ssl": ssl.create_default_context(cafile=ca_bundle)}
    return {}


def tls_error_hint() -> str:
    return (
        "TLS certificate verification failed. If you are behind a corporate proxy, "
        "set INSIGHTTALK_CA_BUNDLE=/path/to/company-ca.pem and restart. "
        "For local debugging only, you can set INSIGHTTALK_SSL_VERIFY=false."
    )


def _ssl_verify_disabled() -> bool:
    value = os.getenv("INSIGHTTALK_SSL_VERIFY", "").strip().lower()
    return value in FALSE_VALUES


def _ca_bundle() -> str:
    return (
        os.getenv("INSIGHTTALK_CA_BUNDLE")
        or os.getenv("SSL_CERT_FILE")
        or os.getenv("REQUESTS_CA_BUNDLE")
        or ""
    ).strip()

