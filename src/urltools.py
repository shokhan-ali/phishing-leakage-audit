"""URL helpers: canonicalisation and registered-domain grouping."""
from __future__ import annotations

from urllib.parse import urlparse

# Second-level labels that are usually part of a country-code public suffix (co.uk, com.br, ac.ir ...)
_SLD = {"co", "com", "org", "net", "ac", "gov", "edu", "or", "ne", "go", "gob", "nic", "mil", "info", "biz"}


def host_of(url: str) -> str:
    u = url if "://" in url else "http://" + url
    h = (urlparse(u).hostname or "").lower()
    return h


def canonical_host(url: str) -> str:
    """Host only, lower-case, without scheme, 'www.' prefix, port, path or query."""
    h = host_of(url)
    return h[4:] if h.startswith("www.") else h


def registered_domain(url: str) -> str:
    """Approximate registrable domain (eTLD+1) without external suffix lists."""
    h = canonical_host(url)
    parts = h.split(".")
    if len(parts) >= 3 and len(parts[-1]) == 2 and parts[-2] in _SLD:
        return ".".join(parts[-3:])
    return ".".join(parts[-2:])


def has_path(url: str) -> bool:
    u = url if "://" in url else "http://" + url
    p = urlparse(u)
    return p.path not in ("", "/") or bool(p.query)
