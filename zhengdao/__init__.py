"""Shared application version for the local editor and HTTP API."""

__version__ = "0.1.8-dev.105"


def versioned_html(body: bytes) -> bytes:
    return body.replace(b"__ZHENGDAO_VERSION__", __version__.encode("ascii"))

