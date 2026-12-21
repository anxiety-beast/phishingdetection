"""Validate input syntactically only; do not resolve DNS or fetch URLs."""
from urllib.parse import urlsplit


def validate_url(value: str) -> str:
    if any(ch.isspace() or ord(ch) < 32 or ord(ch) == 127 for ch in value):
        raise ValueError("URL must not contain whitespace or control characters")
    if "\\" in value:
        raise ValueError("Backslashes are not supported")
    try:
        parts = urlsplit(value)
        if parts.scheme.lower() not in {"http", "https"} or not parts.hostname:
            raise ValueError("Provide an absolute HTTP or HTTPS URL")
        if parts.username is not None or parts.password is not None:
            raise ValueError("Embedded credentials are not supported")
        _ = parts.port
    except ValueError as exc:
        raise ValueError("Invalid HTTP(S) URL or unsupported credentials") from exc
    return value
