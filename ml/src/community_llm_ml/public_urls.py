"""Public URL, project-link, and contact-detail policy shared by validators."""

from __future__ import annotations

import re
from pathlib import PurePosixPath, PureWindowsPath
from urllib.parse import unquote, urlsplit

ALLOWED_GITHUB_PREFIX = "https://github.com/ExemplumLab/"
_SCHEME_PATTERN = re.compile(r"^[A-Za-z][A-Za-z0-9+.-]*:")
_GITHUB_HOSTS = ("github.com", "github.io", "github.dev", "githubusercontent.com")
_URL_CANDIDATE_RE = re.compile(
    r"(?i)(?<![a-z0-9+._-])(?:"
    r"[a-z][a-z0-9+.-]*://[^\s<>\"'`]+"
    r"|"
    r"(?:[a-z0-9-]+\.)*(?:github\.com|github\.io|github\.dev|githubusercontent\.com)"
    r"\.?(?::\d+)?(?:[/?#][^\s<>\"'`]*)?"
    r")"
)
_EMAIL_RE = re.compile(r"(?i)(?<![a-z0-9._%+-])([a-z0-9._%+-]+@([a-z0-9.-]+\.[a-z]{2,}))")
_TRAILING_PUNCTUATION = ".,;:!?)]}>\"'"


def _decode_repeatedly(value: str) -> str:
    decoded = value
    for _ in range(3):
        next_decoded = unquote(decoded)
        if next_decoded == decoded:
            break
        decoded = next_decoded
    return decoded


def has_unsafe_path_segments(path: str) -> bool:
    """Return True when a percent-decoded path contains traversal or unsafe chars."""
    decoded = _decode_repeatedly(path)
    if any(ord(char) < 0x20 or ord(char) == 0x7F for char in decoded):
        return True
    if "\\" in decoded:
        return True
    return any(segment in {".", ".."} for segment in decoded.split("/"))


def _has_control_or_bad_whitespace(value: str) -> bool:
    if value != value.strip():
        return True
    return any(ord(char) < 0x20 or ord(char) == 0x7F or char.isspace() for char in value)


def _is_github_host(host: str) -> bool:
    return any(host == item or host.endswith(f".{item}") for item in _GITHUB_HOSTS)


def validate_public_url(value: str, label: str, *, max_length: int = 500) -> str:
    """Validate a public HTTPS URL and GitHub project-link policy."""
    if not isinstance(value, str) or not value:
        raise ValueError(f"{label} must be a non-empty https URL")
    if len(value) > max_length:
        raise ValueError(f"{label} must be at most {max_length} characters")
    if _has_control_or_bad_whitespace(value):
        raise ValueError(f"{label} must not contain whitespace or control characters")
    if "\\" in value:
        raise ValueError(f"{label} must not contain backslashes")

    parsed = urlsplit(value)
    if parsed.username is not None or parsed.password is not None:
        raise ValueError(f"{label} must not include credentials")
    raw_host = parsed.hostname
    if not raw_host:
        raise ValueError(f"{label} must be an https URL with a host")
    if "%" in raw_host:
        raise ValueError(f"{label} host must not contain percent-encoding")
    host = raw_host.lower().rstrip(".")
    if not host:
        raise ValueError(f"{label} must be an https URL with a host")
    if has_unsafe_path_segments(parsed.path):
        raise ValueError(f"{label} must not contain '.' or '..' path traversal")

    if _is_github_host(host):
        decoded_path = _decode_repeatedly(parsed.path)
        if (
            parsed.scheme.lower() != "https"
            or host != "github.com"
            or not decoded_path.startswith("/ExemplumLab/")
        ):
            raise ValueError(
                f"{label} GitHub URLs must be project URLs under {ALLOWED_GITHUB_PREFIX}"
            )
        return value

    if parsed.scheme.lower() != "https":
        raise ValueError(f"{label} must be an https URL")
    return value


def validate_public_text(value: str, label: str, *, max_length: int | None = None) -> str:
    """Validate public free text for unsafe/personal links and contact details."""
    if max_length is not None and len(value) > max_length:
        raise ValueError(f"{label} must be at most {max_length} characters")
    if any(ord(char) < 0x20 and char not in {"\n", "\r", "\t"} for char in value):
        raise ValueError(f"{label} must not contain control characters")
    if any(ord(char) == 0x7F for char in value):
        raise ValueError(f"{label} must not contain control characters")
    for match in _URL_CANDIDATE_RE.finditer(value):
        candidate = match.group(0).rstrip(_TRAILING_PUNCTUATION)
        if not candidate:
            continue
        if "://" in candidate:
            validate_public_url(candidate, label)
        else:
            raise ValueError(
                f"{label} GitHub URLs must be full project URLs under {ALLOWED_GITHUB_PREFIX}"
            )
    for match in _EMAIL_RE.finditer(value):
        domain = match.group(2).lower().rstrip(".")
        if domain != "exemplumlab.com":
            raise ValueError(
                f"{label} must not include personal contact details; "
                "use a project alias at exemplumlab.com"
            )
    return value


def validate_public_reference(value: str, label: str) -> str:
    """Validate a URL field or a safe repository-relative provenance path."""
    if not isinstance(value, str) or not value:
        raise ValueError(f"{label} must not be empty")
    if _has_control_or_bad_whitespace(value):
        raise ValueError(f"{label} must not contain whitespace or control characters")
    validate_public_text(value, label)
    if "://" in value or value.startswith("//"):
        return validate_public_url(value, label)
    if _SCHEME_PATTERN.match(value):
        raise ValueError(f"{label} must be an https URL or repository-relative path")
    if (
        value.startswith(("/", "~"))
        or PurePosixPath(value).is_absolute()
        or PureWindowsPath(value).is_absolute()
    ):
        raise ValueError(f"{label} must be an https URL or repository-relative path")
    normalized = value.replace("\\", "/")
    if has_unsafe_path_segments("/" + normalized):
        raise ValueError(f"{label} must not contain '.' or '..' path traversal")
    if any(part == "" for part in normalized.split("/")):
        raise ValueError(f"{label} must be an https URL or repository-relative path")
    return value
