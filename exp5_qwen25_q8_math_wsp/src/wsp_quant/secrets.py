"""Load OpenAI credentials without exposing their values through this API.

The production credential file is intentionally fixed outside the repository.  A
path override exists for tests, but callers receive an opaque credential store,
never the underlying strings.  The only operation that consumes a secret is
``make_client``: it passes the selected value directly to a client factory.
"""

from __future__ import annotations

import os
import re
import stat
from collections.abc import Callable
from enum import Enum
from pathlib import Path
from typing import Final, TypeVar

DEFAULT_ENV_PATH: Final[Path] = Path("/home/jovyan/.config/seungho-weight-space/openai.env")
PRIMARY_ENV_NAME: Final[str] = "OPENAI_API_KEY"
COURSE_ENV_NAME: Final[str] = "OPENAI_COURSE_API_KEY"
_COURSE_ENV_ALIAS: Final[str] = "COURSE_OPENAI_API_KEY"
COURSE_FALLBACK_ENV_NAME: Final[str] = "OPENAI_API_KEY_COURSE_FALLBACK"
_MAX_ENV_BYTES: Final[int] = 64 * 1024
_ENV_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")

ClientT = TypeVar("ClientT")


class SecretConfigurationError(RuntimeError):
    """Credential configuration is absent or unsafe."""


class CredentialSource(str, Enum):
    """Non-secret names for the two permitted credential sources."""

    PRIMARY = "primary"
    COURSE = "course"


class OpenAICredentials:
    """Opaque in-memory OpenAI credentials.

    There is deliberately no getter for either key.  ``repr`` and ``str`` expose
    only whether the optional fallback exists.
    """

    __slots__ = ("__course", "__primary")

    def __init__(self, primary: str, course: str | None = None) -> None:
        if not primary:
            raise SecretConfigurationError(f"{PRIMARY_ENV_NAME} is required")
        if course == "":
            course = None
        self.__primary = primary
        self.__course = course

    @property
    def has_course(self) -> bool:
        return self.__course is not None

    @property
    def available_sources(self) -> tuple[CredentialSource, ...]:
        if self.has_course:
            return (CredentialSource.PRIMARY, CredentialSource.COURSE)
        return (CredentialSource.PRIMARY,)

    def make_client(
        self,
        factory: Callable[[str], ClientT],
        source: CredentialSource | str = CredentialSource.PRIMARY,
    ) -> ClientT:
        """Construct a client while keeping raw credentials out of return values.

        The factory necessarily receives the secret so it can authenticate.  It
        must not log, persist, or include that argument in its returned value.
        """

        try:
            selected = CredentialSource(source)
        except ValueError as exc:
            raise SecretConfigurationError("unknown credential source") from exc

        if selected is CredentialSource.PRIMARY:
            return factory(self.__primary)
        if self.__course is None:
            raise SecretConfigurationError("course credential is not configured")
        return factory(self.__course)

    def __repr__(self) -> str:
        return f"OpenAICredentials(primary=<redacted>, course={self.has_course})"

    __str__ = __repr__


def _secure_read(path: Path) -> str:
    """Read a small owner-only regular file without following its final symlink."""

    try:
        before = path.lstat()
    except OSError as exc:
        raise SecretConfigurationError("credential file is unavailable") from exc
    if stat.S_ISLNK(before.st_mode):
        raise SecretConfigurationError("credential file must not be a symlink")

    flags = os.O_RDONLY | getattr(os, "O_CLOEXEC", 0) | getattr(os, "O_NOFOLLOW", 0)
    try:
        fd = os.open(path, flags)
    except OSError as exc:
        raise SecretConfigurationError("credential file cannot be opened safely") from exc

    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode):
            raise SecretConfigurationError("credential path must be a regular file")
        mode = stat.S_IMODE(info.st_mode)
        if mode & ~0o600:
            raise SecretConfigurationError(
                "credential file permissions must be no broader than 0600"
            )
        if not mode & stat.S_IRUSR:
            raise SecretConfigurationError("credential file must be owner-readable")
        if hasattr(os, "geteuid") and info.st_uid != os.geteuid():
            raise SecretConfigurationError("credential file must be owned by this user")
        if info.st_size > _MAX_ENV_BYTES:
            raise SecretConfigurationError("credential file is unexpectedly large")

        chunks: list[bytes] = []
        remaining = _MAX_ENV_BYTES + 1
        while remaining:
            chunk = os.read(fd, min(8192, remaining))
            if not chunk:
                break
            chunks.append(chunk)
            remaining -= len(chunk)
        raw = b"".join(chunks)
        if len(raw) > _MAX_ENV_BYTES:
            raise SecretConfigurationError("credential file is unexpectedly large")
        try:
            return raw.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise SecretConfigurationError("credential file must be UTF-8") from exc
    finally:
        os.close(fd)


def _unquote(value: str, line_number: int) -> str:
    value = value.strip()
    if not value:
        raise SecretConfigurationError(f"empty credential value on line {line_number}")
    if value[0] in {"'", '"'}:
        quote = value[0]
        if len(value) < 2 or value[-1] != quote:
            raise SecretConfigurationError(f"unterminated quoted value on line {line_number}")
        value = value[1:-1]
    elif any(character.isspace() for character in value):
        raise SecretConfigurationError(
            f"unquoted whitespace is not permitted on line {line_number}"
        )
    if not value or "\x00" in value or "\n" in value or "\r" in value:
        raise SecretConfigurationError(f"invalid credential value on line {line_number}")
    return value


def _parse_env(contents: str) -> dict[str, str]:
    parsed: dict[str, str] = {}
    for line_number, raw_line in enumerate(contents.splitlines(), start=1):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[7:].lstrip()
        if "=" not in line:
            raise SecretConfigurationError(f"invalid assignment on line {line_number}")
        name, value = line.split("=", 1)
        name = name.strip()
        if not _ENV_NAME_RE.fullmatch(name):
            raise SecretConfigurationError(f"invalid variable name on line {line_number}")
        if name in parsed:
            raise SecretConfigurationError(f"duplicate variable on line {line_number}")
        parsed[name] = _unquote(value, line_number)
    return parsed


def load_openai_credentials(path: str | os.PathLike[str] = DEFAULT_ENV_PATH) -> OpenAICredentials:
    """Load the primary credential and optional course fallback from an env file."""

    values = _parse_env(_secure_read(Path(path)))
    primary = values.get(PRIMARY_ENV_NAME)
    if primary is None:
        raise SecretConfigurationError(f"{PRIMARY_ENV_NAME} is required")

    course_values = [
        value
        for name in (COURSE_ENV_NAME, _COURSE_ENV_ALIAS, COURSE_FALLBACK_ENV_NAME)
        if (value := values.get(name)) is not None
    ]
    if len(set(course_values)) > 1:
        raise SecretConfigurationError("conflicting course credential variables")
    return OpenAICredentials(primary=primary, course=course_values[0] if course_values else None)


__all__ = [
    "COURSE_ENV_NAME",
    "COURSE_FALLBACK_ENV_NAME",
    "DEFAULT_ENV_PATH",
    "PRIMARY_ENV_NAME",
    "CredentialSource",
    "OpenAICredentials",
    "SecretConfigurationError",
    "load_openai_credentials",
]
