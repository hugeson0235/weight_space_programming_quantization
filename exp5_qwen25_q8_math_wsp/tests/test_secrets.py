from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from wsp_quant.secrets import (
    CredentialSource,
    SecretConfigurationError,
    load_openai_credentials,
)


def _write_env(path: Path, contents: str, mode: int = 0o600) -> None:
    path.write_text(contents, encoding="utf-8")
    path.chmod(mode)


def test_loads_opaque_primary_and_optional_course_credentials(tmp_path: Path) -> None:
    env_file = tmp_path / "openai.env"
    primary = "test-primary-secret"
    course = "test-course-secret"
    _write_env(
        env_file,
        f"OPENAI_API_KEY={primary}\nOPENAI_COURSE_API_KEY='{course}'\n",
    )

    credentials = load_openai_credentials(env_file)

    assert credentials.has_course is True
    assert credentials.available_sources == (
        CredentialSource.PRIMARY,
        CredentialSource.COURSE,
    )
    assert primary not in repr(credentials)
    assert course not in repr(credentials)
    assert primary not in str(credentials)
    assert course not in str(credentials)

    # The consumer receives a client-like value, not a raw secret from the loader.
    primary_client = credentials.make_client(
        lambda raw: {"authenticated": raw == primary}, CredentialSource.PRIMARY
    )
    course_client = credentials.make_client(
        lambda raw: {"authenticated": raw == course}, CredentialSource.COURSE
    )
    assert primary_client == {"authenticated": True}
    assert course_client == {"authenticated": True}


@pytest.mark.parametrize("mode", [0o604, 0o640, 0o644, 0o660, 0o666, 0o700])
def test_rejects_permissions_broader_than_0600(tmp_path: Path, mode: int) -> None:
    env_file = tmp_path / "openai.env"
    _write_env(env_file, "OPENAI_API_KEY=test-only\n", mode=mode)

    with pytest.raises(SecretConfigurationError, match="no broader than 0600"):
        load_openai_credentials(env_file)


def test_allows_stricter_owner_only_mode(tmp_path: Path) -> None:
    env_file = tmp_path / "openai.env"
    _write_env(env_file, "OPENAI_API_KEY=test-only\n", mode=0o400)

    assert load_openai_credentials(env_file).has_course is False


def test_rejects_symlink_even_when_target_is_secure(tmp_path: Path) -> None:
    target = tmp_path / "target.env"
    link = tmp_path / "openai.env"
    _write_env(target, "OPENAI_API_KEY=test-only\n")
    link.symlink_to(target)

    with pytest.raises(SecretConfigurationError, match="symlink"):
        load_openai_credentials(link)


def test_requires_primary_key_and_never_promotes_course(tmp_path: Path) -> None:
    env_file = tmp_path / "openai.env"
    _write_env(env_file, "OPENAI_COURSE_API_KEY=course-only\n")

    with pytest.raises(SecretConfigurationError, match="OPENAI_API_KEY is required"):
        load_openai_credentials(env_file)


def test_accepts_integrated_course_fallback_alias(tmp_path: Path) -> None:
    env_file = tmp_path / "openai.env"
    primary = "primary-value"
    fallback = "course-fallback-value"
    _write_env(
        env_file,
        "\n".join(
            [
                f"OPENAI_API_KEY={primary}",
                "OPENAI_PRIMARY_KEY_SOURCE=self_provided",
                f"OPENAI_API_KEY_COURSE_FALLBACK={fallback}",
            ]
        )
        + "\n",
    )

    credentials = load_openai_credentials(env_file)
    assert credentials.has_course is True
    assert credentials.make_client(lambda raw: raw == fallback, CredentialSource.COURSE) is True
    assert primary not in repr(credentials)
    assert fallback not in repr(credentials)


def test_rejects_conflicting_course_aliases_without_values_in_error(
    tmp_path: Path,
) -> None:
    env_file = tmp_path / "openai.env"
    first = "first-course-value"
    second = "second-course-value"
    _write_env(
        env_file,
        "\n".join(
            [
                "OPENAI_API_KEY=primary-value",
                f"OPENAI_COURSE_API_KEY={first}",
                f"COURSE_OPENAI_API_KEY={second}",
            ]
        )
        + "\n",
    )

    with pytest.raises(SecretConfigurationError) as caught:
        load_openai_credentials(env_file)
    assert first not in str(caught.value)
    assert second not in str(caught.value)
