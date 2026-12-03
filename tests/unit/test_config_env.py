"""Environment values that plugin hosts may leave empty or unexpanded."""

import os
from pathlib import Path

import pytest

from pixelforge_mcp import config as config_module
from pixelforge_mcp import server as server_module
from pixelforge_mcp.config import Config, default_config_path, env_value


@pytest.mark.parametrize(
    "raw",
    ["", "   ", "${user_config.google_api_key}", "${GOOGLE_API_KEY}", "${}"],
)
def test_env_value_ignores_empty_and_placeholders(
    monkeypatch: pytest.MonkeyPatch, raw: str
) -> None:
    monkeypatch.setenv("PIXELFORGE_TEST_VAR", raw)
    assert env_value("PIXELFORGE_TEST_VAR") is None


def test_env_value_returns_real_values(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PIXELFORGE_TEST_VAR", "  abc  ")
    assert env_value("PIXELFORGE_TEST_VAR") == "abc"
    monkeypatch.delenv("PIXELFORGE_TEST_VAR")
    assert env_value("PIXELFORGE_TEST_VAR") is None


def test_placeholder_api_key_does_not_shadow_service_account(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    for name in ("GOOGLE_API_KEY", "GOOGLE_GENERATIVE_AI_API_KEY", "GEMINI_API_KEY"):
        monkeypatch.setenv(name, "${user_config.google_api_key}")
    monkeypatch.setenv("GOOGLE_CLOUD_PROJECT", "example-project")
    monkeypatch.setenv("GOOGLE_APPLICATION_CREDENTIALS", "${user_config.creds}")
    monkeypatch.delenv("GOOGLE_GENAI_USE_VERTEXAI", raising=False)
    monkeypatch.delenv("GOOGLE_GENAI_USE_ENTERPRISE", raising=False)

    config = Config.load(tmp_path / "missing.yaml")

    assert config.imagen.api_key is None
    assert config.vertex.enabled is True
    assert config.backend == "vertex_ai"
    # The unexpanded credentials path was removed so google-auth falls back
    # to the other Application Default Credentials sources.
    assert "GOOGLE_APPLICATION_CREDENTIALS" not in os.environ


def test_empty_project_keeps_gemini_backend(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GOOGLE_API_KEY", "real-key")
    monkeypatch.setenv("GOOGLE_CLOUD_PROJECT", "")
    monkeypatch.delenv("GOOGLE_GENAI_USE_VERTEXAI", raising=False)
    monkeypatch.delenv("GOOGLE_GENAI_USE_ENTERPRISE", raising=False)
    config = Config.load()
    assert config.vertex.enabled is False
    assert config.backend == "gemini_api"


# ---------------------------------------------------------------------------
# Server-side file access: PIXELFORGE_CONFIG, _OUTPUT_DIR, _ALLOWED_INPUT_DIRS
# ---------------------------------------------------------------------------


def test_relative_output_dir_env_is_made_absolute(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PIXELFORGE_OUTPUT_DIR", "renders")
    config = Config.load(tmp_path / "missing.yaml")
    assert config.storage.output_dir == (tmp_path / "renders").resolve()
    assert config.storage.output_dir.is_dir()


def test_output_dir_env_overrides_the_config_file(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    config_file = tmp_path / "config.yaml"
    config_file.write_text(f"storage:\n  output_dir: {tmp_path / 'from_file'}\n")
    monkeypatch.setenv("PIXELFORGE_OUTPUT_DIR", str(tmp_path / "from_env"))
    config = Config.load(config_file)
    assert config.storage.output_dir == (tmp_path / "from_env").resolve()


def test_get_server_info_reports_an_absolute_output_dir(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    work = tmp_path / "work"
    work.mkdir()
    monkeypatch.chdir(work)
    monkeypatch.setenv("PIXELFORGE_OUTPUT_DIR", "out")
    monkeypatch.setattr(config_module, "_config", None)
    info = server_module.get_server_info()
    assert isinstance(info, dict)
    reported = Path(info["storage"]["output_directory"])
    assert reported.is_absolute()
    assert reported == (work / "out").resolve()
    # Changing directory later does not move the output directory.
    monkeypatch.chdir(tmp_path)
    info = server_module.get_server_info()
    assert isinstance(info, dict)
    assert Path(info["storage"]["output_directory"]) == reported
    assert info["storage"]["allowed_input_dirs"] == []


def test_default_output_dir_is_absolute(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.chdir(tmp_path)
    config = Config.load(tmp_path / "missing.yaml")
    assert config.storage.output_dir == (tmp_path / "generated_images").resolve()


def test_config_env_selects_the_yaml_file(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    config_file = tmp_path / "elsewhere" / "pixelforge.yaml"
    config_file.parent.mkdir()
    config_file.write_text(
        "server:\n  log_level: DEBUG\n"
        f"storage:\n  output_dir: {tmp_path / 'yaml_out'}\n"
    )
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PIXELFORGE_CONFIG", str(config_file))
    assert default_config_path() == config_file
    config = Config.load()
    assert config.server.log_level == "DEBUG"
    assert config.storage.output_dir == (tmp_path / "yaml_out").resolve()


def test_config_env_expands_home(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("PIXELFORGE_CONFIG", "~/pf.yaml")
    assert default_config_path() == tmp_path / "pf.yaml"


@pytest.mark.parametrize("raw", ["", "${user_config.output_dir}", "${OUT}"])
def test_empty_or_placeholder_file_access_vars_are_ignored(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, raw: str
) -> None:
    monkeypatch.chdir(tmp_path)
    for name in ("PIXELFORGE_OUTPUT_DIR", "PIXELFORGE_ALLOWED_INPUT_DIRS"):
        monkeypatch.setenv(name, raw)
    monkeypatch.setenv("PIXELFORGE_CONFIG", raw)
    assert default_config_path() == Path("config/config.yaml")
    config = Config.load()
    assert config.storage.output_dir == (tmp_path / "generated_images").resolve()
    assert config.storage.allowed_input_dirs == []


def test_allowed_input_dirs_split_on_pathsep(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    first, second = tmp_path / "a", tmp_path / "b"
    monkeypatch.setenv(
        "PIXELFORGE_ALLOWED_INPUT_DIRS",
        os.pathsep.join([str(first), "", f" {second} "]),
    )
    config = Config.load(tmp_path / "missing.yaml")
    assert config.storage.allowed_input_dirs == [first.resolve(), second.resolve()]


def test_allowlist_is_off_by_default(tmp_path: Path) -> None:
    config = Config.load(tmp_path / "missing.yaml")
    assert config.storage.allowed_input_dirs == []


# ------------------------------------------------------------------
# Billed-call limits
# ------------------------------------------------------------------


def test_limits_default_when_unset(tmp_path: Path) -> None:
    config = Config.load(tmp_path / "missing.yaml")
    assert config.limits.max_concurrent_billed_calls == 4
    assert config.limits.max_billed_units_per_minute == 60


def test_limit_env_vars_override_yaml(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    path = tmp_path / "config.yaml"
    path.write_text(
        "limits:\n  max_concurrent_billed_calls: 2\n"
        "  max_billed_units_per_minute: 30\n"
    )
    assert Config.load(path).limits.max_concurrent_billed_calls == 2
    assert Config.load(path).limits.max_billed_units_per_minute == 30
    monkeypatch.setenv("PIXELFORGE_MAX_CONCURRENT_BILLED_CALLS", "8")
    monkeypatch.setenv("PIXELFORGE_MAX_BILLED_UNITS_PER_MINUTE", " 0 ")
    config = Config.load(path)
    assert config.limits.max_concurrent_billed_calls == 8
    assert config.limits.max_billed_units_per_minute == 0


@pytest.mark.parametrize("raw", ["abc", "2.5", "-1", "${user_config.limit}", ""])
def test_unusable_limit_env_values_are_ignored(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, raw: str
) -> None:
    monkeypatch.setenv("PIXELFORGE_MAX_CONCURRENT_BILLED_CALLS", raw)
    monkeypatch.setenv("PIXELFORGE_MAX_BILLED_UNITS_PER_MINUTE", raw)
    config = Config.load(tmp_path / "missing.yaml")
    assert config.limits.max_concurrent_billed_calls == 4
    assert config.limits.max_billed_units_per_minute == 60


def test_negative_yaml_limit_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "config.yaml"
    path.write_text("limits:\n  max_billed_units_per_minute: -5\n")
    with pytest.raises(ValueError):
        Config.load(path)


def test_get_server_info_reports_limits(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("PIXELFORGE_MAX_CONCURRENT_BILLED_CALLS", "0")
    monkeypatch.setenv("PIXELFORGE_MAX_BILLED_UNITS_PER_MINUTE", "120")
    monkeypatch.setattr(
        config_module, "_config", Config.load(tmp_path / "missing.yaml")
    )
    info = server_module.get_server_info()
    assert isinstance(info, dict)
    assert info["limits"] == {
        "max_concurrent_billed_calls": 0,
        "max_billed_units_per_minute": 120,
        "unit": "one image, one analysis/evaluation/prompt call, "
        "or one second of video",
    }
