"""Unit tests for configuration management."""

from pathlib import Path

import pytest
import yaml

from pixelforge_mcp.config import (
    VERSION,
    Config,
    ImagenConfig,
    MaskedStr,
    ServerConfig,
    StorageConfig,
    VertexConfig,
    get_config,
    reload_config,
)

CREDENTIAL_ENV_VARS = (
    "GOOGLE_API_KEY",
    "GOOGLE_GENERATIVE_AI_API_KEY",
    "GEMINI_API_KEY",
    "GOOGLE_CLOUD_PROJECT",
    "GOOGLE_CLOUD_LOCATION",
    "GOOGLE_GENAI_USE_VERTEXAI",
    "GOOGLE_GENAI_USE_ENTERPRISE",
)


class TestImagenConfig:
    """Tests for ImagenConfig model."""

    def test_default_values(self):
        """Test ImagenConfig uses correct defaults."""
        config = ImagenConfig()
        assert config.default_model == "gemini-nano-banana-3"
        assert config.default_aspect_ratio == "1:1"
        assert config.default_temperature == 0.7
        assert config.safety_setting == "preset:strict"
        assert config.api_key is None

    def test_example_config_keeps_the_packaged_default_model(self):
        """The example is copied to config.yaml, so it must not pin an older model."""
        example = Config.load(
            Path(__file__).parents[2] / "config" / "config.example.yaml"
        )
        assert example.imagen.default_model == ImagenConfig().default_model

    def test_temperature_validation_valid(self):
        """Test temperature validation accepts valid values."""
        config = ImagenConfig(default_temperature=0.0)
        assert config.default_temperature == 0.0

        config = ImagenConfig(default_temperature=1.0)
        assert config.default_temperature == 1.0

        config = ImagenConfig(default_temperature=2.0)
        assert config.default_temperature == 2.0

        config = ImagenConfig(default_temperature=0.5)
        assert config.default_temperature == 0.5

    def test_temperature_validation_invalid(self):
        """Test temperature validation rejects invalid values."""
        with pytest.raises(ValueError, match="Temperature must be between 0 and 2"):
            ImagenConfig(default_temperature=-0.1)

        with pytest.raises(ValueError, match="Temperature must be between 0 and 2"):
            ImagenConfig(default_temperature=2.1)


class TestStorageConfig:
    """Tests for StorageConfig model."""

    def test_default_values(self, tmp_path, monkeypatch):
        """The default output directory is generated_images, made absolute."""
        monkeypatch.chdir(tmp_path)
        config = StorageConfig()
        assert config.output_dir == (tmp_path / "generated_images").resolve()
        assert config.output_dir.is_absolute()
        # The default directory is created on first write, not at load.
        assert not config.output_dir.exists()
        assert config.allowed_input_dirs == []

    def test_relative_output_dir_is_resolved(self, tmp_path, monkeypatch):
        """A relative output_dir is resolved against the working directory."""
        monkeypatch.chdir(tmp_path)
        config = StorageConfig(output_dir=Path("out/images"))
        assert config.output_dir == (tmp_path / "out" / "images").resolve()

    def test_home_is_expanded(self, tmp_path, monkeypatch):
        """A leading ~ in output_dir and allowed_input_dirs is expanded."""
        monkeypatch.setenv("HOME", str(tmp_path))
        config = StorageConfig(
            output_dir=Path("~/pf-out"), allowed_input_dirs=[Path("~/in")]
        )
        assert config.output_dir == (tmp_path / "pf-out").resolve()
        assert config.allowed_input_dirs == [(tmp_path / "in").resolve()]

    def test_output_dir_creation(self, tmp_path):
        """Test output directory is created if it doesn't exist."""
        output_dir = tmp_path / "test_images"
        assert not output_dir.exists()

        StorageConfig(output_dir=output_dir)
        assert output_dir.exists()
        assert output_dir.is_dir()


class TestServerConfig:
    """Tests for ServerConfig model."""

    def test_default_values(self):
        """Test ServerConfig uses correct defaults."""
        config = ServerConfig()
        assert config.name == "pixelforge-mcp"
        assert config.version == VERSION
        assert config.log_level == "INFO"

    def test_version_cannot_be_overridden(self, caplog):
        """A different version is replaced by VERSION and logged once."""
        with caplog.at_level("WARNING", logger="pixelforge_mcp.config"):
            config = ServerConfig(version="0.0.1")
        assert config.version == VERSION
        warnings = [r for r in caplog.records if "server.version" in r.getMessage()]
        assert len(warnings) == 1
        assert "'0.0.1'" in warnings[0].getMessage()

    def test_matching_version_does_not_warn(self, caplog):
        """Passing the running version is accepted silently."""
        with caplog.at_level("WARNING", logger="pixelforge_mcp.config"):
            config = ServerConfig(version=VERSION)
        assert config.version == VERSION
        assert not caplog.records


class TestConfig:
    """Tests for main Config model."""

    def test_default_values(self):
        """Test Config uses correct defaults."""
        config = Config()
        assert isinstance(config.imagen, ImagenConfig)
        assert isinstance(config.storage, StorageConfig)
        assert isinstance(config.server, ServerConfig)

    def test_load_from_empty_file(self, tmp_path):
        """Test loading config from empty YAML file."""
        config_file = tmp_path / "config.yaml"
        config_file.write_text("")

        config = Config.load(config_file)
        assert isinstance(config, Config)
        assert config.server.name == "pixelforge-mcp"

    def test_load_from_yaml_file(self, tmp_path, monkeypatch):
        """Test loading config from YAML file."""
        monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
        monkeypatch.delenv("GOOGLE_GENERATIVE_AI_API_KEY", raising=False)
        monkeypatch.delenv("GEMINI_API_KEY", raising=False)

        config_file = tmp_path / "config.yaml"
        config_data = {
            "imagen": {
                "api_key": "test-key",
                "default_model": "custom-model",
                "default_temperature": 0.9,
            },
            "storage": {
                "output_dir": str(tmp_path / "images"),
            },
            "server": {
                "log_level": "DEBUG",
            },
        }
        config_file.write_text(yaml.dump(config_data))

        config = Config.load(config_file)
        assert config.imagen.api_key == "test-key"
        assert config.imagen.default_model == "custom-model"
        assert config.imagen.default_temperature == 0.9
        assert config.server.log_level == "DEBUG"

    def test_load_ignores_version_in_file(self, tmp_path, caplog):
        """server.version in a config file warns and changes nothing else."""
        config_file = tmp_path / "config.yaml"
        config_file.write_text(
            yaml.dump({"server": {"version": "0.0.1", "log_level": "DEBUG"}})
        )

        with caplog.at_level("WARNING", logger="pixelforge_mcp.config"):
            config = Config.load(config_file)

        assert config.server.version == VERSION
        assert config.server.name == "pixelforge-mcp"
        assert config.server.log_level == "DEBUG"
        warnings = [r for r in caplog.records if "server.version" in r.getMessage()]
        assert len(warnings) == 1
        assert warnings[0].levelname == "WARNING"

    def test_load_with_env_override(self, tmp_path, monkeypatch):
        """Test environment variables override config file."""
        config_file = tmp_path / "config.yaml"
        config_data = {
            "imagen": {
                "api_key": "file-key",
            }
        }
        config_file.write_text(yaml.dump(config_data))

        # Set environment variable
        monkeypatch.setenv("GOOGLE_API_KEY", "env-key")

        config = Config.load(config_file)
        assert config.imagen.api_key == "env-key"

    def test_load_nonexistent_file(self, tmp_path):
        """Test loading from non-existent file returns defaults."""
        config_file = tmp_path / "nonexistent.yaml"
        config = Config.load(config_file)
        assert isinstance(config, Config)
        assert config.server.name == "pixelforge-mcp"

    def test_save_config(self, tmp_path, monkeypatch):
        """Test saving config to file (API key is never persisted)."""
        monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
        monkeypatch.delenv("GOOGLE_GENERATIVE_AI_API_KEY", raising=False)
        monkeypatch.delenv("GEMINI_API_KEY", raising=False)

        config_file = tmp_path / "config.yaml"

        config = Config(
            imagen=ImagenConfig(
                api_key=MaskedStr("test-key"),
                default_temperature=0.8,
            ),
            server=ServerConfig(
                name="pixelforge-mcp", version="0.7.0", log_level="DEBUG"
            ),
        )

        config.save(config_file)

        # Verify file was created
        assert config_file.exists()

        # API key must NOT be persisted to disk (security)
        raw = config_file.read_text()
        assert "test-key" not in raw
        # The version comes from the package, so it is not written either
        assert "version" not in yaml.safe_load(raw)["server"]

        # Load and verify non-secret settings survive round-trip
        loaded_config = Config.load(config_file)
        assert loaded_config.imagen.api_key is None  # Not in file
        assert loaded_config.imagen.default_temperature == 0.8
        assert loaded_config.server.log_level == "DEBUG"


class TestConfigSingleton:
    """Tests for global config instance."""

    def test_get_config_returns_instance(self):
        """Test get_config returns a Config instance."""
        config = get_config()
        assert isinstance(config, Config)

    def test_get_config_returns_same_instance(self):
        """Test get_config returns the same instance."""
        config1 = get_config()
        config2 = get_config()
        assert config1 is config2

    def test_reload_config(self, tmp_path):
        """Test reload_config reloads from file."""
        # Import the module to reset the global
        import pixelforge_mcp.config as config_module

        # Reset the global config
        config_module._config = None

        # First get config
        config1 = get_config()

        # Reset again and create a different config
        config_module._config = None

        # Call reload_config
        reload_config()
        config2 = get_config()

        # Should be different instance
        assert config2 is not config1
        # But same type
        assert isinstance(config2, Config)


class TestVertexConfig:
    """Tests for VertexConfig model."""

    def test_default_values(self):
        """Vertex AI is off by default and targets the global location."""
        config = VertexConfig()
        assert config.project_id is None
        assert config.location == "global"
        assert config.enabled is False
        assert config.prefer is False


class TestBackendSelection:
    """Tests for Config.backend and the environment variables behind it."""

    @pytest.fixture(autouse=True)
    def _clear_credential_env(self, monkeypatch):
        for var in CREDENTIAL_ENV_VARS:
            monkeypatch.delenv(var, raising=False)

    @staticmethod
    def _load(tmp_path):
        return Config.load(tmp_path / "config.yaml")

    def test_no_credentials_defaults_to_gemini_api(self, tmp_path):
        config = self._load(tmp_path)
        assert config.backend == "gemini_api"
        assert config.vertex.enabled is False
        assert config.vertex.project_id is None

    def test_api_key_only_selects_gemini_api(self, tmp_path, monkeypatch):
        monkeypatch.setenv("GOOGLE_API_KEY", "test-key")

        config = self._load(tmp_path)

        assert config.backend == "gemini_api"
        assert config.vertex.enabled is False

    def test_project_only_selects_vertex_ai(self, tmp_path, monkeypatch):
        monkeypatch.setenv("GOOGLE_CLOUD_PROJECT", "my-project")

        config = self._load(tmp_path)

        assert config.backend == "vertex_ai"
        assert config.vertex.enabled is True
        assert config.vertex.project_id == "my-project"
        assert config.vertex.location == "global"
        assert config.vertex.prefer is False
        assert config.imagen.api_key is None

    def test_api_key_and_project_select_gemini_api(self, tmp_path, monkeypatch):
        monkeypatch.setenv("GEMINI_API_KEY", "test-key")
        monkeypatch.setenv("GOOGLE_CLOUD_PROJECT", "my-project")

        config = self._load(tmp_path)

        assert config.backend == "gemini_api"
        assert config.vertex.enabled is True
        assert config.vertex.prefer is False

    def test_use_vertexai_flag_prefers_vertex_ai(self, tmp_path, monkeypatch):
        monkeypatch.setenv("GOOGLE_API_KEY", "test-key")
        monkeypatch.setenv("GOOGLE_CLOUD_PROJECT", "my-project")
        monkeypatch.setenv("GOOGLE_GENAI_USE_VERTEXAI", "true")

        config = self._load(tmp_path)

        assert config.backend == "vertex_ai"
        assert config.vertex.prefer is True
        assert config.imagen.api_key == "test-key"

    @pytest.mark.parametrize("value", ["true", "TRUE", " True ", "1", "yes", "on"])
    def test_truthy_use_vertexai_values(self, tmp_path, monkeypatch, value):
        monkeypatch.setenv("GOOGLE_API_KEY", "test-key")
        monkeypatch.setenv("GOOGLE_CLOUD_PROJECT", "my-project")
        monkeypatch.setenv("GOOGLE_GENAI_USE_VERTEXAI", value)

        config = self._load(tmp_path)

        assert config.vertex.prefer is True
        assert config.backend == "vertex_ai"

    @pytest.mark.parametrize("value", ["false", "0", "no", "off", ""])
    def test_falsy_use_vertexai_values(self, tmp_path, monkeypatch, value):
        monkeypatch.setenv("GOOGLE_API_KEY", "test-key")
        monkeypatch.setenv("GOOGLE_CLOUD_PROJECT", "my-project")
        monkeypatch.setenv("GOOGLE_GENAI_USE_VERTEXAI", value)

        config = self._load(tmp_path)

        assert config.vertex.prefer is False
        assert config.backend == "gemini_api"

    def test_use_enterprise_flag_prefers_vertex_ai(self, tmp_path, monkeypatch):
        """GOOGLE_GENAI_USE_ENTERPRISE is the SDK's newer name for the switch."""
        monkeypatch.setenv("GOOGLE_API_KEY", "test-key")
        monkeypatch.setenv("GOOGLE_CLOUD_PROJECT", "my-project")
        monkeypatch.setenv("GOOGLE_GENAI_USE_ENTERPRISE", "1")

        config = self._load(tmp_path)

        assert config.vertex.prefer is True
        assert config.backend == "vertex_ai"

    def test_location_env_overrides_default(self, tmp_path, monkeypatch):
        monkeypatch.setenv("GOOGLE_CLOUD_PROJECT", "my-project")
        monkeypatch.setenv("GOOGLE_CLOUD_LOCATION", "us")

        config = self._load(tmp_path)

        assert config.vertex.location == "us"

    def test_location_env_overrides_file(self, tmp_path, monkeypatch):
        config_file = tmp_path / "config.yaml"
        config_file.write_text(
            yaml.dump({"vertex": {"project_id": "my-project", "location": "us"}})
        )
        monkeypatch.setenv("GOOGLE_CLOUD_LOCATION", "europe-west4")

        config = Config.load(config_file)

        assert config.vertex.location == "europe-west4"
        assert config.vertex.project_id == "my-project"

    def test_vertex_section_from_file(self, tmp_path, monkeypatch):
        config_file = tmp_path / "config.yaml"
        config_file.write_text(
            yaml.dump(
                {
                    "vertex": {
                        "project_id": "my-project",
                        "enabled": True,
                        "prefer": True,
                        "location": "global",
                    }
                }
            )
        )
        monkeypatch.setenv("GOOGLE_API_KEY", "test-key")

        config = Config.load(config_file)

        assert config.backend == "vertex_ai"
        assert config.vertex.project_id == "my-project"
        assert config.vertex.prefer is True

    def test_backend_property_without_environment(self, tmp_path):
        storage = StorageConfig(output_dir=tmp_path)

        assert Config(storage=storage).backend == "gemini_api"
        assert (
            Config(
                storage=storage,
                vertex=VertexConfig(project_id="my-project", enabled=True),
            ).backend
            == "vertex_ai"
        )
        assert (
            Config(
                storage=storage,
                imagen=ImagenConfig(api_key=MaskedStr("test-key")),
                vertex=VertexConfig(project_id="my-project", enabled=True),
            ).backend
            == "gemini_api"
        )
        assert (
            Config(
                storage=storage,
                imagen=ImagenConfig(api_key=MaskedStr("test-key")),
                vertex=VertexConfig(project_id="my-project", enabled=True, prefer=True),
            ).backend
            == "vertex_ai"
        )
