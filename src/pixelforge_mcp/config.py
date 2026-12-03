"""Configuration management for the PixelForge MCP server."""

import logging
import os
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml
from pydantic import BaseModel, Field, SecretStr, field_validator, model_validator

# The package version. This is the only place it is set in the source:
# serverInfo, get_server_info and the startup log all read it, and
# scripts/set_version.py rewrites this line.
VERSION = "0.12.0"

logger = logging.getLogger(__name__)


class MaskedStr(SecretStr):
    """A string that masks its value in repr/str.

    Supports equality comparison with plain strings.
    """

    def __eq__(self, other: object) -> bool:
        if isinstance(other, SecretStr):
            return self.get_secret_value() == other.get_secret_value()
        if isinstance(other, str):
            return self.get_secret_value() == other
        return NotImplemented

    def __hash__(self) -> int:
        return hash(self.get_secret_value())


class ImagenConfig(BaseModel):
    """Image generation defaults."""

    api_key: Optional[MaskedStr] = Field(default=None, description="Google API key")
    default_model: str = Field(
        default="gemini-nano-banana-2.1",
        description="Default image generation model",
    )
    default_aspect_ratio: str = Field(default="1:1", description="Default aspect ratio")
    default_temperature: float = Field(default=0.7, description="Default temperature")
    safety_setting: str = Field(
        default="preset:strict", description="Safety filter preset"
    )

    @field_validator("default_temperature")
    @classmethod
    def validate_temperature(cls, v: float) -> float:
        """Ensure temperature is between 0 and 2."""
        if not 0 <= v <= 2:
            raise ValueError("Temperature must be between 0 and 2")
        return v


class StorageConfig(BaseModel):
    """Storage configuration."""

    output_dir: Path = Field(
        default=Path("./generated_images"),
        description="Directory for generated images. A relative path is "
        "resolved against the working directory once, at load time.",
        # Run the validator on the default too, so the path is always absolute.
        validate_default=True,
    )
    allowed_input_dirs: List[Path] = Field(
        default_factory=list,
        description="Directories input images and videos must be inside. "
        "The output directory is always allowed as well. "
        "Empty (the default) allows any readable path.",
    )

    @field_validator("output_dir")
    @classmethod
    def resolve_output_dir(cls, v: Path) -> Path:
        """Make the output directory absolute, whatever the working directory."""
        return v.expanduser().resolve()

    @model_validator(mode="after")
    def create_output_dir(self) -> "StorageConfig":
        """Create a configured output directory if it doesn't exist.

        The default directory is created by the first tool that writes to
        it, so starting the server leaves the working directory untouched.
        """
        if "output_dir" in self.model_fields_set:
            self.output_dir.mkdir(parents=True, exist_ok=True)
        return self

    @field_validator("allowed_input_dirs")
    @classmethod
    def resolve_allowed_dirs(cls, v: List[Path]) -> List[Path]:
        """Resolve each allowed input directory to an absolute path."""
        return [p.expanduser().resolve() for p in v]


class ServerConfig(BaseModel):
    """MCP server configuration."""

    name: str = Field(default="pixelforge-mcp", description="Server name")
    version: str = Field(
        default=VERSION,
        description="Package version (read-only; a config file value is ignored)",
    )
    log_level: str = Field(default="INFO", description="Logging level")

    @field_validator("version", mode="before")
    @classmethod
    def _pin_version(cls, v: object) -> str:
        """Always report the package version, whatever the config file says."""
        if v is not None and v != VERSION:
            logger.warning(
                "Ignoring server.version=%r from the config file; running %s",
                v,
                VERSION,
            )
        return VERSION


BACKEND_GEMINI_API = "gemini_api"
BACKEND_VERTEX_AI = "vertex_ai"

_TRUTHY = {"1", "true", "yes", "on"}

# Switches the google-genai SDK itself reads to route requests to Vertex AI.
# GOOGLE_GENAI_USE_ENTERPRISE is the newer name; both are accepted.
VERTEX_SWITCH_ENV_VARS = ("GOOGLE_GENAI_USE_VERTEXAI", "GOOGLE_GENAI_USE_ENTERPRISE")


def env_flag(name: str) -> bool:
    """True when an environment variable holds 1, true, yes, or on."""
    return os.getenv(name, "").strip().lower() in _TRUTHY


# Plugin hosts substitute user-provided settings into the server
# environment. An option the user left empty arrives as "" or, in some
# hosts, as the unexpanded placeholder (for example ${user_config.key}).
# Neither is a usable value.
_PLACEHOLDER = re.compile(r"^\$\{[^}]*\}$")


def env_value(name: str) -> Optional[str]:
    """Return a non-empty environment variable, ignoring placeholders."""
    value = os.getenv(name)
    if value is None:
        return None
    value = value.strip()
    if not value or _PLACEHOLDER.match(value):
        return None
    return value


# Server-side file access settings. Directories come from the server
# configuration, not from the client (PixelForge does not use Roots).
CONFIG_PATH_ENV = "PIXELFORGE_CONFIG"
OUTPUT_DIR_ENV = "PIXELFORGE_OUTPUT_DIR"
ALLOWED_INPUT_DIRS_ENV = "PIXELFORGE_ALLOWED_INPUT_DIRS"
DEFAULT_CONFIG_PATH = Path("config/config.yaml")

# Opt-in resource_link content blocks for the files a tool saved. Off by
# default: hosts differ in how they open file:// links, and the server has no
# resources a client could read the link through.
RESOURCE_LINKS_ENV = "PIXELFORGE_RESOURCE_LINKS"


def resource_links_enabled() -> bool:
    """True when PIXELFORGE_RESOURCE_LINKS is 1, true, yes or on."""
    return env_flag(RESOURCE_LINKS_ENV)


def default_config_path() -> Path:
    """The config file: PIXELFORGE_CONFIG, else config/config.yaml."""
    configured = env_value(CONFIG_PATH_ENV)
    if configured:
        return Path(configured).expanduser()
    return DEFAULT_CONFIG_PATH


def prefer_vertex_from_env() -> bool:
    """True when either SDK switch asks for Vertex AI."""
    return any(env_flag(name) for name in VERTEX_SWITCH_ENV_VARS)


class VertexConfig(BaseModel):
    """Optional Vertex AI backend configuration.

    When a Google Cloud project is configured and Application Default
    Credentials are available (for example a service account key in
    ``GOOGLE_APPLICATION_CREDENTIALS``), every tool can run through
    Vertex AI instead of the Gemini API key.
    """

    project_id: Optional[str] = Field(
        default=None, description="Google Cloud project ID"
    )
    location: str = Field(
        default="global",
        description="Vertex AI location. The current Gemini image and text "
        "models are served from the global endpoint.",
    )
    enabled: bool = Field(
        default=False, description="Whether Vertex AI credentials are configured"
    )
    prefer: bool = Field(
        default=False,
        description="Use Vertex AI even when an API key is also configured "
        "(GOOGLE_GENAI_USE_VERTEXAI=true or GOOGLE_GENAI_USE_ENTERPRISE=true)",
    )


# Limits on billed tool calls. 0 turns a limit off.
MAX_CONCURRENT_BILLED_CALLS_ENV = "PIXELFORGE_MAX_CONCURRENT_BILLED_CALLS"
MAX_BILLED_UNITS_PER_MINUTE_ENV = "PIXELFORGE_MAX_BILLED_UNITS_PER_MINUTE"
DEFAULT_MAX_CONCURRENT_BILLED_CALLS = 4
DEFAULT_MAX_BILLED_UNITS_PER_MINUTE = 60


class LimitsConfig(BaseModel):
    """Limits on tools that call Google and are billed.

    A billed unit is one image, one analysis, evaluation or prompt call, or
    one second of video. 0 turns a limit off.
    """

    max_concurrent_billed_calls: int = Field(
        default=DEFAULT_MAX_CONCURRENT_BILLED_CALLS,
        ge=0,
        description="Billed tool calls that may run at once (0: no limit)",
    )
    max_billed_units_per_minute: int = Field(
        default=DEFAULT_MAX_BILLED_UNITS_PER_MINUTE,
        ge=0,
        description="Billed units admitted in any 60-second window (0: no limit)",
    )


def _limit_from_env(name: str) -> Optional[int]:
    """A non-negative integer limit from the environment, else None.

    A value that is not a whole number, or is negative, is ignored with a
    warning so a typo cannot stop the server from starting.
    """
    raw = env_value(name)
    if raw is None:
        return None
    try:
        value = int(raw)
    except ValueError:
        logger.warning("Ignoring %s=%r: not a whole number", name, raw)
        return None
    if value < 0:
        logger.warning("Ignoring %s=%r: must be 0 or more", name, raw)
        return None
    return value


class Config(BaseModel):
    """Main configuration."""

    imagen: ImagenConfig = Field(default_factory=lambda: ImagenConfig())
    storage: StorageConfig = Field(default_factory=lambda: StorageConfig())
    server: ServerConfig = Field(default_factory=lambda: ServerConfig())
    vertex: VertexConfig = Field(default_factory=lambda: VertexConfig())
    limits: LimitsConfig = Field(default_factory=lambda: LimitsConfig())

    @property
    def backend(self) -> str:
        """Which Google backend serves requests.

        An API key selects the Gemini API. Vertex AI is used when it is
        explicitly preferred, or when a project is configured and no API
        key is set.
        """
        if self.vertex.prefer:
            return BACKEND_VERTEX_AI
        if self.vertex.enabled and not self.imagen.api_key:
            return BACKEND_VERTEX_AI
        return BACKEND_GEMINI_API

    @classmethod
    def load(cls, config_path: Optional[Path] = None) -> "Config":
        """Load configuration from file and environment variables."""
        if config_path is None:
            config_path = default_config_path()

        # Load from file if exists
        config_data: Dict[str, Any] = {}
        if config_path.exists():
            with open(config_path) as f:
                config_data = yaml.safe_load(f) or {}

        # Override with environment variables
        # Try multiple common env var names
        api_key = (
            env_value("GOOGLE_API_KEY")
            or env_value("GOOGLE_GENERATIVE_AI_API_KEY")
            or env_value("GEMINI_API_KEY")
        )
        if api_key:
            config_data.setdefault("imagen", {})["api_key"] = api_key

        # Auto-detect Vertex AI. These are the same variables the
        # google-genai SDK and google-github-actions/auth use.
        project_id = env_value("GOOGLE_CLOUD_PROJECT")
        if project_id:
            config_data.setdefault("vertex", {})["project_id"] = project_id
            config_data["vertex"]["enabled"] = True
        # google-auth reads this variable itself; an empty or unexpanded
        # value would make it fail with a missing-file error.
        if env_value("GOOGLE_APPLICATION_CREDENTIALS") is None:
            os.environ.pop("GOOGLE_APPLICATION_CREDENTIALS", None)
        location = env_value("GOOGLE_CLOUD_LOCATION")
        if location:
            config_data.setdefault("vertex", {})["location"] = location
        if prefer_vertex_from_env():
            config_data.setdefault("vertex", {})["prefer"] = True

        # File access set by the server operator, never by tool arguments.
        output_dir = env_value(OUTPUT_DIR_ENV)
        if output_dir:
            config_data.setdefault("storage", {})["output_dir"] = output_dir
        allowed = env_value(ALLOWED_INPUT_DIRS_ENV)
        if allowed:
            config_data.setdefault("storage", {})["allowed_input_dirs"] = [
                part.strip() for part in allowed.split(os.pathsep) if part.strip()
            ]

        # Billed-call limits.
        for env_name, key in (
            (MAX_CONCURRENT_BILLED_CALLS_ENV, "max_concurrent_billed_calls"),
            (MAX_BILLED_UNITS_PER_MINUTE_ENV, "max_billed_units_per_minute"),
        ):
            limit = _limit_from_env(env_name)
            if limit is not None:
                limits = config_data.get("limits")
                if not isinstance(limits, dict):
                    limits = config_data["limits"] = {}
                limits[key] = limit

        return cls(**config_data)

    def save(self, config_path: Optional[Path] = None) -> None:
        """Save configuration to file."""
        if config_path is None:
            config_path = default_config_path()

        config_path.parent.mkdir(parents=True, exist_ok=True)

        # Convert to dict with proper serialization
        data = self.model_dump()
        # Never persist API keys to disk — they should come from env vars
        if "imagen" in data:
            data["imagen"].pop("api_key", None)
        # The version comes from the package, never from the file
        if "server" in data:
            data["server"].pop("version", None)
        # Convert Path objects to strings
        if "storage" in data:
            storage = data["storage"]
            if "output_dir" in storage:
                storage["output_dir"] = str(storage["output_dir"])
            if "allowed_input_dirs" in storage:
                storage["allowed_input_dirs"] = [
                    str(d) for d in storage["allowed_input_dirs"]
                ]

        with open(config_path, "w") as f:
            yaml.dump(data, f, default_flow_style=False)


# Global config instance
_config: Optional[Config] = None


def get_config() -> Config:
    """Get the global configuration instance."""
    global _config
    if _config is None:
        _config = Config.load()
    return _config


def reload_config() -> None:
    """Reload configuration from file."""
    global _config
    _config = Config.load()
