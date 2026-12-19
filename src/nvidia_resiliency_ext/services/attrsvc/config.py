# SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Service-layer configuration for nvidia_resiliency_ext.services.attrsvc HTTP service.

Core constants and ErrorCode are in the library layer:
    from nvidia_resiliency_ext.attribution import ErrorCode, MIN_FILE_SIZE_KB, ...

This module contains HTTP/service-specific settings only.
"""

import logging
import os
import re
from dataclasses import dataclass
from logging.handlers import RotatingFileHandler
from urllib.parse import unquote, urlparse

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

# Re-export ErrorCode from library layer so service consumers can use:
#   from nvidia_resiliency_ext.services.attrsvc.config import ErrorCode
from nvidia_resiliency_ext.attribution.orchestration.config import (
    DEFAULT_LLM_BASE_URL as DEFAULT_LLM_BASE_URL,
)
from nvidia_resiliency_ext.attribution.orchestration.config import (
    DEFAULT_LLM_MODEL as DEFAULT_LLM_MODEL,
)
from nvidia_resiliency_ext.attribution.orchestration.config import ErrorCode as ErrorCode

logger = logging.getLogger(__name__)

_LOG_FORMAT = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"

#: Cap the on-disk log at four rotations of 64 MiB. Large enough that an
#: ordinary run never rotates - the deployed service writes under a megabyte a
#: month at INFO - and small enough that a DEBUG run cannot quietly fill a
#: mount that other work depends on.
_LOG_FILE_MAX_BYTES = 64 * 1024 * 1024
_LOG_FILE_BACKUPS = 3

# Service-specific constants
DEFAULT_HOST = "127.0.0.1"

DEFAULT_PORT = 8000
PRINT_PREVIEW_MAX_BYTES = 4096  # Max bytes to return for /print endpoint


@dataclass(frozen=True)
class ServiceEndpoint:
    """Resolved attrsvc bind endpoint."""

    host: str = DEFAULT_HOST
    port: int = DEFAULT_PORT
    uds_path: str = ""

    @property
    def is_uds(self) -> bool:
        return bool(self.uds_path)

    @property
    def display_url(self) -> str:
        if self.uds_path:
            return f"unix://{self.uds_path}"
        return f"http://{self.host}:{self.port}"


def _normalize_uds_path(value: str) -> str:
    path = os.path.abspath(os.path.expanduser(value.strip()))
    parent = os.path.dirname(path)
    if not os.path.isdir(parent):
        raise ValueError(f"UDS path parent directory does not exist: {parent}")
    if not os.access(parent, os.W_OK | os.X_OK):
        raise ValueError(f"UDS path parent directory is not writable/searchable: {parent}")
    return path


def parse_service_endpoint(
    endpoint: str,
    *,
    host: str = DEFAULT_HOST,
    port: int = DEFAULT_PORT,
) -> ServiceEndpoint:
    """Resolve the bind endpoint from unified endpoint or HOST/PORT."""
    value = (endpoint or "").strip()
    if value:
        if value.startswith("unix://"):
            parsed = urlparse(value)
            if parsed.netloc and parsed.path:
                path = f"/{parsed.netloc}{parsed.path}"
            else:
                path = parsed.path or parsed.netloc
            path = _normalize_uds_path(unquote(path))
            return ServiceEndpoint(uds_path=path)

        if value.startswith("/"):
            path = _normalize_uds_path(value)
            return ServiceEndpoint(uds_path=path)

        if "://" not in value:
            value = f"http://{value}"
        parsed = urlparse(value)
        if parsed.scheme != "http":
            raise ValueError(
                "ENDPOINT must use http://, unix://, or an absolute socket path; " f"got {endpoint}"
            )
        if parsed.path not in ("", "/"):
            raise ValueError(f"ENDPOINT must not include a path component: {endpoint}")
        bind_host = parsed.hostname or host
        bind_port = parsed.port if parsed.port is not None else port
        if not 1 <= int(bind_port) <= 65535:
            raise ValueError(f"ENDPOINT port must be between 1 and 65535, got {bind_port}")
        return ServiceEndpoint(
            host=bind_host,
            port=int(bind_port),
        )

    return ServiceEndpoint(host=host, port=port)


def _normalize_optional_override(value: object) -> object:
    if isinstance(value, str):
        value = value.strip()
        return value or None
    return value


class Settings(BaseSettings):
    """Typed configuration loaded from environment/.env (pydantic-settings v2).

    Attribution fields are translated into either a direct Restart Agent config
    or the legacy controller config by
    :class:`~nvidia_resiliency_ext.services.attrsvc.service.AttributionHttpAdapter`;
    unset fields keep direct Restart Agent defaults.

    ``LOG_LEVEL`` sets the root log level and FastAPI ``debug`` (when ``LOG_LEVEL`` is ``DEBUG``).
    Allowed values: ``DEBUG``, ``INFO``, ``WARNING`` (default ``INFO``).
    """

    FAST_API_ROOT_PATH: str = Field(default="", description="FastAPI root path")
    ALLOWED_ROOT: str = Field(
        ..., description="Absolute base directory allowed for input paths (required)"
    )
    ENDPOINT: str = Field(
        default="",
        description=(
            "Unified attrsvc bind endpoint. Supports http://host:port, host:port, "
            "unix:///absolute/path.sock, or an absolute UDS path. Overrides HOST/PORT."
        ),
    )
    HOST: str = Field(default=DEFAULT_HOST)
    PORT: int = Field(default=DEFAULT_PORT)
    LOG_LEVEL: str = Field(
        default="INFO",
        description=(
            "Service log level: DEBUG, INFO, or WARNING. Drives logging.basicConfig "
            "and FastAPI debug when set to DEBUG."
        ),
    )
    COMPUTE_TIMEOUT: float | None = Field(
        default=None, description="Timeout for compute_fn in seconds (None = library default)"
    )

    # LLM overrides resolved by the direct Restart Agent backend.
    LLM_MODEL: str | None = Field(default=None, description="LLM model override")
    LLM_BASE_URL: str | None = Field(default=None, description="LLM base url override")
    LLM_TEMPERATURE: float | None = Field(
        default=None, description="LLM temperature (0.0 = deterministic)"
    )
    LLM_TOP_P: float | None = Field(default=None, description="LLM top-p for nucleus sampling")
    LLM_MAX_TOKENS: int | None = Field(default=None, description="Max tokens for LLM response")

    # Analysis product selector retained under the existing backend setting for the first cut.
    ANALYSIS_BACKEND: str = Field(
        default="lib",
        description=(
            "Analysis implementation. Only 'lib' is supported; it runs the Restart Agent "
            "directly in attrsvc."
        ),
    )
    RESTART_AGENT_CONFIG: str | None = Field(
        default=None,
        description=(
            "Optional restart_agent_config.v1 JSON file for the lib backend. When unset, "
            "attrsvc runs model-enriched analysis unless enrichment is explicitly disabled."
        ),
    )
    RESTART_AGENT_ENRICHMENT_ENABLED: bool = Field(
        default=True,
        description=(
            "Enable the model-enriched Restart Agent path when no explicit "
            "RESTART_AGENT_CONFIG file is supplied; set false for deterministic-only analysis."
        ),
    )
    RESTART_AGENT_LOG_QUIET_SECONDS: float = Field(
        default=5.0,
        description=("Required unchanged-log interval before live terminal source convergence."),
    )
    RESTART_AGENT_LOG_MAX_WAIT_SECONDS: float = Field(
        default=40.0,
        description="Maximum live terminal observation period before the source freezes.",
    )
    RESTART_AGENT_LOG_POLL_SECONDS: float = Field(
        default=0.25,
        description="Log size/mtime polling interval during the bounded terminal drain wait.",
    )
    CLUSTER_TIMEZONE: str = Field(
        default="UTC",
        description=(
            "The timezone the cluster's schedulers write unlabelled timestamps in. "
            "slurm's cancellation marker states a time but no offset, so reading it "
            "in the service's own zone shifts it by hours whenever the two differ - "
            "which drops the cancellation or files it against a neighbouring cycle. "
            "Stated here rather than guessed. An unknown name leaves such markers "
            "unplaced rather than placed wrongly."
        ),
    )
    SIBLING_EVIDENCE_ENABLED: bool = Field(
        default=True,
        description=(
            "Append evidence found beside the log - the scheduler's own output - to "
            "the source view, so L0-L4 read it along with the log. A probe that "
            "finds nothing costs one directory listing and leaves the analysis "
            "exactly as it was, so this is on by default. Turning it on makes the "
            "analysis read the log itself rather than reuse a precomputed L0A."
        ),
    )
    RESTART_AGENT_PROGRESSIVE_ENABLED: bool = Field(
        default=False,
        description=(
            "Enable opt-in Restart Agent L0A polling before terminal submission. "
            "Terminal-first analysis remains the default."
        ),
    )
    RESTART_AGENT_PRE_END_POLL_SECONDS: float = Field(
        default=180.0,
        description="Metadata polling interval for progressive L0A precomputation.",
    )
    RESTART_AGENT_ACTIVE_IDLE_SECONDS: float = Field(
        default=900.0,
        description="No-growth interval after which progressive state becomes idle.",
    )
    RESTART_AGENT_MAX_ACTIVE_STATES: int = Field(
        default=64,
        description="Maximum retained non-finalized progressive L0A states.",
    )
    RESTART_AGENT_MAX_COMPLETED_RESULTS: int = Field(
        default=3000,
        description="Maximum retained completed Restart Agent service results.",
    )
    PROGRESSIVE_ANALYSIS: str = Field(
        default="all_explicit",
        description=(
            "Progressive log-analysis policy: 'all_explicit' (default) honors explicit "
            "progressive POST /logs requests; 'off' disables progressive start."
        ),
    )

    CLUSTER_NAME: str = Field(default="", description="Cluster name for dataflow")

    LOG_FILE: str = Field(
        default="",
        description="Write service logs to this file in addition to stderr. Empty "
        "keeps stderr only. Lets a deployment read startup state without shell "
        "access to the host, when the path is on shared storage",
    )

    # Slack integration (optional; env vars have no NVRX_ATTRSVC_ prefix)
    SLACK_BOT_TOKEN: str = Field(
        default="",
        description="Slack bot token; if empty, AttributionController falls back to "
        "load_slack_bot_token() (SLACK_BOT_TOKEN_FILE, ~/.slack_bot_token, "
        "~/.slack_token, ~/.config/nvrx/slack_bot_token)",
        validation_alias="SLACK_BOT_TOKEN",
    )
    SLACK_CHANNEL: str = Field(
        default="",
        description="Slack channel for alerts",
        validation_alias="SLACK_CHANNEL",
    )
    SLACK_BOT_TOKEN_FILE: str = Field(
        default="",
        description="Path to a file holding the Slack bot token. Declared so it can "
        "be set in .env; load_slack_bot_token() otherwise reads only the process "
        "environment, leaving a token configured there silently unused",
        validation_alias="SLACK_BOT_TOKEN_FILE",
    )
    SLACK_NOTIFY_ACTIONS: str = Field(
        default="",
        description="Comma-separated recommendation actions that alert "
        "(e.g. 'STOP,RESTART'); empty uses the default set",
        validation_alias="NVRX_ATTRSVC_SLACK_NOTIFY_ACTIONS",
    )
    SLACK_EMAIL_DOMAIN: str = Field(
        default="",
        description="Email domain used to resolve a job owner to an @-mention; "
        "empty disables mentions",
        validation_alias="NVRX_ATTRSVC_SLACK_EMAIL_DOMAIN",
    )

    # Cache persistence (optional - empty = no persistence)
    CACHE_FILE: str = Field(
        default="",
        description="Path to cache file for persistence across restarts (empty = disabled)",
    )
    CACHE_GRACE_PERIOD_SECONDS: float = Field(
        default=600.0,
        description="Grace period before validating file mtime/size on cache hit (default 10 min)",
    )

    # Rate limiting (slowapi format: "N/period" e.g. "60/minute", "100/hour")
    RATE_LIMIT_SUBMIT: str = Field(
        default="1200/minute", description="Rate limit for POST /logs (submit endpoint)"
    )
    RATE_LIMIT_ANALYZE: str = Field(
        default="60/minute", description="Rate limit for GET /logs (analyze endpoint)"
    )
    RATE_LIMIT_PREVIEW: str = Field(
        default="120/minute", description="Rate limit for GET /print (file preview endpoint)"
    )

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
        env_prefix="NVRX_ATTRSVC_",
        populate_by_name=True,
    )

    @field_validator("ANALYSIS_BACKEND")
    @classmethod
    def validate_analysis_backend(cls, v: str) -> str:
        v_lower = v.strip().lower()
        if v_lower != "lib":
            raise ValueError(f"ANALYSIS_BACKEND only supports 'lib', got '{v}'")
        return v_lower

    @field_validator("RESTART_AGENT_CONFIG", mode="before")
    @classmethod
    def normalize_restart_agent_config(cls, v: object) -> object:
        return _normalize_optional_override(v)

    @field_validator("RESTART_AGENT_CONFIG")
    @classmethod
    def validate_restart_agent_config(cls, v: str | None) -> str | None:
        if v is None:
            return None
        path = os.path.abspath(os.path.expanduser(v))
        if not os.path.isfile(path):
            raise ValueError(f"RESTART_AGENT_CONFIG is not a file: {path}")
        if not os.access(path, os.R_OK):
            raise ValueError(f"RESTART_AGENT_CONFIG is not readable: {path}")
        return path

    @field_validator(
        "RESTART_AGENT_LOG_QUIET_SECONDS",
        "RESTART_AGENT_LOG_MAX_WAIT_SECONDS",
        "RESTART_AGENT_LOG_POLL_SECONDS",
    )
    @classmethod
    def validate_restart_agent_timing(cls, v: float) -> float:
        if v < 0:
            raise ValueError("Restart Agent log-drain timing values must not be negative")
        return v

    @field_validator(
        "RESTART_AGENT_PRE_END_POLL_SECONDS",
        "RESTART_AGENT_ACTIVE_IDLE_SECONDS",
    )
    @classmethod
    def validate_restart_agent_progressive_timing(cls, v: float) -> float:
        if v <= 0:
            raise ValueError("Restart Agent progressive timing values must be positive")
        return v

    @field_validator(
        "RESTART_AGENT_MAX_ACTIVE_STATES",
        "RESTART_AGENT_MAX_COMPLETED_RESULTS",
    )
    @classmethod
    def validate_restart_agent_bounds(cls, v: int) -> int:
        if v < 1:
            raise ValueError("Restart Agent state bounds must be greater than zero")
        return v

    @field_validator("PROGRESSIVE_ANALYSIS")
    @classmethod
    def validate_progressive_analysis(cls, v: str) -> str:
        allowed = ("off", "all_explicit")
        v_lower = v.strip().lower()
        if v_lower not in allowed:
            raise ValueError(f"PROGRESSIVE_ANALYSIS must be one of {allowed}, got '{v}'")
        return v_lower

    @property
    def DEBUG(self) -> bool:
        """True when ``LOG_LEVEL`` is DEBUG (FastAPI debug mode)."""
        return self.LOG_LEVEL == "DEBUG"

    @field_validator("PORT")
    @classmethod
    def validate_port(cls, v: int) -> int:
        if not 1 <= v <= 65535:
            raise ValueError(f"PORT must be between 1 and 65535, got {v}")
        return v

    @property
    def SERVICE_ENDPOINT(self) -> ServiceEndpoint:
        """Resolved service bind endpoint. ENDPOINT wins over HOST/PORT."""
        return parse_service_endpoint(
            self.ENDPOINT,
            host=self.HOST,
            port=self.PORT,
        )

    @field_validator("LOG_LEVEL")
    @classmethod
    def validate_log_level(cls, v: str) -> str:
        allowed = ("DEBUG", "INFO", "WARNING")
        v_upper = v.strip().upper()
        if v_upper not in allowed:
            raise ValueError(f"LOG_LEVEL must be one of {allowed}, got '{v}'")
        return v_upper

    @field_validator("COMPUTE_TIMEOUT")
    @classmethod
    def validate_compute_timeout(cls, v: float | None) -> float | None:
        if v is not None and v <= 0:
            raise ValueError(f"COMPUTE_TIMEOUT must be positive, got {v}")
        return v

    @field_validator(
        "LLM_MODEL",
        "LLM_BASE_URL",
        "LLM_TEMPERATURE",
        "LLM_TOP_P",
        "LLM_MAX_TOKENS",
        mode="before",
    )
    @classmethod
    def normalize_llm_override(cls, v: object) -> object:
        return _normalize_optional_override(v)

    @field_validator("LLM_TEMPERATURE")
    @classmethod
    def validate_llm_temperature(cls, v: float | None) -> float | None:
        if v is not None and not (0.0 <= v <= 2.0):
            raise ValueError(f"LLM_TEMPERATURE must be between 0.0 and 2.0, got {v}")
        return v

    @field_validator("LLM_TOP_P")
    @classmethod
    def validate_llm_top_p(cls, v: float | None) -> float | None:
        if v is not None and not (0.0 <= v <= 1.0):
            raise ValueError(f"LLM_TOP_P must be between 0.0 and 1.0, got {v}")
        return v

    @field_validator("LLM_MAX_TOKENS")
    @classmethod
    def validate_llm_max_tokens(cls, v: int | None) -> int | None:
        if v is not None and v <= 0:
            raise ValueError(f"LLM_MAX_TOKENS must be positive, got {v}")
        return v

    @field_validator("ALLOWED_ROOT")
    @classmethod
    def validate_allowed_root(cls, v: str) -> str:
        if not v:
            raise ValueError("ALLOWED_ROOT is required")
        real_path = os.path.realpath(v)
        if not os.path.isabs(real_path):
            raise ValueError(f"ALLOWED_ROOT must be an absolute path, got '{v}'")
        if not os.path.isdir(real_path):
            raise ValueError(f"ALLOWED_ROOT is not a directory: {real_path}")
        if not os.access(real_path, os.X_OK | os.R_OK):
            raise ValueError(f"ALLOWED_ROOT is not accessible: {real_path}")
        return v

    @field_validator("RATE_LIMIT_SUBMIT", "RATE_LIMIT_ANALYZE", "RATE_LIMIT_PREVIEW")
    @classmethod
    def validate_rate_limit(cls, v: str) -> str:
        # slowapi format: "N/period" e.g., "60/minute", "100/hour"
        pattern = r"^\d+/(second|minute|hour|day)$"
        if not re.match(pattern, v):
            raise ValueError(
                f"Rate limit must be in format 'N/period' (e.g., '60/minute'), got '{v}'"
            )
        return v

    @field_validator("CACHE_FILE")
    @classmethod
    def validate_cache_file(cls, v: str) -> str:
        """When set, require parent directory to exist and be writable (fail fast at startup)."""
        if not (v or "").strip():
            return ""
        path = os.path.abspath(os.path.expanduser(v.strip()))
        parent = os.path.dirname(path)
        if not parent:
            parent = os.getcwd()
        if not os.path.isdir(parent):
            raise ValueError(
                f"CACHE_FILE parent directory does not exist or is not a directory: {parent}"
            )
        if not os.access(parent, os.W_OK):
            raise ValueError(f"CACHE_FILE directory is not writable: {parent}")
        return path


def _has_file_handler(log_file: str) -> bool:
    """Is the root logger already writing to ``log_file``?

    ``configure_logging`` runs more than once -- once for the startup window and
    again once Settings is built -- and ``addHandler`` is not idempotent the way
    ``basicConfig`` is, so without this every record lands in the file twice.
    """
    target = os.path.abspath(log_file)
    return any(
        isinstance(h, logging.FileHandler) and os.path.abspath(h.baseFilename) == target
        for h in logging.getLogger().handlers
    )


def configure_logging(log_level: str = "INFO", log_file: str | None = None) -> None:
    """Configure attrsvc logging, including the pre-configuration startup window.

    ``log_file`` defaults to the environment because the first call runs before
    ``Settings`` exists. The second call passes the resolved setting, so a path
    named only in ``.env`` is honored rather than silently dropped - every other
    setting reads from there, and logging quietly not doing so is a trap.
    """

    root_level = getattr(logging, log_level, logging.INFO)
    logging.basicConfig(level=root_level, format=_LOG_FORMAT)
    if log_file is None:
        log_file = os.environ.get("NVRX_ATTRSVC_LOG_FILE") or ""
    log_file = log_file.strip()
    if log_file and not _has_file_handler(log_file):
        try:
            os.makedirs(os.path.dirname(log_file) or ".", exist_ok=True)
            # Rotating rather than plain: this file is long-lived and a
            # deployment typically points it at shared storage, where a service
            # that never stops writing eventually fills a mount other work
            # depends on. Container log limits do not cover a file like this.
            handler: logging.Handler = RotatingFileHandler(
                log_file,
                maxBytes=_LOG_FILE_MAX_BYTES,
                backupCount=_LOG_FILE_BACKUPS,
            )
            handler.setFormatter(logging.Formatter(_LOG_FORMAT))
            logging.getLogger().addHandler(handler)
        except OSError as exc:  # a bad path must not stop the service starting
            logging.getLogger(__name__).warning(
                "Could not open log file %s: %s; continuing on stderr only", log_file, exc
            )
    # ``basicConfig`` is a no-op when the embedding process already has a
    # handler. The explicit level assignment still honors attrsvc configuration.
    logging.getLogger().setLevel(root_level)
    logging.getLogger("httpcore").setLevel(logging.WARNING)
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("uvicorn.access").setLevel(logging.WARNING)


DEFAULT_ENV_FILE = "/var/lib/nvrx/attrsvc.env"
ENV_FILE_VAR = "NVRX_ATTRSVC_ENV_FILE"


def load_env_file(path: str | None = None) -> str | None:
    """Populate the environment from a deployment env file. Returns the path used.

    Deployments need somewhere to put configuration that the service finds on
    its own. ``--env-file`` cannot serve: it is a client-side flag, so an image
    cannot default it, and the systemd and SLURM paths do not use it at all.
    Settings' own ``env_file`` cannot serve either, because it populates the
    model and not the environment -- ``LLM_API_KEY_FILE`` is read straight from
    ``os.environ`` by the model client, so the credential would stay unset and
    the service would come up healthy and fail on its first analysis.

    Reading the file here, before Settings is built, gives every consumer the
    same values regardless of how the service was started.

    Variables already set win: anything in the environment came from whoever
    started the service, and must outrank a file the deployment left on disk.
    Values are used verbatim, matching ``docker --env-file``, which does no
    shell quoting -- write ``VALUE``, not ``"VALUE"``.
    """

    if path is None:
        path = os.environ.get(ENV_FILE_VAR, DEFAULT_ENV_FILE)
    path = (path or "").strip()
    if not path:
        return None
    try:
        with open(path, encoding="utf-8") as handle:
            lines = handle.readlines()
    except OSError:
        # A deployment that configures the service some other way is normal,
        # and an unreadable file must not stop it starting.
        return None

    for raw_line in lines:
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        key, separator, value = line.partition("=")
        key = key.strip()
        if not separator or not key.isidentifier():
            continue
        os.environ.setdefault(key, value.strip())
    return path


def setup() -> Settings:
    """
    Group environment configuration and logging setup for nvidia_resiliency_ext.services.attrsvc.
    Returns a configured Settings instance.
    Attribution-specific dependency wiring happens in AttributionController.

    Field validators handle validation of PORT, LOG_LEVEL, COMPUTE_TIMEOUT,
    ALLOWED_ROOT, CACHE_FILE (when set), and rate limits. See Settings class for details.

    A deployment env file is read first, so a service started with no explicit
    configuration still finds it. See ``load_env_file``.
    """
    env_file = load_env_file()
    cfg = Settings()  # type: ignore[call-arg]
    _ = cfg.SERVICE_ENDPOINT

    configure_logging(cfg.LOG_LEVEL, cfg.LOG_FILE)
    if env_file:
        logging.getLogger(__name__).info("Loaded deployment env file: %s", env_file)

    return cfg
