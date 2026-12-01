"""Validated configuration: defaults < user < repository < explicit file < CLI."""
from __future__ import annotations

import math
from contextvars import ContextVar
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any

import yaml

from .config import DATA_DIR
from .deployment import default_model_directory


@dataclass
class RepositoryConfig:
    source_roots: list[str] = field(default_factory=list)
    test_roots: list[str] = field(default_factory=list)
    test_command: str = "-m pytest"
    install_command: str = "-m pip install -e . pytest"
    test_patterns: list[str] = field(default_factory=lambda: ["test_*.py", "*_test.py"])
    exclude_patterns: list[str] = field(default_factory=list)

@dataclass
class BudgetConfig:
    default_budget_seconds: float = 120
    max_budget_seconds: float = 86400
    min_budget_seconds: float = 0.01
    process_overhead_seconds: float = 1.0

@dataclass
class ModelConfig:
    model_dir: str = field(default_factory=default_model_directory)
    calibration_method: str = "isotonic"
    fallback_policy: str = "dependency_only"
    uncertainty_threshold: float = 1.0

@dataclass
class CacheConfig:
    enabled: bool = True
    cache_dir: str = str(DATA_DIR / "cache")
    max_age_days: float = 30
    max_size_gb: float = 5.0

@dataclass
class TelemetryConfig:
    enabled: bool = False
    endpoint: str = ""
    anonymize: bool = True

@dataclass
class ChangeGuardConfig:
    repository: RepositoryConfig = field(default_factory=RepositoryConfig)
    budget: BudgetConfig = field(default_factory=BudgetConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    cache: CacheConfig = field(default_factory=CacheConfig)
    telemetry: TelemetryConfig = field(default_factory=TelemetryConfig)
    language: str = "python"
    framework: str = "pytest"

    @classmethod
    def load(cls, path: Path) -> ChangeGuardConfig:
        return _construct(_read(path)) if path.exists() else cls()

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(yaml.safe_dump(asdict(self), sort_keys=False), encoding="utf-8")

    def get_effective_config(self, repo_path: Path) -> ChangeGuardConfig:
        return _construct(_merge(asdict(self), _read(repo_path / ".changeguard.yml")))

    def validate(self) -> None:
        for key in ("source_roots", "test_roots", "test_patterns", "exclude_patterns"):
            value = getattr(self.repository, key)
            if not isinstance(value, list) or any(not isinstance(v, str) for v in value):
                raise ValueError(f"repository.{key} must be a list of strings")
            if key.endswith("roots") and any(Path(v).is_absolute() or ".." in Path(v).parts for v in value):
                raise ValueError(f"repository.{key} must contain relative paths within the repository")
        for key in ("test_command", "install_command"):
            if not isinstance(getattr(self.repository, key), str) or not getattr(self.repository, key).strip():
                raise ValueError(f"repository.{key} must be a nonempty string")
        for section, names in ((self.budget, ("default_budget_seconds", "min_budget_seconds", "max_budget_seconds", "process_overhead_seconds")),
                               (self.cache, ("max_age_days", "max_size_gb"))):
            for key in names:
                value = getattr(section, key)
                if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
                    raise ValueError(f"{key} must be a finite positive number")
        if not self.budget.min_budget_seconds <= self.budget.default_budget_seconds <= self.budget.max_budget_seconds:
            raise ValueError("Budget must satisfy minimum <= default <= maximum")
        if type(self.cache.enabled) is not bool or type(self.telemetry.enabled) is not bool:
            raise ValueError("enabled flags must be YAML booleans")
        if not isinstance(self.model.model_dir, str) or not isinstance(self.cache.cache_dir, str):
            raise ValueError("Model and cache directories must be strings")
        if self.model.calibration_method not in {"isotonic", "platt"}:
            raise ValueError("calibration_method must be isotonic or platt")
        if self.model.fallback_policy not in {"dependency_only", "coverage_only", "history_only", "random"}:
            raise ValueError("Unsupported fallback_policy")
        threshold = self.model.uncertainty_threshold
        if isinstance(threshold, bool) or not isinstance(threshold, (int, float)) or not 0 <= threshold <= 1:
            raise ValueError("uncertainty_threshold must be between 0 and 1")
        if (self.language, self.framework) != ("python", "pytest"):
            raise ValueError("Only Python/pytest is currently supported")
        if self.telemetry.enabled:
            raise ValueError("Telemetry is not implemented; keep telemetry.enabled false")

def _read(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ValueError(f"{path}: invalid YAML configuration") from exc
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ValueError(f"{path}: configuration must be a YAML mapping")
    unknown = set(data) - {f.name for f in fields(ChangeGuardConfig)}
    if unknown:
        raise ValueError(f"{path}: unknown key(s): {', '.join(sorted(unknown))}")
    return data

def _merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    result = dict(base)
    for key, value in override.items():
        result[key] = _merge(base[key], value) if isinstance(value, dict) and isinstance(base.get(key), dict) else value
    return result

def _section(cls: Any, data: dict[str, Any], key: str) -> Any:
    values = data.get(key, {})
    if not isinstance(values, dict):
        raise ValueError(f"'{key}' must be a mapping")
    unknown = set(values) - {f.name for f in fields(cls)}
    if unknown:
        raise ValueError(f"unknown key(s) in '{key}': {', '.join(sorted(unknown))}")
    return cls(**values)

def _construct(data: dict[str, Any]) -> ChangeGuardConfig:
    result = ChangeGuardConfig(
        repository=_section(RepositoryConfig, data, "repository"),
        budget=_section(BudgetConfig, data, "budget"),
        model=_section(ModelConfig, data, "model"),
        cache=_section(CacheConfig, data, "cache"),
        telemetry=_section(TelemetryConfig, data, "telemetry"),
        language=data.get("language", "python"), framework=data.get("framework", "pytest"))
    result.validate()
    return result

_active: ContextVar[ChangeGuardConfig | None] = ContextVar("changeguard_config", default=None)

def load_config(config_path: Path | None = None, repo_path: Path | None = None) -> ChangeGuardConfig:
    data: dict[str, Any] = {}
    paths = [Path.home() / ".changeguard.yml"]
    if repo_path is not None:
        paths.append(repo_path / ".changeguard.yml")
    if config_path is not None:
        if not config_path.is_file():
            raise ValueError(f"Explicit configuration does not exist: {config_path}")
        paths.append(config_path)
    for path in paths:
        data = _merge(data, _read(path))
    return _construct(data)

def current_config(repo_path: Path | None = None) -> ChangeGuardConfig:
    active = _active.get()
    return active if active is not None else load_config(repo_path=repo_path)

def set_active(config: ChangeGuardConfig) -> Any:
    return _active.set(config)

def reset_active(token: Any) -> None:
    _active.reset(token)
