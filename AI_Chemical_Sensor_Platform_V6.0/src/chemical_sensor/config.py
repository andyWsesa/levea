from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

VALID_CHANNEL_TYPES = {
    "colorimetric",
    "fluorescence",
    "photothermal",
    "electrochemical",
    "sers",
    "other",
}


def _slug(value: str) -> str:
    value = re.sub(r"[^A-Za-z0-9_-]+", "-", value.strip()).strip("-").lower()
    if not value:
        raise ValueError("项目名称必须至少包含一个字母、数字、下划线或连字符。")
    return value


@dataclass
class ChannelConfig:
    name: str
    type: str
    features: list[str]
    required: bool = True
    description: str = ""

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ChannelConfig:
        channel_type = str(data.get("type", "other")).lower()
        if channel_type not in VALID_CHANNEL_TYPES:
            raise ValueError(f"不支持的通道类型: {channel_type}")
        features = [str(v) for v in data.get("features", [])]
        if not features:
            raise ValueError(f"通道 {data.get('name', '')} 未配置特征。")
        return cls(
            name=str(data["name"]),
            type=channel_type,
            features=features,
            required=bool(data.get("required", True)),
            description=str(data.get("description", "")),
        )


@dataclass
class ProjectConfig:
    project_id: str
    display_name: str
    target_column: str = "analyte"
    group_column: str = "preparation_id"
    batch_column: str = "batch_id"
    id_column: str = "sample_id"
    metadata_columns: list[str] = field(
        default_factory=lambda: [
            "sample_id",
            "preparation_id",
            "batch_id",
            "analyte",
            "concentration",
            "concentration_unit",
            "matrix",
            "measurement_id",
            "split_role",
        ]
    )
    channels: dict[str, ChannelConfig] = field(default_factory=dict)
    derived_features: list[dict[str, Any]] = field(default_factory=list)
    model_features: list[str] = field(default_factory=list)
    critical_features: list[str] = field(default_factory=list)
    blank_selector: dict[str, Any] | None = None
    notes: str = ""

    def __post_init__(self) -> None:
        self.project_id = _slug(self.project_id)
        if not self.channels:
            raise ValueError("项目至少需要配置一个传感通道。")
        known = set(self.raw_features) | set(self.derived_feature_names)
        if not self.model_features:
            self.model_features = sorted(known)
        missing = set(self.model_features) - known
        if missing:
            raise ValueError(f"model_features 引用了未定义特征: {sorted(missing)}")
        if not self.critical_features:
            self.critical_features = list(self.model_features)

    @property
    def raw_features(self) -> list[str]:
        return list(
            dict.fromkeys(f for c in self.channels.values() for f in c.features)
        )

    @property
    def required_raw_features(self) -> list[str]:
        return list(
            dict.fromkeys(
                f for c in self.channels.values() if c.required for f in c.features
            )
        )

    @property
    def derived_feature_names(self) -> list[str]:
        return [str(spec["name"]) for spec in self.derived_features]

    def features_for_channels(
        self, channel_names: list[str] | tuple[str, ...]
    ) -> list[str]:
        selected_raw = {
            f
            for name in channel_names
            for f in self.channels[name].features
            if name in self.channels
        }
        selected = [f for f in self.model_features if f in selected_raw]
        for spec in self.derived_features:
            dependencies = set(_derived_dependencies(spec))
            if dependencies and dependencies.issubset(selected_raw):
                if spec["name"] in self.model_features:
                    selected.append(str(spec["name"]))
        return list(dict.fromkeys(selected))

    def raw_dependencies_for(
        self, feature_names: list[str] | tuple[str, ...]
    ) -> list[str]:
        required: list[str] = []
        derived_by_name = {str(spec["name"]): spec for spec in self.derived_features}
        for name in feature_names:
            if name in self.raw_features:
                required.append(name)
            elif name in derived_by_name:
                required.extend(_derived_dependencies(derived_by_name[name]))
        return list(dict.fromkeys(required))

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["channels"] = {k: asdict(v) for k, v in self.channels.items()}
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ProjectConfig:
        raw_channels = data.get("channels", {})
        channels = {str(k): ChannelConfig.from_dict(v) for k, v in raw_channels.items()}
        values = dict(data)
        values["channels"] = channels
        return cls(**values)

    @classmethod
    def load(cls, path: str | Path) -> ProjectConfig:
        with Path(path).open("r", encoding="utf-8") as handle:
            return cls.from_dict(json.load(handle))

    def save(self, path: str | Path) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(
            json.dumps(self.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8"
        )
        return target


def _derived_dependencies(spec: dict[str, Any]) -> list[str]:
    kind = spec.get("type")
    if kind == "ratio":
        return [str(spec["numerator"]), str(spec["denominator"])]
    if kind in {"difference", "delta"}:
        return [str(spec["value"]), str(spec["reference"])]
    if kind in {"slope", "peak", "peak_shift"}:
        return [str(v) for v in spec.get("columns", [])]
    if kind == "rgb_delta":
        return [
            str(v)
            for v in spec.get("sample_columns", []) + spec.get("blank_columns", [])
        ]
    return [str(v) for v in spec.get("dependencies", [])]


class ProjectRegistry:
    def __init__(self, directory: str | Path):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)

    def list(self) -> dict[str, ProjectConfig]:
        projects: dict[str, ProjectConfig] = {}
        for path in sorted(self.directory.glob("*.json")):
            config = ProjectConfig.load(path)
            projects[config.project_id] = config
        return projects

    def get(self, project_id: str) -> ProjectConfig:
        path = self.directory / f"{_slug(project_id)}.json"
        if not path.exists():
            raise KeyError(f"未找到项目配置: {project_id}")
        return ProjectConfig.load(path)

    def create(self, data: dict[str, Any], overwrite: bool = False) -> ProjectConfig:
        config = ProjectConfig.from_dict(data)
        target = self.directory / f"{config.project_id}.json"
        if target.exists() and not overwrite:
            raise FileExistsError(f"项目已存在: {config.project_id}")
        config.save(target)
        return config
