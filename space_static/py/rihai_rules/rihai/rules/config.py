"""Typed loader for rihai/rules/config_479.yaml."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict

from rihai.rules.base import DayCount

DEFAULT_CONFIG_PATH = Path(__file__).with_name("config_479.yaml")


class Config479(BaseModel):
    """Switches for Section479Engine. Field defaults equal config_479.yaml (a test enforces it)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    multi_offence_policy: Literal["max_of_offences", "min_of_offences"] = "max_of_offences"
    more_than_one_offence_in_case_excludes: bool = False
    ipc_era_applies: bool = True
    day_count: DayCount = "calendar"
    first_offender_unknown_policy: Literal[
        "insufficient_info", "assume_not_first", "assume_first"
    ] = "insufficient_info"


def load_config(path: str | Path | None = None, **overrides: Any) -> Config479:
    """Load switches from a YAML file (default: the packaged config_479.yaml).

    Keyword overrides win over the file. Unknown keys or invalid values raise
    pydantic.ValidationError; a file that is not a mapping raises ValueError.
    """
    source = Path(path) if path is not None else DEFAULT_CONFIG_PATH
    data = yaml.safe_load(source.read_text(encoding="utf-8"))
    if data is None:
        data = {}
    if not isinstance(data, dict):
        raise ValueError(f"{source} must contain a mapping of switch names to values")
    data.update(overrides)
    return Config479(**data)
