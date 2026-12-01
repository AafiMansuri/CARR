"""Run configuration: one YAML file per experiment run (configs/*.yaml)."""

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict

from carr.schema import Condition


class RunConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str                                   # results go to results/<name>/
    condition: Condition
    model: str                                  # alias from carr.llm.models.REGISTRY
    split: Literal["smoke", "dev", "test"]
    max_issues: int = 8
    repeat: int = 0                             # -> run_id "r0"; T=0 so only r0 is used
    workers: int = 8
    agent_max_turns: int = 10                   # condition C only: agent LLM calls per PR

    @property
    def run_id(self) -> str:
        # Deliberately NOT the run name: renaming a run must not re-pay for identical calls.
        return f"r{self.repeat}"


def load_config(path: str | Path) -> RunConfig:
    return RunConfig(**yaml.safe_load(Path(path).read_text()))
