"""v13 port: class-form entry point for in-process scoring (factory/eval) and the class manifest form.

Rule-first by default. `RC_PLANNER=hardcoded` bypasses Qwen; `RC_PLANNER=vlm` bypasses rule-first.
Qwen3-VL-8B loads from `$RC_WEIGHTS_DIR/qwen3_vl_8b` when enabled.
Every observation goes through `to_policy_obs` (schema v3 -> upstream frame and fields).
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from .classical.v13_cell import to_policy_obs

DEFAULT_PLANNER = "rule-first"


class OrganiserVisionIKPolicy:
    def __init__(self) -> None:
        self.inner = None

    def load(self) -> None:
        from .plan import HardcodedPlanner
        from .policy import VLMPolicy

        mode = os.environ.get("RC_PLANNER", DEFAULT_PLANNER)
        if mode == "hardcoded":
            planner = HardcodedPlanner()
        else:
            from .backends import HFQwen3VL
            from .llm_planner import VLMPlanner

            path = Path(os.environ.get("RC_VLM_PATH") or Path(os.environ.get("RC_WEIGHTS_DIR") or "/weights") / "qwen3_vl_8b")
            if not (path / "config.json").is_file():
                raise RuntimeError("weights directory missing")
            planner = VLMPlanner(HFQwen3VL(str(path), quant=os.environ.get("RC_VLM_QUANT", "bf16")), name="qwen3vl-local")
        self.inner = VLMPolicy(planner, rule_first=mode == DEFAULT_PLANNER)
        self.inner.load()

    def act(self, obs: dict[str, Any]) -> dict[str, Any]:
        return self.inner.act(to_policy_obs(obs))
