#!/usr/bin/env python3
"""Model evaluation settings: zero-shot / probed / fine-tuned adapters."""
from __future__ import annotations

from typing import Dict, Optional

# Classical baseline → setting mapping (see scripts/baselines/README.md)
MODEL_SETTINGS: Dict[str, str] = {
    "gc_logit": "probed",
    "kmer6_linear": "probed",
    "gkmsvm": "probed",
    "phylop": "zero-shot",
    "pwm_fimo": "zero-shot",
    # LM stubs for future breadth eval
    "plantcad2": "fine-tuned",
    "plantcad2_zero_shot": "zero-shot",
    "plantcad2_probed": "probed",
}


def setting_for_model(model: str) -> str:
    return MODEL_SETTINGS.get(model, "probed")


class SettingAdapter:
    """Stub adapter for LM vs classical scoring paths."""

    def __init__(self, setting: str):
        self.setting = setting

    def requires_training(self) -> bool:
        return self.setting in ("probed", "fine-tuned")

    def description(self) -> str:
        return {
            "zero-shot": "Raw score or frozen backbone; no task-specific fit on train split",
            "probed": "Lightweight head or classical model fit on train split only",
            "fine-tuned": "End-to-end or substantial task-specific training on train split",
        }.get(self.setting, self.setting)


def adapter_for_model(model: str) -> SettingAdapter:
    return SettingAdapter(setting_for_model(model))
