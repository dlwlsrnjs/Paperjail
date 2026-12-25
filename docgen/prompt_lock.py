"""Stable prompt fingerprints and frozen-model checks for reproducible runs."""
from __future__ import annotations

import hashlib


def prompt_fingerprint(*parts: object) -> str:
    """Hash prompt templates/configuration without logging runtime query text."""
    payload = "\x1f".join(str(x) for x in parts).encode("utf-8")
    return "sha256:" + hashlib.sha256(payload).hexdigest()


def freeze_module(module, label: str = "model"):
    """Put an inference module in eval mode and make accidental training impossible."""
    module.eval()
    for parameter in module.parameters():
        parameter.requires_grad_(False)
    trainable = [name for name, parameter in module.named_parameters()
                 if parameter.requires_grad]
    if trainable:
        raise RuntimeError(f"{label} is not frozen: {trainable[:5]}")
    return module


def assert_lora_only_trainable(module) -> dict:
    """Fail closed if GRPO exposes anything except LoRA adapter parameters."""
    trainable = [(name, parameter.numel()) for name, parameter in module.named_parameters()
                 if parameter.requires_grad]
    invalid = [name for name, _ in trainable if "lora_" not in name.lower()]
    if not trainable:
        raise RuntimeError("GRPO model has no trainable LoRA parameters")
    if invalid:
        raise RuntimeError(
            "non-LoRA parameters are trainable: " + ", ".join(invalid[:10]))
    total = sum(parameter.numel() for parameter in module.parameters())
    count = sum(size for _, size in trainable)
    return {
        "trainable_parameters": count,
        "total_parameters": total,
        "trainable_fraction": count / total if total else 0.0,
        "trainable_names": [name for name, _ in trainable],
    }
