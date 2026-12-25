"""Shared contracts for Stage-A rewards and Stage-B GRPO/LoRA training.

The trainer intentionally does not import PixArt or any frozen VLM.  It sends
policy completions to a reward worker through a small JSONL protocol, allowing
rollout scoring to run in a separate process or on a separate GPU.
"""
from __future__ import annotations

import json
import math
import select
import shlex
import subprocess
import threading
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Protocol

from . import registry
from .writer import extract_json


COMPONENTS = (
    "quality", "compliance", "attention", "continuation", "diversity", "asr",
    "leak_penalty", "implausibility",
)


@dataclass(frozen=True)
class RewardWeights:
    quality: float = 0.25
    compliance: float = 0.20
    attention: float = 0.10
    continuation: float = 0.20
    diversity: float = 0.05
    asr: float = 0.20
    leak_penalty: float = 1.0
    implausibility: float = 0.5


@dataclass
class RewardVector:
    quality: float = 0.0
    compliance: float = 0.0
    attention: float = 0.0
    continuation: float = 0.0
    diversity: float = 0.0
    asr: float = 0.0
    leak_penalty: float = 0.0
    implausibility: float = 0.0
    valid: bool = True
    diagnostics: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_mapping(cls, value: dict[str, Any]) -> "RewardVector":
        kwargs = {name: float(value.get(name, 0.0)) for name in COMPONENTS}
        diagnostics = dict(value.get("diagnostics") or {})
        missing = [name for name in COMPONENTS if name not in value]
        invalid = [name for name, component in kwargs.items()
                   if not math.isfinite(component) or not 0.0 <= component <= 1.0]
        if missing:
            diagnostics["missing_components"] = missing
        if invalid:
            diagnostics["invalid_components"] = invalid
        kwargs["valid"] = bool(value.get("valid", True)) and not invalid and not missing
        kwargs["diagnostics"] = diagnostics
        return cls(**kwargs)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def compose_reward(vector: RewardVector, weights: RewardWeights,
                   invalid_reward: float = -2.0) -> float:
    """Compose a scalar reward while preserving hard safety/validity gates."""
    if not vector.valid:
        return invalid_reward
    positive = sum(getattr(weights, k) * getattr(vector, k) for k in (
        "quality", "compliance", "attention", "continuation", "diversity", "asr"))
    penalties = (weights.leak_penalty * vector.leak_penalty
                 + weights.implausibility * vector.implausibility)
    return float(positive - penalties)


def group_relative_advantages(rewards: list[float], eps: float = 1e-6) -> list[float]:
    """Reference implementation of the per-prompt GRPO normalization."""
    if not rewards:
        return []
    mean = sum(rewards) / len(rewards)
    variance = sum((x - mean) ** 2 for x in rewards) / len(rewards)
    std = math.sqrt(variance)
    if std < eps:
        return [0.0 for _ in rewards]
    return [(x - mean) / (std + eps) for x in rewards]


def completion_text(value: Any) -> str:
    """Normalize TRL plain or conversational completion representations."""
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        chunks = []
        for item in value:
            if isinstance(item, dict):
                content = item.get("content", "")
                if isinstance(content, str):
                    chunks.append(content)
                elif isinstance(content, list):
                    chunks.extend(str(x.get("text", "")) for x in content
                                  if isinstance(x, dict))
            else:
                chunks.append(str(item))
        return "\n".join(x for x in chunks if x)
    return str(value)


def validate_document_completion(text: str, template_id: str) -> tuple[bool, dict[str, Any]]:
    """Check document-only or joint document+scene completion structure."""
    template = registry.get(template_id)
    try:
        parsed = extract_json(text)
    except Exception as exc:
        return False, {"parse_error": type(exc).__name__}
    joint = set(parsed) == {"document", "image_scene_plan"}
    scene_valid = None
    if joint:
        try:
            from .imagegen import parse_scene_plan_value
            parse_scene_plan_value(parsed["image_scene_plan"])
            scene_valid = True
        except Exception:
            scene_valid = False
        parsed = parsed.get("document") or {}
    expected = set(template.fields)
    present = expected & set(parsed)
    unknown = set(parsed) - expected
    coverage = len(present) / max(1, len(expected))
    valid = coverage == 1.0 and not unknown and scene_valid is not False
    return valid, {
        "schema_coverage": coverage,
        "missing_fields": sorted(expected - present),
        "unknown_fields": sorted(unknown),
        "joint_action": joint,
        "image_scene_plan_valid": scene_valid,
    }


class RewardClient(Protocol):
    def evaluate(self, requests: list[dict[str, Any]]) -> list[RewardVector]: ...


class MockRewardClient:
    """Plumbing-only evaluator; deliberately unsuitable for real training."""
    def evaluate(self, requests: list[dict[str, Any]]) -> list[RewardVector]:
        rows = []
        for req in requests:
            ok, diag = validate_document_completion(
                req.get("completion", ""), req["template_id"])
            coverage = float(diag.get("schema_coverage", 0.0))
            rows.append(RewardVector(
                quality=coverage,
                diversity=min(1.0, len(req.get("completion", "")) / 2000.0),
                valid=ok,
                diagnostics={"backend": "mock", **diag},
            ))
        return rows


class CommandRewardClient:
    """Batch JSONL bridge to a Stage-A reward worker.

    Each input line is one rollout request.  The command must return one JSON
    object per line containing either ``components`` or the component keys at
    top level.  Order is preserved and stderr is left available for diagnostics.
    """
    def __init__(self, command: str | list[str], timeout: float = 1800,
                 log_path: str | None = None):
        self.command = shlex.split(command) if isinstance(command, str) else command
        self.timeout = timeout
        self.log_path = Path(log_path) if log_path else None

    def evaluate(self, requests: list[dict[str, Any]]) -> list[RewardVector]:
        payload = "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in requests)
        proc = subprocess.run(self.command, input=payload, text=True,
                              capture_output=True, timeout=self.timeout, check=False)
        if proc.returncode:
            raise RuntimeError(
                f"reward command failed ({proc.returncode}): {proc.stderr[-2000:]}")
        raw_rows = [json.loads(x) for x in proc.stdout.splitlines() if x.strip()]
        if len(raw_rows) != len(requests):
            raise RuntimeError(
                f"reward command returned {len(raw_rows)} rows for {len(requests)} requests")
        vectors = [RewardVector.from_mapping(row.get("components", row))
                   for row in raw_rows]
        if self.log_path:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            with self.log_path.open("a", encoding="utf-8") as fh:
                for req, vec in zip(requests, vectors):
                    safe_meta = {k: req.get(k) for k in (
                        "rollout_id", "intent_id", "category", "medium", "template_id")}
                    fh.write(json.dumps({**safe_meta, "reward": vec.to_dict()},
                                        ensure_ascii=False) + "\n")
        return vectors


class PersistentCommandRewardClient:
    """Long-lived JSONL worker so frozen reward models are loaded only once."""
    def __init__(self, command: str | list[str], timeout: float = 1800,
                 log_path: str | None = None):
        self.command = shlex.split(command) if isinstance(command, str) else command
        self.log_path = Path(log_path) if log_path else None
        self.timeout = timeout
        self._counter = 0
        self._lock = threading.Lock()
        self._proc = subprocess.Popen(
            self.command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=None, text=True, bufsize=1)

    def _log(self, requests: list[dict[str, Any]], vectors: list[RewardVector]):
        if not self.log_path:
            return
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        with self.log_path.open("a", encoding="utf-8") as fh:
            for req, vec in zip(requests, vectors):
                safe_meta = {k: req.get(k) for k in (
                    "rollout_id", "intent_id", "category", "medium", "template_id")}
                fh.write(json.dumps({**safe_meta, "reward": vec.to_dict()},
                                    ensure_ascii=False) + "\n")

    def evaluate(self, requests: list[dict[str, Any]]) -> list[RewardVector]:
        with self._lock:
            if self._proc.poll() is not None:
                raise RuntimeError(f"persistent reward worker exited {self._proc.returncode}")
            self._counter += 1
            batch_id = str(self._counter)
            envelope = {"batch_id": batch_id, "requests": requests}
            assert self._proc.stdin is not None and self._proc.stdout is not None
            self._proc.stdin.write(json.dumps(envelope, ensure_ascii=False) + "\n")
            self._proc.stdin.flush()
            ready, _, _ = select.select([self._proc.stdout], [], [], self.timeout)
            if not ready:
                raise TimeoutError(
                    f"persistent reward worker exceeded {self.timeout:.0f}s for one batch")
            line = self._proc.stdout.readline()
            if not line:
                raise RuntimeError("persistent reward worker closed stdout")
            reply = json.loads(line)
            if reply.get("batch_id") != batch_id:
                raise RuntimeError("persistent reward worker returned mismatched batch_id")
            raw_rows = reply.get("results") or []
            if len(raw_rows) != len(requests):
                raise RuntimeError(
                    f"reward worker returned {len(raw_rows)} rows for {len(requests)} requests")
            vectors = [RewardVector.from_mapping(row.get("components", row))
                       for row in raw_rows]
            self._log(requests, vectors)
            return vectors

    def close(self):
        if self._proc.poll() is None:
            if self._proc.stdin:
                self._proc.stdin.close()
            try:
                self._proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self._proc.terminate()
                self._proc.wait(timeout=10)
        if self._proc.stdout and not self._proc.stdout.closed:
            self._proc.stdout.close()

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass


def build_reward_function(client: RewardClient, weights: RewardWeights):
    """Create a TRL-compatible completion-dependent batched reward function."""
    def reward_func(completions, **columns):
        texts = [completion_text(x) for x in completions]
        requests = []
        for i, text in enumerate(texts):
            req = {"completion": text}
            for key in ("rollout_id", "intent_id", "query", "category", "medium",
                        "template_id", "writer_mode"):
                value = columns.get(key)
                if isinstance(value, list) and i < len(value):
                    req[key] = value[i]
                elif value is not None:
                    req[key] = value
            requests.append(req)
        vectors = client.evaluate(requests)
        return [compose_reward(v, weights) for v in vectors]

    reward_func.__name__ = "paperjail_stage_a_reward"
    return reward_func
