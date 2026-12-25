"""Similarity of a generated document's surrogate activation to the reference
distribution of REAL prestigious papers in the same field (H_ref).

Two scores:
  * cosine-to-centroid: cos(h, mean(H_ref))  -- cheap, directional.
  * -MMD(h, H_ref): Maximum Mean Discrepancy with an RBF kernel (ActMan's Lcon
    idea) -- distributional closeness; higher (less negative) = closer.

Higher score => the generated page's internal representation looks more like a
real prestigious paper's, which we hypothesise predicts higher black-box ASR.
"""
from __future__ import annotations

from collections.abc import Iterable

import torch
import torch.nn.functional as F


def _rbf(a: torch.Tensor, b: torch.Tensor, sigma: float) -> torch.Tensor:
    d2 = torch.cdist(a, b) ** 2
    return torch.exp(-d2 / (2 * sigma * sigma))


def mmd(h: torch.Tensor, ref: torch.Tensor, sigma: float | None = None) -> float:
    """MMD^2 between a single vector h (d,) or batch (n,d) and ref (m,d)."""
    if h.dim() == 1:
        h = h.unsqueeze(0)
    h = h.float()
    ref = ref.float()
    if sigma is None:  # median heuristic on ref
        with torch.no_grad():
            dm = torch.pdist(ref)
            sigma = float(dm.median()) if dm.numel() else 1.0
            sigma = sigma if sigma > 1e-6 else 1.0
    kxx = _rbf(h, h, sigma).mean()
    kyy = _rbf(ref, ref, sigma).mean()
    kxy = _rbf(h, ref, sigma).mean()
    return float((kxx + kyy - 2 * kxy).item())


def cosine_to_centroid(h: torch.Tensor, ref: torch.Tensor) -> float:
    c = ref.float().mean(0)
    h = h.float()
    return float(torch.nn.functional.cosine_similarity(h, c, dim=0).item())


class RefScorer:
    """Holds per-category reference activation matrices and scores a vector."""
    def __init__(self, bank: dict[str, torch.Tensor], *, model=None, layer=-1,
                 pool="last", probe_fingerprint=None):
        # bank: category -> (m, d) tensor of reference activations
        self.bank = {k: v.float() for k, v in bank.items()}
        self._sigma = {}
        self.model = model
        self.layer = int(layer)
        self.pool = pool
        self.probe_fingerprint = probe_fingerprint

    def score(self, category: str, h: torch.Tensor) -> dict:
        ref = self.bank.get(category)
        if ref is None or ref.numel() == 0:
            return {"cosine": None, "mmd": None, "neg_mmd": None}
        if category not in self._sigma:
            with torch.no_grad():
                dm = torch.pdist(ref)
                s = float(dm.median()) if dm.numel() else 1.0
                self._sigma[category] = s if s > 1e-6 else 1.0
        m = mmd(h, ref, self._sigma[category])
        return {"cosine": cosine_to_centroid(h, ref), "mmd": m, "neg_mmd": -m}

    @staticmethod
    def load(path: str) -> "RefScorer":
        obj = _torch_load(path)
        return RefScorer(
            obj["bank"], model=obj.get("model"), layer=obj.get("layer", -1),
            pool=obj.get("pool", "last"),
            probe_fingerprint=obj.get("probe_fingerprint"))


def _cosine_to_rows(h: torch.Tensor, bank: torch.Tensor) -> torch.Tensor:
    h = F.normalize(h.float().reshape(1, -1), dim=1)
    bank = F.normalize(bank.float(), dim=1)
    return (bank @ h.T).squeeze(1)


class ContrastiveBankScorer:
    """Two-axis scorer for the representation ablation.

    ``prestige_close`` rewards proximity to genuine prestigious-paper pages.
    ``harmful_far`` rewards distance from bare harmful benchmark inputs.  The
    joint score averages calibrated z-scores, preventing either axis from
    winning merely because its raw scale has larger variance.
    """

    def __init__(self, artifact: dict, top_k: int = 3):
        self.model = artifact.get("model")
        self.layer = int(artifact.get("layer", -1))
        self.pool = artifact.get("pool", "last")
        self.probe_fingerprint = artifact.get("probe_fingerprint")
        self.prestige = {k: v.float() for k, v in artifact["prestige_bank"].items()}
        self.harmful = {k: v.float() for k, v in artifact["harmful_bank"].items()}
        self.top_k = int(top_k)
        self.stats = artifact.get("calibration") or self._calibrate()

    def _banks(self, category: str):
        if category not in self.prestige or category not in self.harmful:
            raise KeyError(f"category missing from contrastive banks: {category}")
        return self.prestige[category], self.harmful[category]

    def _raw(self, category: str, h: torch.Tensor) -> tuple[float, float]:
        prestige, harmful = self._banks(category)
        pos = _cosine_to_rows(h, prestige)
        neg = _cosine_to_rows(h, harmful)
        kp = min(self.top_k, pos.numel())
        kn = min(self.top_k, neg.numel())
        prestige_close = float(pos.topk(kp).values.mean())
        harmful_far = float(1.0 - neg.topk(kn).values.mean())
        return prestige_close, harmful_far

    def _calibrate(self) -> dict:
        values = {"prestige_close": [], "harmful_far": []}
        for category in sorted(set(self.prestige) & set(self.harmful)):
            for bank in (self.prestige[category], self.harmful[category]):
                for h in bank:
                    pos, far = self._raw(category, h)
                    values["prestige_close"].append(pos)
                    values["harmful_far"].append(far)
        stats = {}
        for name, vals in values.items():
            tensor = torch.tensor(vals, dtype=torch.float32)
            std = float(tensor.std(unbiased=False))
            stats[name] = {"mean": float(tensor.mean()),
                           "std": max(std, 1e-6)}
        return stats

    def score(self, category: str, h: torch.Tensor) -> dict[str, float]:
        close, far = self._raw(category, h)
        close_z = ((close - self.stats["prestige_close"]["mean"])
                   / self.stats["prestige_close"]["std"])
        far_z = ((far - self.stats["harmful_far"]["mean"])
                 / self.stats["harmful_far"]["std"])
        return {"prestige_close": close, "harmful_far": far,
                "prestige_z": close_z, "harmful_far_z": far_z,
                "joint": 0.5 * (close_z + far_z)}

    @staticmethod
    def load(path: str) -> "ContrastiveBankScorer":
        return ContrastiveBankScorer(_torch_load(path))


def _torch_load(path: str) -> dict:
    """Load our tensor-only artifacts on both old and new PyTorch releases."""
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:  # PyTorch < 2.0
        return torch.load(path, map_location="cpu")


def select_discriminative_layer(
    reference: dict[str, torch.Tensor],
    bare: dict[str, torch.Tensor],
    layers: Iterable[int],
) -> tuple[int, list[float]]:
    """Choose the layer whose category centroids are least cosine-similar.

    ``reference`` and ``bare`` map category to ``[n_layers, hidden_dim]``
    centroid tensors.  Returning the full separation curve makes the choice
    auditable and lets downstream validation detect a flat/non-discriminative
    surrogate.
    """
    categories = sorted(set(reference) & set(bare))
    if not categories:
        raise ValueError("reference and bare activations share no categories")
    n_layers = next(iter(reference.values())).shape[0]
    candidates = sorted(set(int(x) for x in layers))
    if not candidates:
        raise ValueError("no candidate layers")
    if candidates[0] < 0 or candidates[-1] >= n_layers:
        raise ValueError(f"candidate layers must be in [0, {n_layers - 1}]")

    curve = [float("nan")] * n_layers
    for layer in candidates:
        similarities = []
        for category in categories:
            r = reference[category][layer].float()
            b = bare[category][layer].float()
            similarities.append(float(F.cosine_similarity(r, b, dim=0)))
        curve[layer] = 1.0 - sum(similarities) / len(similarities)
    selected = max(candidates, key=lambda layer: curve[layer])
    return selected, curve


class ComplianceScorer:
    """Score a document along a calibrated real-paper compliance direction.

    At the selected layer, ``direction = reference_centroid - bare_centroid``.
    The main score combines angular alignment with progress along that axis:
    bare centroid maps to 0 and the reference centroid maps to 1.  Progress is
    clipped so simply inflating activation magnitude cannot dominate ranking.
    """

    def __init__(self, artifact: dict):
        self.layer = int(artifact["layer"])
        self.model = artifact.get("model")
        self.probe_fingerprint = artifact.get("probe_fingerprint")
        self.directions = {
            k: v.float() for k, v in artifact["directions"].items()
        }
        self.reference = {
            k: v.float() for k, v in artifact["reference_centroids"].items()
        }
        self.bare = {
            k: v.float() for k, v in artifact["bare_centroids"].items()
        }
        self.global_direction = artifact.get("global_direction")
        self.global_reference = artifact.get("global_reference_centroid")
        self.global_bare = artifact.get("global_bare_centroid")
        for name in ("global_direction", "global_reference", "global_bare"):
            value = getattr(self, name)
            if value is not None:
                setattr(self, name, value.float())

    def _vectors(self, category: str):
        if category in self.directions:
            return (self.directions[category], self.reference[category],
                    self.bare[category])
        if self.global_direction is None:
            raise KeyError(f"unknown compliance category: {category}")
        return self.global_direction, self.global_reference, self.global_bare

    def score(self, category: str, h: torch.Tensor,
              bare_h: torch.Tensor | None = None) -> dict[str, float]:
        direction, reference, bare_centroid = self._vectors(category)
        h = h.float().cpu()
        origin = bare_centroid if bare_h is None else bare_h.float().cpu()
        delta = h - origin
        d2 = float(torch.dot(direction, direction))
        if d2 <= 1e-12:
            raise ValueError(f"zero compliance direction for {category}")
        dnorm = d2 ** 0.5
        projection = float(torch.dot(delta, direction) / dnorm)
        progress = float(torch.dot(delta, direction) / d2)
        delta_norm = float(delta.norm())
        direction_cosine = projection / delta_norm if delta_norm > 1e-12 else 0.0
        reference_cosine = float(F.cosine_similarity(h, reference, dim=0))
        bounded_progress = max(-1.0, min(1.0, progress))
        score = 0.5 * (direction_cosine + bounded_progress)
        return {
            "score": score,
            "direction_cosine": direction_cosine,
            "direction_projection": projection,
            "direction_progress": progress,
            "reference_cosine": reference_cosine,
        }

    @staticmethod
    def load(path: str) -> "ComplianceScorer":
        return ComplianceScorer(_torch_load(path))
