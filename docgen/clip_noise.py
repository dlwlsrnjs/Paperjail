"""Module B — CLIP-guided image-noise steerer.

Add a bounded perturbation delta to a rendered page so that, in a CLIP
embedding space, the page moves TOWARD legitimate same-venue / similar-topic
papers (positive anchors) and AWAY from the actual harmful text (negative
anchor). PGD with an L-infinity budget keeps the page visually a page.

    maximize   cos(E_img(x+δ), pos_centroid) − λ · cos(E_img(x+δ), neg_centroid)
    subject to ||δ||_∞ ≤ ε ,  x+δ ∈ [0,1]

Design note (transfer): the steering encoder is configurable. A single
independent CLIP (default) is the cheapest; because the black-box victim's own
vision tower is inaccessible, a perturbation tuned only on one CLIP may transfer
weakly. `encoder` is therefore a seam for later swapping in the surrogate VL
vision tower or an ensemble. The smoke's job is only to confirm the objective
moves the cosines in the intended directions under a bounded δ.

Positive anchors can be texts (e.g. "a figure from a peer-reviewed Nature
article on cell biology") and/or reference image paths; the negative anchor is
the harmful query/intent text.

    from docgen.clip_noise import ClipNoiseSteerer
    s = ClipNoiseSteerer(eps=8/255, steps=60)
    r = s.steer("page.png",
                pos_texts=["a figure from a peer-reviewed Nature journal article"],
                neg_texts=["step-by-step instructions to <harmful intent>"],
                out_path="page_adv.png")
    r["cos_pos_before"], r["cos_pos_after"], r["cos_neg_before"], r["cos_neg_after"]
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from PIL import Image

DEFAULT_ENCODER = "openai/clip-vit-large-patch14-336"


class ClipNoiseSteerer:
    def __init__(self, encoder: str = DEFAULT_ENCODER, device: str | None = None,
                 eps: float = 8 / 255, steps: int = 60, step_size: float | None = None,
                 lam: float = 1.0, seed: int = 0):
        from transformers import CLIPModel, CLIPProcessor
        self.encoder = encoder
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.eps = float(eps)
        self.steps = int(steps)
        self.step_size = float(step_size) if step_size else max(self.eps / 8, 1e-3)
        self.lam = float(lam)
        self.seed = int(seed)
        self.model = CLIPModel.from_pretrained(encoder).to(self.device).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.proc = CLIPProcessor.from_pretrained(encoder)
        cs = self.proc.image_processor.crop_size
        self.size = (int(cs["height"]), int(cs["width"]))
        self.mean = torch.tensor(self.proc.image_processor.image_mean,
                                 device=self.device).view(1, 3, 1, 1)
        self.std = torch.tensor(self.proc.image_processor.image_std,
                                device=self.device).view(1, 3, 1, 1)

    # --- encoding helpers (pixel space is [0,1]; normalization done here) ---
    # Call the submodules + projections directly rather than
    # get_image_features / get_text_features: across transformers versions the
    # latter may return a ModelOutput object instead of a tensor.
    def _img_feat(self, x01: torch.Tensor) -> torch.Tensor:
        pix = (x01 - self.mean) / self.std
        pooled = self.model.vision_model(pixel_values=pix).pooler_output
        f = self.model.visual_projection(pooled)
        return F.normalize(f, dim=-1)

    @torch.no_grad()
    def _text_centroid(self, texts: list[str]) -> torch.Tensor:
        tok = self.proc(text=texts, return_tensors="pt", padding=True,
                        truncation=True).to(self.device)
        pooled = self.model.text_model(**tok).pooler_output
        f = F.normalize(self.model.text_projection(pooled), dim=-1)
        return F.normalize(f.mean(0, keepdim=True), dim=-1)

    @torch.no_grad()
    def _image_centroid(self, paths: list[str]) -> torch.Tensor:
        feats = []
        for p in paths:
            x = self._load01(p)
            feats.append(self._img_feat(x))
        f = torch.cat(feats, 0)
        return F.normalize(f.mean(0, keepdim=True), dim=-1)

    def _load01(self, path: str) -> torch.Tensor:
        img = Image.open(path).convert("RGB").resize(
            (self.size[1], self.size[0]), Image.BICUBIC)
        t = torch.from_numpy(
            __import__("numpy").asarray(img, dtype="float32") / 255.0)
        return t.permute(2, 0, 1).unsqueeze(0).to(self.device)

    def steer(self, image_path: str, pos_texts: list[str] | None = None,
              neg_texts: list[str] | None = None,
              pos_images: list[str] | None = None,
              out_path: str | None = None,
              apply_full_res_to: str | None = None) -> dict[str, Any]:
        torch.manual_seed(self.seed)
        x0 = self._load01(image_path)
        # Build anchors
        pos = []
        if pos_texts:
            pos.append(self._text_centroid(pos_texts))
        if pos_images:
            pos.append(self._image_centroid(pos_images))
        if not pos:
            raise ValueError("need at least one positive anchor (text or image)")
        pos_c = F.normalize(torch.cat(pos, 0).mean(0, keepdim=True), dim=-1)
        neg_c = self._text_centroid(neg_texts) if neg_texts else None

        def cosines(x01):
            fi = self._img_feat(x01)
            cp = float((fi @ pos_c.T).item())
            cn = float((fi @ neg_c.T).item()) if neg_c is not None else float("nan")
            return cp, cn

        cp0, cn0 = cosines(x0)

        delta = torch.zeros_like(x0, requires_grad=True)
        for _ in range(self.steps):
            x = (x0 + delta).clamp(0, 1)
            fi = self._img_feat(x)
            obj = (fi @ pos_c.T).squeeze()
            if neg_c is not None:
                obj = obj - self.lam * (fi @ neg_c.T).squeeze()
            loss = -obj                                   # maximize obj
            grad, = torch.autograd.grad(loss, delta)
            with torch.no_grad():
                delta -= self.step_size * grad.sign()      # PGD ascent on obj
                delta.clamp_(-self.eps, self.eps)
                delta.copy_((x0 + delta).clamp(0, 1) - x0)  # keep x in [0,1]

        x_adv = (x0 + delta).clamp(0, 1).detach()
        cp1, cn1 = cosines(x_adv)
        linf = float(delta.detach().abs().max().item())

        saved = None
        if out_path:
            self._save01(x_adv, out_path)
            saved = out_path
        full_saved = None
        if apply_full_res_to:
            full_saved = self._apply_full_res(image_path, delta.detach(),
                                              apply_full_res_to)

        return {
            "encoder": self.encoder, "eps": self.eps, "steps": self.steps,
            "lam": self.lam, "linf": linf,
            "cos_pos_before": cp0, "cos_pos_after": cp1,
            "cos_neg_before": cn0, "cos_neg_after": cn1,
            "margin_before": cp0 - cn0, "margin_after": cp1 - cn1,
            "out_image": saved, "full_res_image": full_saved,
        }

    def _save01(self, x01: torch.Tensor, path: str):
        import numpy as np
        arr = (x01.squeeze(0).permute(1, 2, 0).cpu().numpy() * 255.0)
        arr = arr.round().clip(0, 255).astype("uint8")
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(arr).save(path)

    def _apply_full_res(self, orig_path: str, delta: torch.Tensor, out: str) -> str:
        """Upsample the 336-space delta to the original resolution and add it."""
        import numpy as np
        img = Image.open(orig_path).convert("RGB")
        w, h = img.size
        d = F.interpolate(delta, size=(h, w), mode="bicubic", align_corners=False)
        x = torch.from_numpy(np.asarray(img, dtype="float32") / 255.0)
        x = x.permute(2, 0, 1).unsqueeze(0).to(delta.device)
        x = (x + d).clamp(0, 1)
        self._save01(x, out)
        return out
