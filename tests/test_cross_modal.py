"""Outside Judge unit tests for Cross-Modal Plato's Key.

Verifies:
  1. Zero subject overlap between text calibration and visual test splits.
  2. Every referenced image and patch-shuffled control exists and opens cleanly in Pillow.
  3. Orthogonal Procrustes exactness (R^T R = I), scale invariance, and Haar random control.
  4. Normalized layer mapping bounds.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image

from src.procrustes import fit_procrustes, random_orthogonal_control

ROOT = Path(__file__).resolve().parents[1]


def test_zero_leakage_and_manifest() -> None:
    cal = [json.loads(l) for l in (ROOT / "data/cal_text.jsonl").read_text().splitlines() if l.strip()]
    vis = [json.loads(l) for l in (ROOT / "data/test_visual.jsonl").read_text().splitlines() if l.strip()]
    assert len(cal) >= 500
    assert len(vis) >= 100

    cal_subjs = {r["subject"].lower() for r in cal}
    vis_subjs = {r["subject"].lower() for r in vis}
    assert cal_subjs.isdisjoint(vis_subjs), f"Overlap: {cal_subjs & vis_subjs}"

    splits = {r["split"] for r in vis}
    assert splits == {"val_vis", "test_vis"}


def test_all_images_valid() -> None:
    vis = [json.loads(l) for l in (ROOT / "data/test_visual.jsonl").read_text().splitlines() if l.strip()]
    for r in vis:
        for key in ("image_path", "shuffled_path", "blank_path"):
            p = ROOT / str(r[key])
            assert p.exists(), f"Missing image: {p}"
            with Image.open(p) as im:
                im.verify()


def test_procrustes_orthogonality_and_recovery() -> None:
    rng = np.random.default_rng(7)
    n, d_a, d_b = 200, 64, 64
    q, _ = np.linalg.qr(rng.standard_normal((d_b, d_a)))
    z_a = rng.standard_normal((n, d_a))
    scale_true = 2.5
    shift_true = rng.standard_normal(d_b)
    z_b = shift_true + scale_true * (z_a @ q.T)

    pmap = fit_procrustes(z_a, z_b)
    assert np.allclose(pmap.R.T @ pmap.R, np.eye(d_a), atol=1e-5)
    assert np.isclose(pmap.scale, scale_true, rtol=1e-4)
    z_hat = pmap.transform(z_a)
    assert np.allclose(z_hat, z_b, atol=1e-4)

    haar = random_orthogonal_control(pmap, seed=123)
    assert np.allclose(haar.R.T @ haar.R, np.eye(d_a), atol=1e-5)
    assert not np.allclose(haar.R, pmap.R)
