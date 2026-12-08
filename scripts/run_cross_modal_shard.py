#!/usr/bin/env python3
"""Cloud Run sharded runner for Cross-Modal Plato's Key (Blind-LLM Sight).

Two phases:
  --phase extract_donors   (2 tasks: 0=gemma3_4b, 1=qwen25_vl_7b)
  --phase eval_recipients  (3 tasks: 0=llama31_8b, 1=qwen25_7b, 2=gemma2_9b)

Reads CLOUD_RUN_TASK_INDEX (default 0) and syncs artifacts with GCS.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.extract_vlm import (
    evaluate_vlm_recognition,
    extract_text_states,
    extract_visual_states,
    get_language_layers,
    load_vlm,
    normalized_layers,
)
from src.intervene_llm import (
    evaluate_swaps,
    extract_recipient_text_states,
    load_recipient_llm,
)
from src.procrustes import (
    fit_procrustes,
    principal_angles,
    random_orthogonal_control,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("cross_modal_runner")

DONORS = [
    ("gemma4_e4b", "google/gemma-4-E4B-it"),
    ("qwen35_9b", "Qwen/Qwen3.5-9B"),
]

RECIPIENTS = [
    ("llama31_8b", "NousResearch/Meta-Llama-3.1-8B-Instruct"),
    ("qwen3_8b", "Qwen/Qwen3-8B"),
    ("gemma2_9b", "unsloth/gemma-2-9b-it"),
]

DONOR_LAYER_FRACS = [0.10, 0.20, 0.25, 0.30, 0.40, 0.55]
RECIPIENT_LAYER_FRACS = [0.20, 0.25, 0.30, 0.35, 0.40]


def load_jsonl(path: Path) -> List[Dict[str, object]]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def gcs_upload(local_path: Path, bucket_name: str, blob_path: str) -> None:
    if not bucket_name:
        return
    from google.cloud import storage

    client = storage.Client()
    bucket = client.bucket(bucket_name)
    blob = bucket.blob(blob_path)
    blob.upload_from_filename(str(local_path))
    logger.info("Uploaded %s -> gs://%s/%s", local_path.name, bucket_name, blob_path)


def gcs_download(bucket_name: str, blob_path: str, local_path: Path) -> None:
    if local_path.exists() and local_path.stat().st_size > 0:
        return
    from google.cloud import storage

    local_path.parent.mkdir(parents=True, exist_ok=True)
    client = storage.Client()
    bucket = client.bucket(bucket_name)
    blob = bucket.blob(blob_path)
    blob.download_to_filename(str(local_path))
    logger.info("Downloaded gs://%s/%s -> %s", bucket_name, blob_path, local_path)


def run_extract_donor(task_idx: int, bucket: str, prefix: str, out_dir: Path) -> None:
    if task_idx >= len(DONORS):
        logger.info("Task index %d >= %d donors; exiting cleanly.", task_idx, len(DONORS))
        return

    tag, model_id = DONORS[task_idx]
    t0 = time.time()
    cal_items = load_jsonl(ROOT / "data" / "cal_text.jsonl")
    vis_items = load_jsonl(ROOT / "data" / "test_visual.jsonl")

    model, processor = load_vlm(model_id)
    n_layers = len(get_language_layers(model))
    layer_idxs = normalized_layers(n_layers, DONOR_LAYER_FRACS)
    logger.info("Donor %s (%s): %d layers, extracting %s", tag, model_id, n_layers, layer_idxs)

    # 1. Text-only calibration states
    z_cal = extract_text_states(model, processor, cal_items, layer_idxs, prompt_key="prompt")
    # 2. Text-only counterparts of visual test items
    z_vis_text = extract_text_states(
        model, processor, vis_items, layer_idxs, prompt_key="text_prompt_donor"
    )
    # 3. Real visual states (3 positions: visual_mean, visual_last, prompt_last)
    z_vis_real = extract_visual_states(
        model, processor, vis_items, layer_idxs, ROOT, image_key="image_path"
    )
    # 4. Patch-shuffled negative control visual states
    z_vis_shuf = extract_visual_states(
        model, processor, vis_items, layer_idxs, ROOT, image_key="shuffled_path"
    )
    # 5. Blank image control (only need 1 forward pass, broadcast across items)
    z_vis_blank_one = extract_visual_states(
        model, processor, [vis_items[0]], layer_idxs, ROOT, image_key="blank_path"
    )

    # 6. Native VLM recognition check
    recog = evaluate_vlm_recognition(model, processor, vis_items, ROOT)
    recog_rate = sum(int(r["recognized"]) for r in recog) / max(1, len(recog))
    logger.info("Donor %s native visual recognition: %.1f%%", tag, 100.0 * recog_rate)

    # Pack into compressed npz
    arrays: Dict[str, np.ndarray] = {
        "layer_idxs": np.array(layer_idxs, dtype=np.int32),
        "n_layers": np.array([n_layers], dtype=np.int32),
    }
    for li in layer_idxs:
        arrays[f"cal_text_L{li}"] = z_cal[li]
        arrays[f"vis_text_L{li}"] = z_vis_text[li]
        for pos in ("visual_mean", "visual_last", "prompt_last"):
            arrays[f"vis_real_{pos}_L{li}"] = z_vis_real[pos][li]
            arrays[f"vis_shuf_{pos}_L{li}"] = z_vis_shuf[pos][li]
            arrays[f"vis_blank_{pos}_L{li}"] = z_vis_blank_one[pos][li]

    out_dir.mkdir(parents=True, exist_ok=True)
    npz_path = out_dir / f"donor_{tag}.npz"
    np.savez_compressed(npz_path, **arrays)

    recog_path = out_dir / f"donor_{tag}_recog.json"
    recog_path.write_text(
        json.dumps(
            {
                "donor_tag": tag,
                "model_id": model_id,
                "n_layers": n_layers,
                "layer_idxs": layer_idxs,
                "recognition_rate": recog_rate,
                "elapsed_sec": round(time.time() - t0, 1),
                "items": recog,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    gcs_upload(npz_path, bucket, f"{prefix}/donors/donor_{tag}.npz")
    gcs_upload(recog_path, bucket, f"{prefix}/donors/donor_{tag}_recog.json")
    logger.info("Donor %s finished in %.1f s", tag, time.time() - t0)


def _select_best_layers_on_text(
    z_a_cal: Dict[int, np.ndarray],
    z_b_cal: Dict[int, np.ndarray],
    z_a_val_text: Dict[int, np.ndarray],
    z_b_val_text: Dict[int, np.ndarray],
) -> Tuple[int, int, float]:
    """Select (l_A*, l_B*) purely by text-to-text cosine similarity on val_vis (zero image peeking)."""
    best_pair = (next(iter(z_a_cal)), next(iter(z_b_cal)))
    best_cos = -1.0
    for la, za_c in z_a_cal.items():
        for lb, zb_c in z_b_cal.items():
            pmap = fit_procrustes(za_c, zb_c)
            z_hat = pmap.transform(z_a_val_text[la])
            zb_true = z_b_val_text[lb]
            num = np.sum(z_hat * zb_true, axis=-1)
            den = (np.linalg.norm(z_hat, axis=-1) * np.linalg.norm(zb_true, axis=-1)) + 1e-8
            cos = float(np.mean(num / den))
            if cos > best_cos:
                best_cos = cos
                best_pair = (la, lb)
    return best_pair[0], best_pair[1], best_cos


def run_eval_recipient(task_idx: int, bucket: str, prefix: str, out_dir: Path) -> None:
    if task_idx >= len(RECIPIENTS):
        logger.info("Task index %d >= %d recipients; exiting cleanly.", task_idx, len(RECIPIENTS))
        return

    task_recipients = [RECIPIENTS[0], RECIPIENTS[2], RECIPIENTS[1]]  # 0=llama31_8b, 1=gemma2_9b, 2=qwen3_8b
    rec_tag, rec_model_id = task_recipients[task_idx]
    t0 = time.time()
    cal_items = load_jsonl(ROOT / "data" / "cal_text.jsonl")
    vis_items = load_jsonl(ROOT / "data" / "test_visual.jsonl")

    val_idx = [i for i, r in enumerate(vis_items) if r["split"] == "val_vis"]
    test_idx = [i for i, r in enumerate(vis_items) if r["split"] == "test_vis"]
    test_items = [vis_items[i] for i in test_idx]

    # Build relation-matched candidate pools (up to K=50 per relation)
    cand_pool: Dict[str, List[str]] = {}
    for r in vis_items:
        rel = str(r["relation"])
        obj = str(r["object"])
        cand_pool.setdefault(rel, [])
        if obj not in cand_pool[rel] and len(cand_pool[rel]) < 50:
            cand_pool[rel].append(obj)

    # Download donor caches from GCS
    donor_dir = out_dir / "donors"
    donor_dir.mkdir(parents=True, exist_ok=True)
    for d_tag, _ in DONORS:
        gcs_download(bucket, f"{prefix}/donors/donor_{d_tag}.npz", donor_dir / f"donor_{d_tag}.npz")

    model, tokenizer = load_recipient_llm(rec_model_id)
    n_layers_b = len(get_language_layers(model))
    layers_b = normalized_layers(n_layers_b, RECIPIENT_LAYER_FRACS)
    logger.info("Recipient %s (%s): %d layers, extracting %s", rec_tag, rec_model_id, n_layers_b, layers_b)

    z_b_cal = extract_recipient_text_states(model, tokenizer, cal_items, layers_b, prompt_key="prompt")
    z_b_vis_text = extract_recipient_text_states(
        model, tokenizer, vis_items, layers_b, prompt_key="text_prompt_donor"
    )

    # Native text-only recall ceiling of recipient B on test_vis
    z_b_self_test = {lb: z_b_vis_text[lb][test_idx] for lb in layers_b}

    summary: Dict[str, object] = {
        "recipient_tag": rec_tag,
        "recipient_model_id": rec_model_id,
        "n_layers_b": n_layers_b,
        "layers_b": layers_b,
        "n_test_vis": len(test_items),
        "donors": {},
    }

    for d_tag, d_model_id in DONORS:
        data = np.load(donor_dir / f"donor_{d_tag}.npz")
        layers_a = [int(x) for x in data["layer_idxs"].tolist()]

        z_a_cal = {la: data[f"cal_text_L{la}"] for la in layers_a}
        z_a_val_text = {la: data[f"vis_text_L{la}"][val_idx] for la in layers_a}
        z_b_val_text = {lb: z_b_vis_text[lb][val_idx] for lb in layers_b}

        # Exp 0: Choose (l_A*, l_B*) purely on text
        la_star, lb_star, val_text_cos = _select_best_layers_on_text(
            z_a_cal, z_b_cal, z_a_val_text, z_b_val_text
        )
        logger.info("[%s -> %s] Best text layers: L_A=%d, L_B=%d (cos=%.3f)", d_tag, rec_tag, la_star, lb_star, val_text_cos)

        r_text = fit_procrustes(z_a_cal[la_star], z_b_cal[lb_star])
        r_haar = random_orthogonal_control(r_text, seed=20261201)

        # Self-swap ceiling on B
        res_self = evaluate_swaps(model, tokenizer, test_items, z_b_self_test[lb_star], lb_star, cand_pool)
        # Text-to-text transfer ceiling (A text -> R_text -> B)
        z_hat_text = r_text.transform(data[f"vis_text_L{la_star}"][test_idx])
        res_text2text = evaluate_swaps(model, tokenizer, test_items, z_hat_text, lb_star, cand_pool)

        # Exp 1: Zero-Shot Blind-LLM Sight across 3 positions + negative controls
        exp1: Dict[str, object] = {}
        for pos in ("visual_mean", "visual_last", "prompt_last"):
            z_img_test = data[f"vis_real_{pos}_L{la_star}"][test_idx]
            z_shuf_test = data[f"vis_shuf_{pos}_L{la_star}"][test_idx]
            z_blank_one = data[f"vis_blank_{pos}_L{la_star}"]
            z_blank_test = np.repeat(z_blank_one, len(test_idx), axis=0)

            exp1[f"real_{pos}"] = evaluate_swaps(
                model, tokenizer, test_items, r_text.transform(z_img_test), lb_star, cand_pool
            )
            exp1[f"shuf_{pos}"] = evaluate_swaps(
                model, tokenizer, test_items, r_text.transform(z_shuf_test), lb_star, cand_pool
            )
            exp1[f"blank_{pos}"] = evaluate_swaps(
                model, tokenizer, test_items, r_text.transform(z_blank_test), lb_star, cand_pool
            )
            exp1[f"haar_{pos}"] = evaluate_swaps(
                model, tokenizer, test_items, r_haar.transform(z_img_test), lb_star, cand_pool
            )

        # Exp 2: Modality Gap Decomposition (Centroid Shift vs. Direct Image Procrustes)
        exp2: Dict[str, object] = {}
        for pos in ("visual_mean", "prompt_last"):
            z_img_val = data[f"vis_real_{pos}_L{la_star}"][val_idx]
            z_img_test = data[f"vis_real_{pos}_L{la_star}"][test_idx]
            z_txt_val = data[f"vis_text_L{la_star}"][val_idx]

            delta_mu = np.mean(z_img_val, axis=0) - np.mean(z_txt_val, axis=0)
            z_hat_centered = r_text.transform(z_img_test - delta_mu)
            res_centered = evaluate_swaps(model, tokenizer, test_items, z_hat_centered, lb_star, cand_pool)

            r_img2text = fit_procrustes(z_img_val, z_b_val_text[lb_star])
            res_img2text = evaluate_swaps(
                model, tokenizer, test_items, r_img2text.transform(z_img_test), lb_star, cand_pool
            )

            # Principal angles between visual & text subspaces inside donor A (top-32)
            k_ang = min(32, len(val_idx) - 1)
            pa = principal_angles(z_img_val, z_txt_val, top_k=k_ang, center=True)
            exp2[pos] = {
                "r_text_plus_delta_mu": res_centered,
                "r_img2text": res_img2text,
                "delta_mu_l2_norm": float(np.linalg.norm(delta_mu)),
                "mean_principal_angle_deg": float(pa["mean_angle_deg"]),
                "min_principal_angle_deg": float(np.min(pa["angles_deg"])),
                "mean_subspace_cos": float(pa["mean_cos"]),
                "grassmann_distance": float(pa["grassmann_distance"]),
            }

        # Exp 3: Layer depth sweep on donor A + Rank-k SVD ablation
        exp3_layers: Dict[str, object] = {}
        for la in layers_a:
            r_la = fit_procrustes(z_a_cal[la], z_b_cal[lb_star])
            for pos in ("visual_mean", "prompt_last"):
                z_img_t = data[f"vis_real_{pos}_L{la}"][test_idx]
                r_eval = evaluate_swaps(model, tokenizer, test_items, r_la.transform(z_img_t), lb_star, cand_pool)
                exp3_layers[f"L{la}_{pos}"] = {
                    "em1": r_eval["em1"],
                    "top1": r_eval["top1"],
                    "mean_delta_logp": r_eval["mean_delta_logp"],
                }

        exp3_ranks: Dict[str, object] = {}
        best_pos = (
            "prompt_last"
            if exp1["real_prompt_last"]["top1"] >= exp1["real_visual_mean"]["top1"]
            else "visual_mean"
        )
        z_img_best = data[f"vis_real_{best_pos}_L{la_star}"][test_idx]
        for k in (32, 64, 128, 256):
            r_k = fit_procrustes(z_a_cal[la_star], z_b_cal[lb_star], rank_k=k)
            r_eval = evaluate_swaps(model, tokenizer, test_items, r_k.transform(z_img_best), lb_star, cand_pool)
            exp3_ranks[f"rank_{k}"] = {
                "em1": r_eval["em1"],
                "top1": r_eval["top1"],
                "mean_delta_logp": r_eval["mean_delta_logp"],
            }

        summary["donors"][d_tag] = {
            "donor_model_id": d_model_id,
            "best_layer_a": la_star,
            "best_layer_b": lb_star,
            "val_text_cosine": round(val_text_cos, 4),
            "exp0_self_swap": {k: v for k, v in res_self.items() if k != "per_item"},
            "exp0_text2text": {k: v for k, v in res_text2text.items() if k != "per_item"},
            "exp1_zero_shot_sight": exp1,
            "exp2_modality_gap": exp2,
            "exp3_layer_sweep": exp3_layers,
            "exp3_rank_ablation": {"position": best_pos, "ranks": exp3_ranks},
        }

    summary["elapsed_sec"] = round(time.time() - t0, 1)
    out_dir.mkdir(parents=True, exist_ok=True)
    res_path = out_dir / f"results_{rec_tag}.json"
    res_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    gcs_upload(res_path, bucket, f"{prefix}/results/results_{rec_tag}.json")
    logger.info("Recipient %s finished in %.1f s", rec_tag, time.time() - t0)


def run_reinforce(task_idx: int, bucket: str, prefix: str, out_dir: Path) -> None:
    """Short reinforcement run (2x L4):
    Task 0: Llama-3.1-8B early-layer deep dive (L4/L8 for Gemma 4, L3/L6/L8 for Qwen 3.5)
            with matched controls + R_text+delta_mu + R_img2text + per-item McNemar logs.
    Task 1: Gemma-2-9B-it full evaluation (fixed gesvd SVD) + early-layer deep dive.
    """
    if task_idx == 1:
        # First run the standard full eval for gemma2_9b (recipient index 2)
        run_eval_recipient(2, bucket, prefix, out_dir)
        rec_tag, rec_model_id = RECIPIENTS[2]
    elif task_idx == 0:
        rec_tag, rec_model_id = RECIPIENTS[0]
    else:
        logger.info("Task index %d >= 2 reinforce tasks; exiting.", task_idx)
        return

    t0 = time.time()
    cal_items = load_jsonl(ROOT / "data" / "cal_text.jsonl")
    vis_items = load_jsonl(ROOT / "data" / "test_visual.jsonl")
    val_idx = [i for i, r in enumerate(vis_items) if r["split"] == "val_vis"]
    test_idx = [i for i, r in enumerate(vis_items) if r["split"] == "test_vis"]
    test_items = [vis_items[i] for i in test_idx]

    cand_pool: Dict[str, List[str]] = {}
    for r in vis_items:
        rel = str(r["relation"])
        obj = str(r["object"])
        cand_pool.setdefault(rel, [])
        if obj not in cand_pool[rel] and len(cand_pool[rel]) < 50:
            cand_pool[rel].append(obj)

    donor_dir = out_dir / "donors"
    donor_dir.mkdir(parents=True, exist_ok=True)
    for d_tag, _ in DONORS:
        gcs_download(bucket, f"{prefix}/donors/donor_{d_tag}.npz", donor_dir / f"donor_{d_tag}.npz")

    model, tokenizer = load_recipient_llm(rec_model_id)
    n_layers_b = len(get_language_layers(model))
    layers_b = normalized_layers(n_layers_b, RECIPIENT_LAYER_FRACS)
    z_b_cal = extract_recipient_text_states(model, tokenizer, cal_items, layers_b, prompt_key="prompt")
    z_b_vis_text = extract_recipient_text_states(
        model, tokenizer, vis_items, layers_b, prompt_key="text_prompt_donor"
    )

    early_layers_by_donor = {
        "gemma4_e4b": [4, 8, 10],
        "qwen35_9b": [3, 6, 8],
    }

    report: Dict[str, object] = {
        "recipient_tag": rec_tag,
        "recipient_model_id": rec_model_id,
        "n_test_vis": len(test_items),
        "donors": {},
    }

    for d_tag, d_model_id in DONORS:
        data = np.load(donor_dir / f"donor_{d_tag}.npz")
        layers_a = [int(x) for x in data["layer_idxs"].tolist()]
        z_a_cal = {la: data[f"cal_text_L{la}"] for la in layers_a}
        z_a_val_text = {la: data[f"vis_text_L{la}"][val_idx] for la in layers_a}
        z_b_val_text = {lb: z_b_vis_text[lb][val_idx] for lb in layers_b}

        _, lb_star, _ = _select_best_layers_on_text(z_a_cal, z_b_cal, z_a_val_text, z_b_val_text)
        early_results: Dict[str, object] = {}

        for la in early_layers_by_donor[d_tag]:
            if la not in layers_a:
                continue
            r_text = fit_procrustes(z_a_cal[la], z_b_cal[lb_star])
            r_haar = random_orthogonal_control(r_text, seed=20261202 + la)

            z_img_val = data[f"vis_real_visual_mean_L{la}"][val_idx]
            z_img_test = data[f"vis_real_visual_mean_L{la}"][test_idx]
            z_shuf_test = data[f"vis_shuf_visual_mean_L{la}"][test_idx]
            z_blank_test = np.repeat(data[f"vis_blank_visual_mean_L{la}"], len(test_idx), axis=0)
            z_txt_val = data[f"vis_text_L{la}"][val_idx]
            z_txt_test = data[f"vis_text_L{la}"][test_idx]

            delta_mu = np.mean(z_img_val, axis=0) - np.mean(z_txt_val, axis=0)
            r_img2text = fit_procrustes(z_img_val, z_b_val_text[lb_star])

            early_results[f"L{la}"] = {
                "layer_a": la,
                "layer_b": lb_star,
                "text2text": evaluate_swaps(model, tokenizer, test_items, r_text.transform(z_txt_test), lb_star, cand_pool),
                "real_visual_mean": evaluate_swaps(model, tokenizer, test_items, r_text.transform(z_img_test), lb_star, cand_pool),
                "real_visual_mean_plus_delta_mu": evaluate_swaps(model, tokenizer, test_items, r_text.transform(z_img_test - delta_mu), lb_star, cand_pool),
                "real_visual_mean_img2text": evaluate_swaps(model, tokenizer, test_items, r_img2text.transform(z_img_test), lb_star, cand_pool),
                "shuf_visual_mean": evaluate_swaps(model, tokenizer, test_items, r_text.transform(z_shuf_test), lb_star, cand_pool),
                "blank_visual_mean": evaluate_swaps(model, tokenizer, test_items, r_text.transform(z_blank_test), lb_star, cand_pool),
                "haar_visual_mean": evaluate_swaps(model, tokenizer, test_items, r_haar.transform(z_img_test), lb_star, cand_pool),
            }

        report["donors"][d_tag] = {
            "donor_model_id": d_model_id,
            "best_layer_b": lb_star,
            "early_layers": early_results,
        }

    report["elapsed_sec"] = round(time.time() - t0, 1)
    out_dir.mkdir(parents=True, exist_ok=True)
    res_path = out_dir / f"reinforce_{rec_tag}.json"
    res_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    gcs_upload(res_path, bucket, f"{prefix}/results/reinforce_{rec_tag}.json")
    logger.info("Reinforce %s finished in %.1f s", rec_tag, time.time() - t0)


def run_select_val_layer(task_idx: int, bucket: str, prefix: str, out_dir: Path) -> None:
    """Confirmatory donor-layer selection strictly on val_vis (59 validation images).

    Task 0: llama31_8b (L_B*=13)
    Task 1: gemma2_9b  (L_B*=15)
    """
    rec_map = {0: (RECIPIENTS[0], 13), 1: (RECIPIENTS[2], 15)}
    if task_idx not in rec_map:
        logger.info("Task index %d >= 2 val_select tasks; exiting.", task_idx)
        return

    (rec_tag, rec_model_id), lb_star = rec_map[task_idx]
    t0 = time.time()
    cal_items = load_jsonl(ROOT / "data" / "cal_text.jsonl")
    vis_items = load_jsonl(ROOT / "data" / "test_visual.jsonl")
    val_idx = [i for i, r in enumerate(vis_items) if r["split"] == "val_vis"]
    test_idx = [i for i, r in enumerate(vis_items) if r["split"] == "test_vis"]
    val_items = [vis_items[i] for i in val_idx]
    test_items = [vis_items[i] for i in test_idx]

    cand_pool: Dict[str, List[str]] = {}
    for r in vis_items:
        rel = str(r["relation"])
        obj = str(r["object"])
        cand_pool.setdefault(rel, [])
        if obj not in cand_pool[rel] and len(cand_pool[rel]) < 50:
            cand_pool[rel].append(obj)

    donor_dir = out_dir / "donors"
    donor_dir.mkdir(parents=True, exist_ok=True)
    for d_tag, _ in DONORS:
        gcs_download(bucket, f"{prefix}/donors/donor_{d_tag}.npz", donor_dir / f"donor_{d_tag}.npz")

    model, tokenizer = load_recipient_llm(rec_model_id)
    z_b_cal = extract_recipient_text_states(model, tokenizer, cal_items, [lb_star], prompt_key="prompt")[lb_star]

    report: Dict[str, object] = {
        "recipient_tag": rec_tag,
        "recipient_model_id": rec_model_id,
        "layer_b": lb_star,
        "n_val_vis": len(val_items),
        "n_test_vis": len(test_items),
        "donors": {},
    }

    for d_tag, d_model_id in DONORS:
        data = np.load(donor_dir / f"donor_{d_tag}.npz")
        layers_a = [int(x) for x in data["layer_idxs"].tolist()]

        val_sweep: Dict[str, object] = {}
        best_la = layers_a[0]
        best_key = (-1.0, -1e9)

        for la in layers_a:
            r_text = fit_procrustes(data[f"cal_text_L{la}"], z_b_cal)
            z_img_val = data[f"vis_real_visual_mean_L{la}"][val_idx]
            ev_val = evaluate_swaps(model, tokenizer, val_items, r_text.transform(z_img_val), lb_star, cand_pool)
            val_sweep[f"L{la}"] = {
                "top1": ev_val["top1"],
                "top1_hits": ev_val["top1_hits"],
                "em1": ev_val["em1"],
                "mean_delta_logp": ev_val["mean_delta_logp"],
            }
            key = (float(ev_val["top1"]), float(ev_val["mean_delta_logp"]))
            if key > best_key:
                best_key = key
                best_la = la

        logger.info("[%s -> %s] val_vis selected donor layer: L%d (Top1=%.1f%%)", d_tag, rec_tag, best_la, 100 * best_key[0])

        # Confirmatory evaluation on held-out test_vis at best_la
        r_text = fit_procrustes(data[f"cal_text_L{best_la}"], z_b_cal)
        r_haar = random_orthogonal_control(r_text, seed=20261204 + best_la)
        z_img_val = data[f"vis_real_visual_mean_L{best_la}"][val_idx]
        z_txt_val = data[f"vis_text_L{best_la}"][val_idx]
        delta_mu = np.mean(z_img_val, axis=0) - np.mean(z_txt_val, axis=0)

        z_img_test = data[f"vis_real_visual_mean_L{best_la}"][test_idx]
        z_shuf_test = data[f"vis_shuf_visual_mean_L{best_la}"][test_idx]
        z_blank_test = np.repeat(data[f"vis_blank_visual_mean_L{best_la}"], len(test_idx), axis=0)

        report["donors"][d_tag] = {
            "donor_model_id": d_model_id,
            "val_selected_layer_a": best_la,
            "val_sweep": val_sweep,
            "confirmatory_test": {
                "zero_shot_r": evaluate_swaps(model, tokenizer, test_items, r_text.transform(z_img_test), lb_star, cand_pool),
                "r_plus_shift": evaluate_swaps(model, tokenizer, test_items, r_text.transform(z_img_test - delta_mu), lb_star, cand_pool),
                "shuf_16x16": evaluate_swaps(model, tokenizer, test_items, r_text.transform(z_shuf_test), lb_star, cand_pool),
                "blank": evaluate_swaps(model, tokenizer, test_items, r_text.transform(z_blank_test), lb_star, cand_pool),
                "haar": evaluate_swaps(model, tokenizer, test_items, r_haar.transform(z_img_test), lb_star, cand_pool),
            },
        }

    report["elapsed_sec"] = round(time.time() - t0, 1)
    out_dir.mkdir(parents=True, exist_ok=True)
    res_path = out_dir / f"val_select_{rec_tag}.json"
    res_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    gcs_upload(res_path, bucket, f"{prefix}/results/val_select_{rec_tag}.json")
    logger.info("val_select %s finished in %.1f s", rec_tag, time.time() - t0)


def _fit_ridge_map(z_a: np.ndarray, z_b: np.ndarray, alpha: float = 10.0):
    """Closed-form non-orthogonal Ridge regression z_hat_B = mu_B + (z_A - mu_A) @ W."""
    mu_a = z_a.mean(axis=0, dtype=np.float64)
    mu_b = z_b.mean(axis=0, dtype=np.float64)
    a_c = (z_a - mu_a).astype(np.float64)
    b_c = (z_b - mu_b).astype(np.float64)
    # Dual form (N x N) when N < d_A for speed and numerical stability
    n = a_c.shape[0]
    gram = a_c @ a_c.T + alpha * np.eye(n, dtype=np.float64)
    dual_w = np.linalg.solve(gram, b_c)
    w = a_c.T @ dual_w  # (d_A, d_B)
    return mu_a, mu_b, w


def _apply_ridge(z_a: np.ndarray, mu_a: np.ndarray, mu_b: np.ndarray, w: np.ndarray) -> np.ndarray:
    return (mu_b + (z_a.astype(np.float64) - mu_a) @ w).astype(np.float32)


def _zero_top_k(mat: np.ndarray, idx: np.ndarray) -> np.ndarray:
    out = mat.copy()
    out[:, idx] = 0.0
    return out


def run_combined_v2(task_idx: int, bucket: str, prefix: str, out_dir: Path) -> None:
    """Combined 3x L4 run (europe-west4):
      Task 0 (llama31_8b, L_B=13): val_vis layer selection + Ridge ceiling + Gemma-4 outlier silencing
      Task 1 (gemma2_9b,  L_B=15): val_vis layer selection + Ridge ceiling + Gemma-4 outlier silencing
      Task 2 (qwen3_8b,   L_B=14/11): outlier silencing (k=5,10,20 + random-10) on Qwen3.5 & Gemma-4
    """
    if task_idx not in (0, 1, 2):
        logger.info("Task index %d >= 3 combined_v2 tasks; exiting.", task_idx)
        return

    task_recipients = [RECIPIENTS[0], RECIPIENTS[2], RECIPIENTS[1]]  # 0=llama31_8b, 1=gemma2_9b, 2=qwen3_8b
    rec_tag, rec_model_id = task_recipients[task_idx]
    t0 = time.time()
    cal_items = load_jsonl(ROOT / "data" / "cal_text.jsonl")
    vis_items = load_jsonl(ROOT / "data" / "test_visual.jsonl")
    val_idx = [i for i, r in enumerate(vis_items) if r["split"] == "val_vis"]
    test_idx = [i for i, r in enumerate(vis_items) if r["split"] == "test_vis"]
    val_items = [vis_items[i] for i in val_idx]
    test_items = [vis_items[i] for i in test_idx]

    cand_pool: Dict[str, List[str]] = {}
    for r in vis_items:
        rel = str(r["relation"])
        obj = str(r["object"])
        cand_pool.setdefault(rel, [])
        if obj not in cand_pool[rel] and len(cand_pool[rel]) < 50:
            cand_pool[rel].append(obj)

    donor_dir = out_dir / "donors"
    donor_dir.mkdir(parents=True, exist_ok=True)
    for d_tag, _ in DONORS:
        gcs_download(bucket, f"{prefix}/donors/donor_{d_tag}.npz", donor_dir / f"donor_{d_tag}.npz")

    model, tokenizer = load_recipient_llm(rec_model_id)
    lb_by_task = {0: [13], 1: [15], 2: [11, 14]}
    req_layers_b = lb_by_task[task_idx]
    z_b_cal_map = extract_recipient_text_states(model, tokenizer, cal_items, req_layers_b, prompt_key="prompt")
    z_b_vis_map = extract_recipient_text_states(model, tokenizer, vis_items, req_layers_b, prompt_key="text_prompt_donor")

    report: Dict[str, object] = {
        "recipient_tag": rec_tag,
        "recipient_model_id": rec_model_id,
        "layers_b": req_layers_b,
        "n_val_vis": len(val_items),
        "n_test_vis": len(test_items),
        "outlier_stats_recipient": {},
        "donors": {},
    }
    for lb in req_layers_b:
        max_abs_b = np.max(np.abs(z_b_cal_map[lb]), axis=0)
        top10_b = np.sort(max_abs_b)[::-1][:10].tolist()
        report["outlier_stats_recipient"][f"L{lb}"] = {
            "top10_max_abs": [round(float(x), 3) for x in top10_b],
            "median_max_abs": round(float(np.median(max_abs_b)), 3),
        }

    rng = np.random.default_rng(20261204)

    for d_tag, d_model_id in DONORS:
        data = np.load(donor_dir / f"donor_{d_tag}.npz")
        layers_a = [int(x) for x in data["layer_idxs"].tolist()]
        lb = req_layers_b[0] if task_idx in (0, 1) else (11 if d_tag == "gemma4_e4b" else 14)
        z_b_cal = z_b_cal_map[lb]
        z_b_val_text = z_b_vis_map[lb][val_idx]

        donor_out: Dict[str, object] = {"donor_model_id": d_model_id, "layer_b": lb}

        # Part A (Llama 3.1 & Gemma 2): Confirmatory val_vis donor-layer selection + Ridge ceiling
        if task_idx in (0, 1):
            val_sweep: Dict[str, object] = {}
            best_la = layers_a[0]
            best_key = (-1.0, -1e9)
            for la in layers_a:
                r_text = fit_procrustes(data[f"cal_text_L{la}"], z_b_cal)
                z_img_val = data[f"vis_real_visual_mean_L{la}"][val_idx]
                ev_val = evaluate_swaps(model, tokenizer, val_items, r_text.transform(z_img_val), lb, cand_pool)
                val_sweep[f"L{la}"] = {
                    "top1": ev_val["top1"],
                    "top1_hits": ev_val["top1_hits"],
                    "em1": ev_val["em1"],
                    "mean_delta_logp": ev_val["mean_delta_logp"],
                }
                key = (float(ev_val["top1"]), float(ev_val["mean_delta_logp"]))
                if key > best_key:
                    best_key = key
                    best_la = la

            logger.info("[%s -> %s] val_vis selected L%d (Top1=%.1f%%)", d_tag, rec_tag, best_la, 100 * best_key[0])
            r_text = fit_procrustes(data[f"cal_text_L{best_la}"], z_b_cal)
            r_haar = random_orthogonal_control(r_text, seed=20261204 + best_la)
            z_img_val = data[f"vis_real_visual_mean_L{best_la}"][val_idx]
            z_txt_val = data[f"vis_text_L{best_la}"][val_idx]
            delta_mu = np.mean(z_img_val, axis=0) - np.mean(z_txt_val, axis=0)

            z_img_test = data[f"vis_real_visual_mean_L{best_la}"][test_idx]
            z_shuf_test = data[f"vis_shuf_visual_mean_L{best_la}"][test_idx]
            z_blank_test = np.repeat(data[f"vis_blank_visual_mean_L{best_la}"], len(test_idx), axis=0)

            r_img2text = fit_procrustes(z_img_val, z_b_val_text)
            ridge_results: Dict[str, object] = {}
            for alpha in (1.0, 10.0, 100.0):
                ma, mb, w = _fit_ridge_map(z_img_val, z_b_val_text, alpha=alpha)
                ev_r = evaluate_swaps(model, tokenizer, test_items, _apply_ridge(z_img_test, ma, mb, w), lb, cand_pool)
                ridge_results[f"alpha_{alpha}"] = {k: v for k, v in ev_r.items() if k != "per_item"}

            donor_out["val_selected_layer_a"] = best_la
            donor_out["val_sweep"] = val_sweep
            donor_out["confirmatory_test"] = {
                "zero_shot_r": evaluate_swaps(model, tokenizer, test_items, r_text.transform(z_img_test), lb, cand_pool),
                "r_plus_shift": evaluate_swaps(model, tokenizer, test_items, r_text.transform(z_img_test - delta_mu), lb, cand_pool),
                "r_img2text_orth": {k: v for k, v in evaluate_swaps(model, tokenizer, test_items, r_img2text.transform(z_img_test), lb, cand_pool).items() if k != "per_item"},
                "ridge_img2text": ridge_results,
                "shuf_16x16": evaluate_swaps(model, tokenizer, test_items, r_text.transform(z_shuf_test), lb, cand_pool),
                "blank": evaluate_swaps(model, tokenizer, test_items, r_text.transform(z_blank_test), lb, cand_pool),
                "haar": evaluate_swaps(model, tokenizer, test_items, r_haar.transform(z_img_test), lb, cand_pool),
            }

        # Part B: Outlier silencing (avni) on Gemma-4 (all 3 recipients) and Qwen3.5 -> Qwen3-8B
        run_outlier_layers: List[int] = []
        if d_tag == "gemma4_e4b":
            run_outlier_layers = [4, 10]
        elif d_tag == "qwen35_9b" and task_idx == 2:
            run_outlier_layers = [8, 18]

        if run_outlier_layers:
            outlier_res: Dict[str, object] = {}
            max_abs_b = np.max(np.abs(z_b_cal), axis=0)
            for la in run_outlier_layers:
                if la not in layers_a:
                    continue
                z_a_cal = data[f"cal_text_L{la}"]
                max_abs_a = np.max(np.abs(z_a_cal), axis=0)
                z_txt_test = data[f"vis_text_L{la}"][test_idx]
                z_img_val = data[f"vis_real_visual_mean_L{la}"][val_idx]
                z_txt_val = data[f"vis_text_L{la}"][val_idx]
                z_img_test = data[f"vis_real_visual_mean_L{la}"][test_idx]

                layer_out: Dict[str, object] = {
                    "donor_top10_max_abs": [round(float(x), 3) for x in np.sort(max_abs_a)[::-1][:10].tolist()],
                    "donor_median_max_abs": round(float(np.median(max_abs_a)), 3),
                }

                for mode, k in [("top", 0), ("top", 5), ("top", 10), ("top", 20), ("rand", 10)]:
                    if k == 0:
                        za_c, zb_c = z_a_cal, z_b_cal
                        za_tt, za_iv, za_tv, za_it = z_txt_test, z_img_val, z_txt_val, z_img_test
                    elif mode == "top":
                        idx_a = np.argsort(max_abs_a)[::-1][:k]
                        idx_b = np.argsort(max_abs_b)[::-1][:k]
                        za_c = _zero_top_k(z_a_cal, idx_a)
                        zb_c = _zero_top_k(z_b_cal, idx_b)
                        za_tt = _zero_top_k(z_txt_test, idx_a)
                        za_iv = _zero_top_k(z_img_val, idx_a)
                        za_tv = _zero_top_k(z_txt_val, idx_a)
                        za_it = _zero_top_k(z_img_test, idx_a)
                    else:
                        idx_a = rng.choice(z_a_cal.shape[1], size=k, replace=False)
                        idx_b = rng.choice(z_b_cal.shape[1], size=k, replace=False)
                        za_c = _zero_top_k(z_a_cal, idx_a)
                        zb_c = _zero_top_k(z_b_cal, idx_b)
                        za_tt = _zero_top_k(z_txt_test, idx_a)
                        za_iv = _zero_top_k(z_img_val, idx_a)
                        za_tv = _zero_top_k(z_txt_val, idx_a)
                        za_it = _zero_top_k(z_img_test, idx_a)

                    pmap = fit_procrustes(za_c, zb_c)
                    d_mu = np.mean(za_iv, axis=0) - np.mean(za_tv, axis=0)

                    z_hat_t2t = pmap.transform(za_tt)
                    z_hat_vis = pmap.transform(za_it)
                    z_hat_sh = pmap.transform(za_it - d_mu)
                    if k > 0:
                        z_hat_t2t = _zero_top_k(z_hat_t2t, idx_b)
                        z_hat_vis = _zero_top_k(z_hat_vis, idx_b)
                        z_hat_sh = _zero_top_k(z_hat_sh, idx_b)

                    ev_t2t = evaluate_swaps(model, tokenizer, test_items, z_hat_t2t, lb, cand_pool)
                    ev_vis = evaluate_swaps(model, tokenizer, test_items, z_hat_vis, lb, cand_pool)
                    ev_sh = evaluate_swaps(model, tokenizer, test_items, z_hat_sh, lb, cand_pool)
                    layer_out[f"{mode}_k{k}"] = {
                        "text2text": {kk: vv for kk, vv in ev_t2t.items() if kk != "per_item"},
                        "zero_shot_vis": {kk: vv for kk, vv in ev_vis.items() if kk != "per_item"},
                        "vis_plus_shift": {kk: vv for kk, vv in ev_sh.items() if kk != "per_item"},
                    }
                outlier_res[f"L{la}"] = layer_out
            donor_out["outlier_silencing"] = outlier_res

        report["donors"][d_tag] = donor_out
        # Incremental checkpoint upload after each donor so partial results are never lost
        out_dir.mkdir(parents=True, exist_ok=True)
        part_path = out_dir / f"combined_v2_{rec_tag}_{d_tag}.json"
        part_path.write_text(json.dumps(donor_out, indent=2), encoding="utf-8")
        gcs_upload(part_path, bucket, f"{prefix}/results/combined_v2_{rec_tag}_{d_tag}.json")

    report["elapsed_sec"] = round(time.time() - t0, 1)
    out_dir.mkdir(parents=True, exist_ok=True)
    res_path = out_dir / f"combined_v2_{rec_tag}.json"
    res_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    gcs_upload(res_path, bucket, f"{prefix}/results/combined_v2_{rec_tag}.json")
    logger.info("combined_v2 %s finished in %.1f s", rec_tag, time.time() - t0)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=["extract_donors", "eval_recipients", "reinforce", "select_val_layer", "combined_v2"], required=True)
    parser.add_argument("--bucket", default=os.environ.get("GCS_BUCKET", ""))
    parser.add_argument("--prefix", default=os.environ.get("GCS_PREFIX", "cross-modal"))
    parser.add_argument("--task-index", type=int, default=int(os.environ.get("CLOUD_RUN_TASK_INDEX", "0")))
    parser.add_argument("--out-dir", type=Path, default=ROOT / "results")
    args = parser.parse_args()

    if args.phase == "extract_donors":
        run_extract_donor(args.task_index, args.bucket, args.prefix, args.out_dir)
    elif args.phase == "eval_recipients":
        run_eval_recipient(args.task_index, args.bucket, args.prefix, args.out_dir)
    elif args.phase == "reinforce":
        run_reinforce(args.task_index, args.bucket, args.prefix, args.out_dir)
    elif args.phase == "select_val_layer":
        run_select_val_layer(args.task_index, args.bucket, args.prefix, args.out_dir)
    else:
        run_combined_v2(args.task_index, args.bucket, args.prefix, args.out_dir)


if __name__ == "__main__":
    main()
