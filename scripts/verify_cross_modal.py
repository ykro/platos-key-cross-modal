#!/usr/bin/env python3
"""Automated Outside-Judge verifier for 08-platos-key-cross-modal.

Checks:
  1. Zero subject overlap between cal_text.jsonl and test_visual.jsonl.
  2. Majority-class ceiling on flags and landmarks (no class-imbalance confounder).
  3. Exact Table 1 and Figure 1/2 numbers against raw Cloud Run JSON outputs.
  4. Exact paired McNemar discordant counts (b, c) and donor-recognition sanity check.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RES = ROOT / "results"


def main() -> None:
    # 1. Zero leakage & class balance
    cal = [json.loads(l) for l in (DATA / "cal_text.jsonl").read_text().splitlines() if l.strip()]
    vis = [json.loads(l) for l in (DATA / "test_visual.jsonl").read_text().splitlines() if l.strip()]
    overlap = {r["subject"].lower() for r in cal} & {r["subject"].lower() for r in vis}
    assert not overlap, f"Subject leakage found: {overlap}"

    test_vis = [r for r in vis if r["split"] == "test_vis"]
    assert len(test_vis) == 59, f"Expected 59 test_vis items, got {len(test_vis)}"
    flag_max = Counter(r["object"] for r in test_vis if r["category"] == "flag").most_common(1)[0][1]
    lm_max = Counter(r["object"] for r in test_vis if r["category"] == "landmark").most_common(1)[0][1]
    assert flag_max == 1, f"Duplicate flag capital in test_vis: {flag_max}"
    assert lm_max <= 3, f"High landmark class imbalance: {lm_max}"

    # 2. Verify Table 1 & controls from reinforce JSONs
    g2_r = json.loads((RES / "reinforce_gemma2_9b.json").read_text())
    l3_r = json.loads((RES / "reinforce_llama31_8b.json").read_text())
    q3_f = json.loads((RES / "results_qwen3_8b.json").read_text())

    expected = [
        (g2_r, "qwen35_9b", "L8", 43, 23, 25, 9, 3, 20, 0),
        (l3_r, "qwen35_9b", "L8", 37, 18, 20, 5, 1, 17, 0),
        (l3_r, "gemma4_e4b", "L4", 19, 9, 9, 0, 2, 7, 0),
        (g2_r, "gemma4_e4b", "L4", 22, 7, 9, 1, 3, 5, 1),
    ]
    all_ctrls = []
    for doc, dtag, lk, t2t_k, zs_k, sh_k, em_k, shuf_k, b_exp, c_exp in expected:
        ld = doc["donors"][dtag]["early_layers"][lk]
        assert ld["text2text"]["top1_hits"] == t2t_k
        assert ld["real_visual_mean"]["top1_hits"] == zs_k
        assert ld["real_visual_mean_plus_delta_mu"]["top1_hits"] == sh_k
        assert ld["real_visual_mean_plus_delta_mu"]["em1_hits"] == em_k
        assert ld["shuf_visual_mean"]["top1_hits"] == shuf_k

        for ck in ("shuf_visual_mean", "blank_visual_mean", "haar_visual_mean"):
            all_ctrls.append(100.0 * ld[ck]["top1"])

        zs = [x["top1"] for x in ld["real_visual_mean"]["per_item"]]
        shuf = [x["top1"] for x in ld["shuf_visual_mean"]["per_item"]]
        b = sum(1 for a, b_ in zip(zs, shuf) if a == 1 and b_ == 0)
        c = sum(1 for a, b_ in zip(zs, shuf) if a == 0 and b_ == 1)
        assert (b, c) == (b_exp, c_exp), f"McNemar mismatch for {dtag}/{lk}: {(b, c)} vs {(b_exp, c_exp)}"

    assert round(min(all_ctrls), 1) == 1.7
    assert round(max(all_ctrls), 1) == 6.8

    # 3. Verify L3 centroid jump (Qwen3.5 -> Gemma 2)
    l3_g2 = g2_r["donors"]["qwen35_9b"]["early_layers"]["L3"]
    assert l3_g2["real_visual_mean"]["top1_hits"] == 5
    assert l3_g2["real_visual_mean_plus_delta_mu"]["top1_hits"] == 19
    zs3 = [x["top1"] for x in l3_g2["real_visual_mean"]["per_item"]]
    dm3 = [x["top1"] for x in l3_g2["real_visual_mean_plus_delta_mu"]["per_item"]]
    assert sum(1 for a, b_ in zip(dm3, zs3) if a == 1 and b_ == 0) == 16
    assert sum(1 for a, b_ in zip(dm3, zs3) if a == 0 and b_ == 1) == 2

    # 4. Verify Gemma 4 recognition sanity check (26.5% on recognized vs 0.0% on missed)
    g4_rec = json.loads((RES / "donor_gemma4_e4b_recog.json").read_text())
    rec_map = {x["id"]: x["recognized"] for x in g4_rec["items"]}
    g4_items = l3_r["donors"]["gemma4_e4b"]["early_layers"]["L4"]["real_visual_mean"]["per_item"]
    yes_hits = [x["top1"] for x in g4_items if rec_map[x["id"]]]
    no_hits = [x["top1"] for x in g4_items if not rec_map[x["id"]]]
    assert (sum(yes_hits), len(yes_hits)) == (9, 34)
    assert (sum(no_hits), len(no_hits)) == (0, 25)

    # 5. Verify Qwen3-8B boundary condition
    assert round(100 * q3_f["donors"]["qwen35_9b"]["exp0_self_swap"]["top1"], 1) == 81.4
    assert round(100 * q3_f["donors"]["qwen35_9b"]["exp0_text2text"]["top1"], 1) == 1.7

    print("ALL CROSS-MODAL VERIFICATION CHECKS PASSED (100% consistent with raw JSONs).")


if __name__ == "__main__":
    main()
