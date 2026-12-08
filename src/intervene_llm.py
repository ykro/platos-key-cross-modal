"""Recipient text-only LLM extraction and gradient-free Plato's Key intervention.

Replaces the residual stream vector at (layer l_B, last token of dummy subject)
with the rotated hidden state z_hat_B and evaluates:
  - First non-trivial token Exact Match (em1)
  - Top-1 accuracy among K=50 relation-matched candidate answers
  - Gold log-probability and delta_logp vs. unperturbed dummy prompt
"""

from __future__ import annotations

import logging
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from .extract_vlm import find_subject_last_token_index, get_language_layers, get_model_device

logger = logging.getLogger(__name__)


def load_recipient_llm(model_id: str, dtype: torch.dtype = torch.bfloat16):
    logger.info("Loading text-only recipient LLM: %s", model_id)
    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=False)
    try:
        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            torch_dtype=dtype,
            device_map="auto",
            trust_remote_code=False,
            use_kernels=False,
        )
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            torch_dtype=dtype,
            device_map="auto",
            trust_remote_code=False,
        )
    model.eval()
    return model, tokenizer


@torch.no_grad()
def extract_recipient_text_states(
    model: nn.Module,
    tokenizer,
    items: Sequence[Dict[str, object]],
    layer_indices: Sequence[int],
    prompt_key: str = "prompt",
) -> Dict[int, np.ndarray]:
    """Extract hidden states at the last subject token in the recipient LLM."""
    layers = get_language_layers(model)
    device = get_model_device(model)
    captured: Dict[int, torch.Tensor] = {}
    hooks = []

    def make_hook(li: int):
        def _hook(_mod, _inp, out):
            h = out[0] if isinstance(out, tuple) else out
            captured[li] = h.detach()
        return _hook

    for li in layer_indices:
        hooks.append(layers[li].register_forward_hook(make_hook(li)))

    buffers: Dict[int, List[np.ndarray]] = {li: [] for li in layer_indices}
    try:
        for item in items:
            prompt = str(item[prompt_key])
            subject = str(item["subject"])
            input_ids, subj_idx = find_subject_last_token_index(tokenizer, prompt, subject)
            ids_t = torch.tensor([input_ids], dtype=torch.long, device=device)
            captured.clear()
            model(input_ids=ids_t, use_cache=False)
            for li in layer_indices:
                buffers[li].append(captured[li][0, subj_idx].float().cpu().numpy())
    finally:
        for h in hooks:
            h.remove()

    return {li: np.stack(buffers[li], axis=0).astype(np.float32) for li in layer_indices}


def _first_answer_token_id(tokenizer, prompt: str, answer: str) -> int:
    """Return the first continuation token ID for `answer` following `prompt`."""
    sep = " " if (prompt and not prompt[-1].isspace() and not answer[0].isspace()) else ""
    ids = tokenizer.encode(sep + answer, add_special_tokens=False)
    if not ids:
        return tokenizer.eos_token_id or 0
    for tid in ids:
        if tokenizer.decode([tid]).strip():
            return tid
    return ids[0]


@torch.no_grad()
def evaluate_swaps(
    model: nn.Module,
    tokenizer,
    items: Sequence[Dict[str, object]],
    z_hat_b: np.ndarray,
    layer_b: int,
    candidate_pool_by_rel: Dict[str, List[str]],
    dummy_by_rel: Optional[Dict[str, str]] = None,
) -> Dict[str, object]:
    """Run single-pass Plato's Key swaps at `layer_b` and compute EM1, Top-1@K, delta_logp."""
    if dummy_by_rel is None:
        dummy_by_rel = {
            "country_capital": "Antarctica",
            "landmark_country": "Atlantis",
        }

    layers = get_language_layers(model)
    device = get_model_device(model)
    target_layer = layers[layer_b]

    em1_hits = 0
    top1_hits = 0
    delta_logps: List[float] = []
    per_item: List[Dict[str, object]] = []

    for i, item in enumerate(items):
        rel = str(item["relation"])
        dummy = dummy_by_rel.get(rel, "Atlantis")
        # Ensure dummy != target subject
        if dummy.lower() == str(item["subject"]).lower():
            dummy = "Narnia"
        tmpl = str(item["recipient_template"])
        prompt = tmpl.format(dummy=dummy)
        target_ans = str(item["object"])

        input_ids, subj_idx = find_subject_last_token_index(tokenizer, prompt, dummy)
        ids_t = torch.tensor([input_ids], dtype=torch.long, device=device)

        # Unperturbed baseline logits
        base_logits = model(input_ids=ids_t, use_cache=False).logits[0, -1].float()
        base_logprobs = F.log_softmax(base_logits, dim=-1)

        # Intervened forward pass
        vec_t = torch.from_numpy(z_hat_b[i]).to(device=device)

        def _swap_hook(_mod, _inp, out):
            if isinstance(out, tuple):
                h = out[0].clone()
                h[0, subj_idx] = vec_t.to(dtype=h.dtype)
                return (h,) + out[1:]
            h = out.clone()
            h[0, subj_idx] = vec_t.to(dtype=h.dtype)
            return h

        handle = target_layer.register_forward_hook(_swap_hook)
        try:
            swap_logits = model(input_ids=ids_t, use_cache=False).logits[0, -1].float()
        finally:
            handle.remove()

        swap_logprobs = F.log_softmax(swap_logits, dim=-1)
        gold_tid = _first_answer_token_id(tokenizer, prompt, target_ans)
        pred_tid = int(torch.argmax(swap_logits).item())
        pred_str = tokenizer.decode([pred_tid]).strip()

        em1 = int(pred_tid == gold_tid or pred_str.lower() == target_ans.split()[0].lower())
        d_lp = float((swap_logprobs[gold_tid] - base_logprobs[gold_tid]).item())

        # Candidate ranking over relation-matched pool (up to K=50)
        cands = list(candidate_pool_by_rel.get(rel, [target_ans]))
        if target_ans not in cands:
            cands.append(target_ans)
        cand_tids = [_first_answer_token_id(tokenizer, prompt, c) for c in cands]
        cand_scores = [float(swap_logprobs[tid].item()) for tid in cand_tids]
        best_cand = cands[int(np.argmax(cand_scores))]
        top1 = int(best_cand.lower() == target_ans.lower())

        em1_hits += em1
        top1_hits += top1
        delta_logps.append(d_lp)
        per_item.append(
            {
                "id": item["id"],
                "category": item["category"],
                "subject": item["subject"],
                "gold": target_ans,
                "pred_token": pred_str,
                "em1": em1,
                "top1": top1,
                "delta_logp": round(d_lp, 4),
            }
        )

    n = max(1, len(items))
    return {
        "n": len(items),
        "em1": em1_hits / n,
        "em1_hits": em1_hits,
        "top1": top1_hits / n,
        "top1_hits": top1_hits,
        "mean_delta_logp": float(np.mean(delta_logps)) if delta_logps else 0.0,
        "median_delta_logp": float(np.median(delta_logps)) if delta_logps else 0.0,
        "per_item": per_item,
    }
