"""Donor VLM extraction for Cross-Modal Plato's Key.

Supports modern ungated VLMs in transformers==4.51.3:
  - unsloth/gemma-3-4b-it (Gemma3ForConditionalGeneration)
  - Qwen/Qwen2.5-VL-7B-Instruct (Qwen2_5_VLForConditionalGeneration)

Extracts hidden states at normalized layer depths for:
  1. Text-only calibration prompts (last token of subject) -> Z_text_cal
  2. Visual test items (3 positions in one forward pass):
       - visual_mean: mean over all image patch tokens
       - visual_last: last image patch token before text
       - prompt_last: last token of neutral text prompt ("This is a photo of")
  3. Text-only counterparts of visual test items (for Modality Gap decomposition)
  4. Negative visual controls (blank image + 16x16 patch-shuffled image)
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor

logger = logging.getLogger(__name__)


def get_language_layers(model: nn.Module) -> nn.ModuleList:
    """Locate transformer decoder layers inside Gemma4, Qwen3.5, Gemma3, Qwen3, or CausalLM."""
    candidates = [
        ("model", "language_model", "layers"),
        ("language_model", "model", "layers"),
        ("language_model", "layers"),
        ("model", "layers"),
        ("layers",),
    ]
    for path in candidates:
        obj = model
        ok = True
        for attr in path:
            if hasattr(obj, attr):
                obj = getattr(obj, attr)
            else:
                ok = False
                break
        if ok and isinstance(obj, nn.ModuleList) and len(obj) > 0:
            return obj
    # Fallback: pick the largest ModuleList whose path is not inside a vision encoder
    best: Optional[nn.ModuleList] = None
    for name, mod in model.named_modules():
        if isinstance(mod, nn.ModuleList) and len(mod) >= 12 and "vision" not in name.lower():
            if best is None or len(mod) > len(best):
                best = mod
    if best is not None:
        return best
    raise AttributeError(
        f"Could not locate decoder layers in {type(model).__name__}"
    )


def get_model_device(model: nn.Module) -> torch.device:
    for p in model.parameters():
        if p.device.type != "meta":
            return p.device
    return torch.device("cpu")


def find_subject_last_token_index(
    tokenizer, prompt: str, subject: str
) -> Tuple[List[int], int]:
    """Find the token index of the last token of `subject` inside `prompt`."""
    enc = tokenizer(
        prompt,
        add_special_tokens=True,
        return_offsets_mapping=True,
    )
    input_ids = enc["input_ids"]
    offsets = enc["offset_mapping"]
    idx_char = prompt.lower().rfind(subject.lower())
    if idx_char == -1:
        return input_ids, len(input_ids) - 1
    end_char = idx_char + len(subject)
    best_tok = len(input_ids) - 1
    for i, (s, e) in enumerate(offsets):
        if s == e == 0 and i > 0:
            continue
        if s < end_char and e > idx_char:
            best_tok = i
    return input_ids, best_tok


def find_visual_token_span(
    input_ids: Sequence[int], processor, model_config=None
) -> Tuple[int, int]:
    """Identify [start, end) indices of image tokens in `input_ids`."""
    tok = processor.tokenizer
    candidate_ids = set()
    if model_config is not None:
        for attr in ("image_token_id", "image_token_index", "vision_token_id"):
            val = getattr(model_config, attr, None)
            if isinstance(val, int):
                candidate_ids.add(val)
    for attr in ("image_token_id", "vision_token_id"):
        val = getattr(tok, attr, None)
        if isinstance(val, int):
            candidate_ids.add(val)
    for special in ("<image_soft_token>", "<|image_pad|>", "<image>", "<|vision_pad|>"):
        tid = tok.convert_tokens_to_ids(special)
        if isinstance(tid, int) and tid >= 0 and tid != tok.unk_token_id:
            candidate_ids.add(tid)

    positions = [i for i, tid in enumerate(input_ids) if tid in candidate_ids]
    if not positions:
        # Fallback: assume visual tokens are the prefix before the last 8 text tokens
        n = len(input_ids)
        return 0, max(1, n - 8)
    return positions[0], positions[-1] + 1


def normalized_layers(num_layers: int, fracs: Sequence[float]) -> List[int]:
    """Map normalized depth fractions in (0, 1) to unique valid layer indices."""
    idxs = sorted({max(0, min(num_layers - 1, int(round(f * num_layers)))) for f in fracs})
    return idxs


def load_vlm(model_id: str, dtype: torch.dtype = torch.bfloat16):
    logger.info("Loading VLM donor: %s", model_id)
    processor = AutoProcessor.from_pretrained(model_id, trust_remote_code=False)
    try:
        model = AutoModelForImageTextToText.from_pretrained(
            model_id,
            torch_dtype=dtype,
            device_map="auto",
            trust_remote_code=False,
            use_kernels=False,
        )
    except TypeError:
        model = AutoModelForImageTextToText.from_pretrained(
            model_id,
            torch_dtype=dtype,
            device_map="auto",
            trust_remote_code=False,
        )
    model.eval()
    return model, processor


@torch.no_grad()
def extract_text_states(
    model: nn.Module,
    processor,
    items: Sequence[Dict[str, object]],
    layer_indices: Sequence[int],
    prompt_key: str = "prompt",
) -> Dict[int, np.ndarray]:
    """Extract hidden states at the last subject token for text-only items."""
    layers = get_language_layers(model)
    tok = processor.tokenizer
    device = get_model_device(model)
    layer_set = set(layer_indices)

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
            input_ids, subj_idx = find_subject_last_token_index(tok, prompt, subject)
            ids_t = torch.tensor([input_ids], dtype=torch.long, device=device)
            attn_t = torch.ones_like(ids_t)
            captured.clear()
            model(input_ids=ids_t, attention_mask=attn_t, use_cache=False)
            for li in layer_set:
                vec = captured[li][0, subj_idx].float().cpu().numpy()
                buffers[li].append(vec)
    finally:
        for h in hooks:
            h.remove()

    return {li: np.stack(buffers[li], axis=0).astype(np.float32) for li in layer_indices}


def _build_vlm_inputs(processor, image: Image.Image, prompt_text: str):
    """Build processor inputs cleanly for Gemma 4, Qwen 3.5, Gemma 3, and Qwen2.5-VL."""
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image"},
                {"type": "text", "text": prompt_text},
            ],
        }
    ]
    try:
        text = processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
    except TypeError:
        text = processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
    inputs = processor(
        text=[text],
        images=[image],
        return_tensors="pt",
    )
    return inputs


@torch.no_grad()
def extract_visual_states(
    model: nn.Module,
    processor,
    items: Sequence[Dict[str, object]],
    layer_indices: Sequence[int],
    root_dir: Path,
    image_key: str = "image_path",
) -> Dict[str, Dict[int, np.ndarray]]:
    """Extract visual hidden states at 3 positions: visual_mean, visual_last, prompt_last."""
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

    positions = ("visual_mean", "visual_last", "prompt_last")
    buffers: Dict[str, Dict[int, List[np.ndarray]]] = {
        pos: {li: [] for li in layer_indices} for pos in positions
    }

    try:
        for item in items:
            img_path = root_dir / str(item[image_key])
            with Image.open(img_path) as im:
                image = im.convert("RGB")
            prompt_text = str(item.get("vlm_prompt", "This is a photo of"))
            inputs = _build_vlm_inputs(processor, image, prompt_text)
            inputs = {
                k: (v.to(device) if isinstance(v, torch.Tensor) else v)
                for k, v in inputs.items()
            }
            input_ids = inputs["input_ids"][0].tolist()
            v_start, v_end = find_visual_token_span(input_ids, processor, model_config=model.config)
            p_last = len(input_ids) - 1

            captured.clear()
            model(**inputs, use_cache=False)
            for li in layer_indices:
                h = captured[li][0]  # (seq_len, d)
                v_mean = h[v_start:v_end].mean(dim=0).float().cpu().numpy()
                v_last = h[v_end - 1].float().cpu().numpy()
                p_vec = h[p_last].float().cpu().numpy()
                buffers["visual_mean"][li].append(v_mean)
                buffers["visual_last"][li].append(v_last)
                buffers["prompt_last"][li].append(p_vec)
    finally:
        for h in hooks:
            h.remove()

    return {
        pos: {li: np.stack(buffers[pos][li], axis=0).astype(np.float32) for li in layer_indices}
        for pos in positions
    }


@torch.no_grad()
def evaluate_vlm_recognition(
    model: nn.Module,
    processor,
    items: Sequence[Dict[str, object]],
    root_dir: Path,
    max_new_tokens: int = 16,
) -> List[Dict[str, object]]:
    """Check whether the donor VLM natively recognizes each visual entity."""
    device = get_model_device(model)
    out_rows = []
    for item in items:
        img_path = root_dir / str(item["image_path"])
        with Image.open(img_path) as im:
            image = im.convert("RGB")
        q = (
            "Name the country of this flag in 1 to 3 words."
            if item["category"] == "flag"
            else "Name this famous landmark in 1 to 5 words."
        )
        inputs = _build_vlm_inputs(processor, image, q)
        inputs = {
            k: (v.to(device) if isinstance(v, torch.Tensor) else v)
            for k, v in inputs.items()
        }
        in_len = inputs["input_ids"].shape[1]
        gen = model.generate(
            **inputs, max_new_tokens=max_new_tokens, do_sample=False
        )
        ans = processor.tokenizer.decode(gen[0, in_len:], skip_special_tokens=True).strip()
        subj = str(item["subject"]).lower()
        recognized = subj in ans.lower()
        out_rows.append(
            {
                "id": item["id"],
                "subject": item["subject"],
                "vlm_answer": ans,
                "recognized": recognized,
            }
        )
    return out_rows
