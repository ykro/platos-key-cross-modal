# Borrowing Another Model's Eyes: Cross-Modal Key Transfer in Plato's Key

Code, visual-entity datasets, and experimental results for **Borrowing Another Model's Eyes** (cross-modal Plato's Key transfer from vision-language donors to text-only LLM recipients).

## Repository Layout

- `src/` — Orthogonal Procrustes alignment and cross-modal hidden-state swap utilities.
- `scripts/` — Dataset construction (`build_dataset.py`), shard runner (`run_cross_modal_shard.py`), verification (`verify_cross_modal.py`), and figure generation (`make_figures.py`).
- `data/` — Visual-entity evaluation metadata and prompts.
- `results/` — Donor recognition outputs, transfer and reinforcement JSON metrics across recipient models (`gemma2-9b`, `llama31-8b`, `qwen3-8b`), and generated figures.
- `tests/` — Unit tests.

## Quick Verification

```bash
python3 -m pytest tests/
python3 scripts/verify_cross_modal.py
python3 scripts/make_figures.py
```

## License

- Code: MIT License (`LICENSE`)
- Data and results: CC BY 4.0 (`DATA_LICENSE`)
