# AGENTS.md

Instructions for AI coding agents (e.g., Codex) setting up and verifying this repository.

## Repository Layout
- `prepare_samples.py` — Validates a local `PROVE-Bench` export, splits 768×256 composite frames into `left`/`right`/`wrist` views, and writes `samples/manifest.json` + `samples/labels.json`.
- `prove/` — Frozen Qwen3-VL-8B-Instruct evaluator (`evaluate.py`, `metrics.py`, `prompts.py`, `config.json`, `requirements.txt`, `input_example.json`).
- `prove_lite/` — Distilled single-pass Qwen3.5-4B evaluator & graded reward (`infer.py`, `model.py`, `data.py`, `reward.py`, `schema.json`, `config.json`, `requirements.txt`).
- `docs/figures/` — README figures and rollout GIFs.
- `LICENSE` — Apache-2.0 license.

## Environment Rules
1. Run all commands from the repository root.
2. Require Linux, Python 3.12, and a CUDA GPU with BF16 support. Verify `python3.12`, `nvidia-smi`, and `torch.cuda.is_bf16_supported()` before running GPU inference.
3. **Keep GPU environments separate**:
   - `.venv-data` for `huggingface_hub` and `pillow` (`prepare_samples.py`).
   - `.venv-prove` for `prove/requirements.txt` (`transformers==5.5.0`).
   - `.venv-lite` for `prove_lite/requirements.txt` (`transformers==5.22.1`, `peft==0.21.2`).
4. Never commit datasets, credentials, model weights, virtual environments, or generated runs (`benchmark/`, `models/`, `weights/`, `samples/`, `runs/`).

## Assets & Downloads
Check whether the following paths/env vars already exist before downloading anything; report missing assets and private-repo auth requirements (`hf auth login`) first:
- `PROVE_BENCH_DIR`: `PROVE-Bench` (`nihaocris/XR1-Val6500` Hugging Face dataset)
- `BASE_8B`: `Qwen/Qwen3-VL-8B-Instruct` (for `prove/evaluate.py`)
- `BASE_4B`: `Qwen/Qwen3.5-4B` (for `prove_lite/infer.py`)
- `LITE_CKPT`: `nihaocris/PROVE-Lite` extracted `checkpoint/` directory containing `adapter/`, `condition.pt`, `decision.pt`, and `metadata.json`

## Smoke-Test & Verification Rules
1. Follow `README.md` for exact CLI flags—do not invent flags or scripts.
2. **Never pass `samples/labels.json` to either inference entry point** (`prove/evaluate.py` or `prove_lite/infer.py`). Labels are only for `prove/metrics.py` or post-hoc comparison.
3. Always write inference outputs to a fresh output path/directory (`prove_lite/infer.py` rejects existing output files).
4. After running `prove_lite/infer.py`, verify:
   - Output episode IDs match `samples/manifest.json` 1-to-1.
   - Each episode contains a binary verdict (`label`), per-condition `checks`, `completion`, and `terminal_reward`.
5. Report actual outputs and any errors clearly, and explicitly distinguish a loader/environment check from a full GPU inference run.
