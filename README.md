<h1 align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/figures/logo-dark.png">
    <source media="(prefers-color-scheme: light)" srcset="docs/figures/logo.png">
    <img src="docs/figures/logo.png" height="34" alt="PROVE">
  </picture>
  PROVE
</h1>
<p align="center"><strong>Predict-to-Specify and Observe-to-Verify for Human-Aligned Evaluation of Mobile Manipulation</strong></p>

<p align="center">
  <a href="https://sj-li.com/projects/prove/"><img src="https://img.shields.io/badge/Project-Page-0969da.svg" alt="Project Page"></a>
  <a href="https://arxiv.org/abs/2611.33733"><img src="https://img.shields.io/badge/arXiv-2611.33733-b31b1b.svg" alt="arXiv"></a>
  <a href="https://huggingface.co/datasets/nihaocris/XR1-Val6500"><img src="https://img.shields.io/badge/HuggingFace-PROVE--Bench-ffd21e.svg" alt="PROVE-Bench Dataset"></a>
  <a href="https://huggingface.co/nihaocris/PROVE-Lite"><img src="https://img.shields.io/badge/HuggingFace-PROVE--Lite-ffd21e.svg" alt="PROVE-Lite Checkpoint"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache%202.0-green.svg" alt="Apache-2.0 License"></a>
</p>

**Did the robot finish the task?** A mug can sit inside a cabinet while the gripper is still holding it—simulator predicates often accept such failures without explaining why. We release two evaluators for different budgets:

- **PROVE (8B · offline evaluation):** Multi-stage frozen VLM pipeline (`Qwen3-VL-8B-Instruct`). Specifies physical success conditions from the instruction, initial scene, object reference, and a predicted goal image, then verifies those locked conditions against real terminal frames only (**96.83%** human agreement).
- **PROVE-Lite (4B · fast / RL reward):** Reference-free single-pass model distilled from PROVE onto `Qwen3.5-4B` (LoRA + decision/condition heads). Takes terminal frames only and predicts success, per-condition diagnoses, and a graded terminal reward in one forward pass (**38× faster**, **~half VRAM**).

## Examples

In all three `PROVE-Bench` rollouts below, the simulator reports success while PROVE (M3) and human reviewers reject them. Each clip shows the final second from the left, right, and wrist cameras.

| Task | Terminal views | Simulator | PROVE (M3) | Human |
|---|---|:---:|:---:|:---:|
| **Position the mug**<br>`t00-s00-r09` | [![Pick the mug from the counter and place it under the coffee machine dispenser.](docs/figures/t00-s00-r09.gif)](docs/figures/t00-s00-r09.gif) | ✅ Success | ❌ Failure | ❌ Failure |
| **Close the dishwasher**<br>`t02-s00-r00` | [![Close the dishwasher door.](docs/figures/t02-s00-r00.gif)](docs/figures/t02-s00-r00.gif) | ✅ Success | ❌ Failure | ❌ Failure |
| **Lower the heat**<br>`p0016-r01` | [![Lower the heat of the kettle.](docs/figures/p0016-r01.gif)](docs/figures/p0016-r01.gif) | ✅ Success | ❌ Failure | ❌ Failure |

## Results

Evaluated on **PROVE-Bench** (6,500 rollouts across 65 RoboCasa365 atomic actions).

| Evaluator | Human Agreement&nbsp;↑ | Inference Time (s/ep)&nbsp;↓ | Peak GPU Mem (GB)&nbsp;↓ |
|---|---:|---:|---:|
| Simulator&nbsp;predicate | 69.09% | — | — |
| GPT&#8209;6.1&nbsp;Sol&nbsp;direct&nbsp;judge | 86.12% | — | — |
| PROVE&nbsp;(8B,&nbsp;multi&#8209;stage) | **96.83%** | 10.21 | 16.95 |
| PROVE&#8209;Lite&nbsp;(4B,&nbsp;single&#8209;pass) | 91.20% | **0.27** | **8.97** |

- **Human Agreement:** Percentage of rollouts matching human success/failure labels.
- **Inference Time & Peak GPU Mem:** Seconds per episode and peak VRAM on a single NVIDIA RTX PRO 4500.

## Setup

Requires Linux, Python 3.12, and a CUDA GPU with BF16 support. Run all commands from the repository root, and keep `.venv-prove` and `.venv-lite` separate.

<details>
<summary><strong>One-Click Setup with Codex</strong></summary>

Open Codex at the repository root and paste:

> Read `README.md` and `AGENTS.md`. Verify Python 3.12, CUDA, and BF16 availability. Set up PROVE-Lite in `.venv-lite`. Check `PROVE_BENCH_DIR`, `BASE_4B`, and `LITE_CKPT`, and report missing assets before downloading. Prepare three examples with `prepare_samples.py`, run `prove_lite/infer.py` to a fresh output file, and verify each episode's `episode_id`, `label`, `checks`, `completion`, and `terminal_reward`.

</details>

Download [PROVE-Bench](https://huggingface.co/datasets/nihaocris/XR1-Val6500) (6,500 rollouts; 38,995 terminal three-view images) and prepare three disagreement examples:

```bash
python3.12 -m venv .venv-data
.venv-data/bin/python -m pip install huggingface_hub pillow
.venv-data/bin/hf auth login

export PROVE_BENCH_DIR="$PWD/benchmark"
.venv-data/bin/hf download nihaocris/XR1-Val6500 --repo-type dataset --local-dir "$PROVE_BENCH_DIR"
(
  set -e
  cd "$PROVE_BENCH_DIR"
  sha256sum -c SHA256SUMS
  for role in final-frames initial object-reference wm-goal; do
    tar -xf "$role.tar" --skip-old-files --no-same-owner
  done
)
.venv-data/bin/python prepare_samples.py "$PROVE_BENCH_DIR" --limit 3
```

This writes `samples/manifest.json` (model inputs) and `samples/labels.json` (human verdicts). Pass `--limit 0 --out evaluation` to prepare all 6,499 six-frame episodes.

<details>
<summary>Benchmark details &amp; notes</summary>

- **Labels:** 3,762 successes / 2,738 failures (`annotations/human-labels.jsonl`), valid for the original Xiaomi-Robotics-1 rollouts only.
- **Six-frame coverage:** Frames span `-1.0, -0.8, -0.6, -0.4, -0.2, 0.0 s`. Episode `p0538-r03` has 1 frame, so six-frame evaluation covers 6,499 episodes.
- **Data note:** The current manifest's `native_success` field differs from the simulator row in Table 2; this discrepancy is under investigation.

</details>

## PROVE

<p align="center"><img width="720" src="docs/figures/prove.png" alt="PROVE overview"></p>

Runs progressive specification (`M1` → `M2` → `M3`) and terminal verification on one frozen [Qwen3-VL-8B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct) backbone using pre-generated goal images in `PROVE-Bench` (no image-generation API call required).

```bash
export BASE_8B="$PWD/models/Qwen3-VL-8B-Instruct"
.venv-data/bin/hf download Qwen/Qwen3-VL-8B-Instruct --local-dir "$BASE_8B"

python3.12 -m venv .venv-prove
.venv-prove/bin/python -m pip install -r prove/requirements.txt

.venv-prove/bin/python prove/evaluate.py --model "$BASE_8B" \
  --manifest samples/manifest.json --methods M3 --output runs/prove
.venv-prove/bin/python prove/metrics.py --predictions runs/prove \
  --labels samples/labels.json --methods M3 --output runs/prove/metrics.json
```

Use `--methods M1 M2 M3` in a fresh output directory to compare all stages. See [prove/input_example.json](prove/input_example.json) for the input schema.

## PROVE-Lite

Reference-free single-pass evaluator distilled onto [Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B). Outputs binary `label`, per-condition `checks`, `completion`, and graded `terminal_reward` (80% binary + 20% condition completion).

```bash
export BASE_4B="$PWD/models/Qwen3.5-4B"
.venv-data/bin/hf download Qwen/Qwen3.5-4B --local-dir "$BASE_4B"

.venv-data/bin/hf download nihaocris/PROVE-Lite --local-dir weights
(cd weights && sha256sum -c SHA256SUMS)
export LITE_CKPT="$PWD/weights/checkpoint"

python3.12 -m venv .venv-lite
.venv-lite/bin/python -m pip install -r prove_lite/requirements.txt

.venv-lite/bin/python prove_lite/infer.py --base "$BASE_4B" \
  --checkpoint "$LITE_CKPT" --manifest samples/manifest.json \
  --output runs/lite/predictions.json
```

Use a fresh `--output` path for each run. See [prove_lite/reward.py](prove_lite/reward.py) and [prove_lite/schema.json](prove_lite/schema.json) for condition definitions and severity weights. *(This release provides inference and reward code only; training data and training scripts are not included.)*

## Citation

```bibtex
@article{lyu2026prove,
  title={PROVE: Predict-to-Specify and Observe-to-Verify for Human-Aligned Evaluation of Mobile Manipulation},
  author={Lyu, Bowen and Liu, Yunan and Fan, Liaoyuan and Cheng, Qinchuan and Duan, Jiafei and Tan, Cheston and Li, Shijie},
  journal={arXiv preprint arXiv:2611.33733},
  year={2026}
}
```

Built on [RoboCasa365](https://github.com/robocasa/robocasa) and [Qwen](https://huggingface.co/Qwen).
