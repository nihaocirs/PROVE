<h1 align="center">PROVE</h1>
<p align="center"><strong>Predict-to-Specify and Observe-to-Verify for Human-Aligned Evaluation of Mobile Manipulation</strong></p>
<p align="center"><a href="PROVE-release-private/paper/PROVE.pdf">Paper</a> · <a href="#when-the-simulator-reports-success">Examples</a> · <a href="#results">Results</a> · <a href="#setup">Setup</a> · <a href="#prove">PROVE</a> · <a href="#prove-lite">PROVE-Lite</a> · <a href="#citation">Citation</a></p>

**Did the robot finish the task?** A mug can reach the inside of a cabinet while the robot still holds it. PROVE checks whether the shelf supports the mug and whether the gripper has released it. When an attempt fails, the evaluator can explain which condition the robot missed.

## When the simulator reports success

For these three examples, the benchmark manifest records simulator success. The PROVE column shows the archived M3 predictions for these episodes. Each animation shows the last second of the rollout from the left, right, and wrist cameras. Select an animation to view it at full size.

| Task | Terminal views | Simulator | PROVE (M3) | Human |
|---|---|:---:|:---:|:---:|
| **Position the mug**<br>`t00-s00-r09` | [![Pick the mug from the counter and place it under the coffee machine dispenser.](docs/figures/t00-s00-r09.gif)](docs/figures/t00-s00-r09.gif) | Success | Failure | Failure |
| **Close the dishwasher**<br>`t02-s00-r00` | [![Close the dishwasher door.](docs/figures/t02-s00-r00.gif)](docs/figures/t02-s00-r00.gif) | Success | Failure | Failure |
| **Lower the heat**<br>`p0016-r01` | [![Lower the heat of the kettle.](docs/figures/p0016-r01.gif)](docs/figures/p0016-r01.gif) | Success | Failure | Failure |

## Results

The following results are from [Tables 2 and 4](PROVE-release-private/paper/PROVE.pdf). Table 2 compares evaluator decisions with human labels on **6,500 rollouts across 65 actions**. Lower error rates are better. Latency and peak GPU memory were measured on one NVIDIA RTX PRO 4500.

| Evaluator | Agreement ↑ | Wrong acceptance ↓ | Success rejection ↓ | Seconds / episode ↓ | Peak GB ↓ |
|---|---:|---:|---:|---:|---:|
| Simulator predicate | 69.09% | 22.32% | 37.16% | — | — |
| GPT-6.1 Sol direct judge | 86.12% | 14.50% | 13.42% | — | — |
| PROVE (M3, 8B) | **96.83%** | **5.84%** | **1.22%** | 10.21 | 16.95 |
| PROVE-Lite (4B) | 91.20% | 6.21% | 10.69% | **0.27** | **8.97** |

Wrong acceptance counts human failures judged successful. Success rejection counts human successes judged failed. Each rate uses its own human reference class as the denominator.

**Data note.** The current benchmark manifest's `native_success` field yields different aggregate results from the simulator row in Table 2. The source of the discrepancy remains unresolved.

## Setup

Use Linux, Python 3.12 and a CUDA GPU with BF16 support. From the repository root, enter the source directory and run the remaining commands there. Choose one evaluator to install. Both accept the same prepared examples.

```bash
cd PROVE-release-private
```

<details>
<summary><strong>Set up with Codex</strong></summary>

Copy this prompt into Codex from the repository root.

> Read README.md and PROVE-release-private/AGENTS.md. Run the commands inside PROVE-release-private/. Check Python, GPU and BF16 availability. Set up PROVE-Lite in its own environment. Check XR1_DIR, BASE_4B and LITE_CKPT, and report missing assets before downloading anything. Prepare three examples, run inference in a fresh output directory and verify that each episode has a verdict, condition checks and reward. Report actual results and any failures.

</details>

### XR1-Val6500

Xiaomi-Robotics-1 executed 10 rollouts in each of 10 scenes for each of 65 RoboCasa365 actions. Human reviewers labeled 3,762 successes and 2,738 failures.

Use a local validation export. Set `XR1_DIR` to the directory containing the four manifests below. Download [XR1-Val6500](https://huggingface.co/datasets/nihaocris/XR1-Val6500) and the [PROVE-Lite checkpoint](https://huggingface.co/nihaocris/PROVE-Lite) with the Hugging Face CLI. Private repositories require an authorized account.

<details>
<summary>Files, timestamps and episode coverage</summary>

- `initial-manifest.jsonl`, `object-reference-manifest.jsonl` and `wm-goal-manifest.jsonl` index the reference images.
- `final-frames-manifest.jsonl` records instructions, native outcomes, timestamps and image hashes. Each of the 38,995 terminal JPEGs contains left, right and wrist views.
- `annotations/human-labels.jsonl` contains human verdicts. Join by episode ID within the original XR1 collection.
- Six frames span the final second at −1.0, −0.8, −0.6, −0.4, −0.2 and 0 seconds. One episode, `p0538-r03`, has a single frame. The six-frame evaluation covers 6,499 episodes. Report this denominator separately from the full benchmark.

</details>

```bash
python3.12 -m venv .venv-data
.venv-data/bin/python -m pip install huggingface_hub
.venv-data/bin/hf auth login
export XR1_DIR="$PWD/benchmark"
.venv-data/bin/hf download nihaocris/XR1-Val6500 --repo-type dataset --local-dir "$XR1_DIR"
(
  set -e
  cd "$XR1_DIR"
  sha256sum -c SHA256SUMS
  for role in final-frames initial object-reference wm-goal; do
    tar -xf "$role.tar" --skip-old-files --no-same-owner
  done
)
.venv-data/bin/python -m pip install pillow
.venv-data/bin/python prepare_samples.py "$XR1_DIR" --limit 3
```

This selects the first three six-frame episodes where the simulator and human labels disagree. The script verifies the image hashes and separates the three camera views. It writes model inputs to `samples/manifest.json` and reference labels to `samples/labels.json`. Use `--limit 0 --out evaluation` to prepare all 6,499 six-frame episodes. Keep the source images in place.

## PROVE

![PROVE uses a proposed goal to specify success, then verifies each condition against observed frames.](docs/figures/prove.png)

**Predict to specify.** A frozen Qwen3-VL-8B-Instruct model derives conditions from the instruction (M1), refines them with the initial scene and object reference (M2), then uses a goal image generated by gpt-image-2 (M3).

**Observe to verify.** The verifier checks the conditions against recorded terminal frames. The generated goal guides specification only. The example uses existing goal images and requires no image-generation API call.

```bash
export BASE_8B=/path/to/Qwen3-VL-8B-Instruct
python3.12 -m venv .venv-prove
.venv-prove/bin/python -m pip install -r prove/requirements.txt
.venv-prove/bin/python prove/evaluate.py --model "$BASE_8B" \
  --manifest samples/manifest.json --methods M3 --output runs/prove
.venv-prove/bin/python prove/metrics.py --predictions runs/prove \
  --labels samples/labels.json --methods M3 --output runs/prove/metrics.json
```

Inspect `runs/prove/M3.json` and `runs/prove/errors.json`. To compare all stages, use `--methods M1 M2 M3` in both commands and choose a new run directory. [Base model](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct) · [Input format](PROVE-release-private/prove/input_example.json)

## PROVE-Lite

PROVE-Lite is a 4B evaluator distilled from PROVE. It uses the instruction, task schema and six terminal observations. One forward pass predicts success and diagnoses individual conditions without reference images. A graded reward combines binary success (80%) with condition completion (20%).

<p align="center"><img width="490" src="docs/figures/prove-lite.png" alt="Offline labeling, single-pass diagnosis and graded policy reward"></p>

Use the [Qwen3.5-4B base model](https://huggingface.co/Qwen/Qwen3.5-4B). Point `LITE_CKPT` at the extracted directory containing `adapter/`, `condition.pt`, `decision.pt` and `metadata.json`.

```bash
export BASE_4B=/path/to/Qwen3.5-4B
.venv-data/bin/hf download nihaocris/PROVE-Lite --local-dir weights
(cd weights && sha256sum -c SHA256SUMS)
export LITE_CKPT="$PWD/weights/checkpoint"
python3.12 -m venv .venv-lite
.venv-lite/bin/python -m pip install -r prove_lite/requirements.txt
.venv-lite/bin/python prove_lite/infer.py --base "$BASE_4B" \
  --checkpoint "$LITE_CKPT" --manifest samples/manifest.json \
  --output runs/lite/predictions.json
```

Use a fresh output filename for each run. Inspect [the reward function](PROVE-release-private/prove_lite/reward.py) and [the condition schema](PROVE-release-private/prove_lite/schema.json) to interpret predictions.

## Citation

*PROVE: Predict-to-Specify and Observe-to-Verify for Human-Aligned Evaluation of Mobile Manipulation.* [Manuscript](PROVE-release-private/paper/PROVE.pdf).
