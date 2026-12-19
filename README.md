# FoldResponse

[![Two simulated dexterous hands folding a pink sheet of paper. Click to watch the video.](media/preview.gif)](https://github.com/syt2004/FoldResponse/raw/main/media/foldresponse.mp4)

[Watch the MP4](https://github.com/syt2004/FoldResponse/raw/main/media/foldresponse.mp4) · [Original video](media/foldresponse-original.mp4) · [Dataset and checkpoints](https://huggingface.co/datasets/syt2004/FoldResponse)

## 1. What does it take to fold paper with two hands?

An origami diagram specifies where a crease should go. A robot must also decide how to approach the sheet, close its fingers, move a captured panel, release it and reposition both hands for the next fold. FoldResponse studies that execution problem in simulation.

We built a dataset of two simulated **Sharpa Wave 01** hands folding paper, then trained one policy across **23 designs**. At each decision, the policy receives observations of the hands and paper together with the current geometric goal. It predicts motion for both wrists and fingers. The executor measures the new state before asking for more commands.

The video illustrates the task. The reproducible demo below starts from a flat sheet and runs the learned policy in a **kinematically assisted simulator**. Its geometric pinch model, wrist-driven folding aids and simplified paper response make rollouts faster. The demo does not establish success under unassisted contact dynamics or on real hardware.

## 2. From physical demonstrations to a shared policy

**Demonstrations.** We converted tutorial keyframes from [PurelandFold](https://huggingface.co/datasets/mayaweiz/PurelandFold) into material-space goals, crease segments and paper meshes. We then simulated bimanual executions with libuipc, using a supported, pre-scored sheet and two floating hands without arm constraints. We recorded observations, actions, next observations and operation boundaries. Some trajectories share a successful prefix and diverge later. Some redundant fold–unfold cycles were omitted on the pre-scored sheet. The manifest records these choices. Reproduction starts from the released trajectories. The demonstration collection controller is excluded.

| Split | Contents | What it tests |
| --- | --- | --- |
| Training | 66 trajectories covering 23 designs | Shared control across designs |
| Validation | 3 trajectories of bird, car and tulip | New trajectories of known designs |
| Held-out designs | Heart, cup, rocket and penguin, with goal assets only | Transfer to designs without robot demonstrations |

The 69 trajectories contain **3,387,768 native transitions**. They are not 69 independent designs. The four held-out designs have been used for development or evaluation. The supplied goals specify the folding sequence, so this is not a test of discovering a plan from an image.

**Response learning.** For selected training states we simulated seven short action alternatives, including opening the hand, delaying a grasp and lifting. The response model predicts paper motion and contact. An auxiliary metric loss brings states with similar action responses closer together. Encoder pretraining uses 100 training anchors with 700 branches. Another 23 anchors are reserved for response diagnostics. The training script checks whether changing the action changes predictive performance.

**Policy learning.** We use imitation learning with the temporal U-Net from [Diffusion Policy](https://github.com/real-stanford/diffusion_policy). The policy conditions on the response representation and five observations sampled from the last two seconds. It predicts 64 future bimanual targets in the current goal frame at 10 Hz. During execution the controller uses a short portion of a prediction, observes the result and replans. The policy receives neither a task ID nor a reference hand trajectory at inference.

| Stage | Cumulative steps | Training signal |
| --- | ---: | --- |
| Response pretraining | 1,200, separate model | Motion, contact and cross-design response similarity |
| Shared policy | 6,000 | Demonstration actions and response features |
| Harder comparisons | 12,000 | Similar poses with different responses |
| Correction distillation | 100,000 | Demonstrations plus 16 verified recovery clips |

The three policy stages continue from the preceding checkpoint. The executor supplies geometric constraints and advances the goal when its completion conditions are met. Report assisted completion separately from offline validation loss.

## 3. Install, download and reproduce

Use Linux x86-64, Python 3.11, a CUDA-capable NVIDIA GPU, a driver compatible with the CUDA 12.1 PyTorch wheel, Git and Bash. The reference hardware is an A100 with 40 GB of memory. Headless rendering also needs EGL and FFmpeg. Run commands from the repository root. The examples select GPU 0. The downloader verifies each artifact before use. Only load PyTorch checkpoints from sources you trust.

### Install

On Ubuntu, install the system tools if needed. Use an existing installation of [uv](https://docs.astral.sh/uv/) or install it with pip.

```bash
sudo apt-get update
sudo apt-get install -y git ffmpeg libegl1 libgl1 python3-venv
python3 -m venv "$HOME/.local/share/foldresponse-tools"
"$HOME/.local/share/foldresponse-tools/bin/python" -m pip install uv
export PATH="$HOME/.local/share/foldresponse-tools/bin:$PATH"
git clone https://github.com/syt2004/FoldResponse.git
cd FoldResponse
bash deploy/install.sh
.venv-learn/bin/python -c 'import torch; assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0))'
```

The installer creates `.venv-learn` for training and policy execution and `.venv` for Newton rendering. For training alone use `bash deploy/install.sh train`. A local build of the original data collection simulator is unnecessary.

### Run a closed-loop demo

The demo downloads about 234 MB of scene assets and the 25,000-step checkpoint. It runs without the 97 GB training set. No Hugging Face login is required for public files.

```bash
unset FOLD_RUN_DIR
P=.venv-learn/bin/python
$P scripts/download_release.py --profile demo
$P scripts/compare_fold_response_100k.py --gpus 0 --steps 25000 --works yacht
CASE=outputs/fold_response_100k/comparison/evaluation/25000/standard/yacht_nominal
cat "$CASE/result.json"
CUDA_VISIBLE_DEVICES=0 $P scripts/render_policy_artifacts.py "$CASE/rollout" --fps 10
```

Inspect `complete`, `failure` and `operations` in the JSON. For the reference yacht run, the target is four completed operations. Open `rollout/final_top.png` and `rollout/replay.mp4` to inspect the result. A completed command alone does not mean the paper reached the goal. To run the held-out heart, replace `--works yacht` with `--works heart` and use `heart_nominal` in the output path.

### Train from the released data

> The full dataset is being uploaded. Wait for all 69 shards before running the training download.

Allow about 97.2 GB for the training files, 7.8 GB for the rebuilt cache, and additional space for environments and checkpoints. The download script checks each file against [the SHA-256 manifest](deploy/files.json). Run it again to resume. The HDF5 index has relative links to the episode files, so keep the directory layout intact.

```bash
export CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export FOLD_RUN_DIR=outputs/repro_01
P=.venv-learn/bin/python
$P scripts/download_release.py --profile train
$P scripts/prepare_diffusion_cache.py --config configs/fold_response_v1.json
$P scripts/train_response_world.py --data outputs/fold_response_v1/world_branches --out "$FOLD_RUN_DIR/world" --steps 1200
$P scripts/train_fold_response_100k.py
```

The response results are in `$FOLD_RUN_DIR/world/best.json`. The shared policy saves `policy/latest.pt`, selected checkpoints and `policy/best.json`. To resume interrupted policy training, keep the same run directory and run `.venv-learn/bin/python scripts/train_fold_response_100k.py --resume`.

### Compare checkpoints

After training, keep `FOLD_RUN_DIR` set to evaluate your run. To compare the released 14k, 25k and 90k checkpoints on the same evaluation cases, use the following commands.

```bash
unset FOLD_RUN_DIR
P=.venv-learn/bin/python
$P scripts/download_release.py --profile comparison
$P scripts/compare_fold_response_100k.py --gpus 0 --steps 14000 25000 90000 --works yacht heart
```

Omit `--works` for the 13-design comparison. Completed cases are reused. Choose a fresh run directory for independent training. Use `--profile all` to download all five policy checkpoints, training data and scene assets. The 4k checkpoint was selected by the offline composite score, the 14k checkpoint by the correction-stage score, and the 90k checkpoint by wrist error. These selections do not rank physical task success.

**Attribution.** Tutorial geometry was adapted from [mayaweiz/PurelandFold](https://huggingface.co/datasets/mayaweiz/PurelandFold) under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The scene bundle includes Sharpa's hand model notices. The vendored Diffusion Policy components retain their [MIT license](third_party/diffusion_policy/LICENSE). We use [libuipc](https://github.com/spiriMirror/libuipc) for the physical demonstrations and [Newton](https://github.com/newton-physics/newton) for rendering.
