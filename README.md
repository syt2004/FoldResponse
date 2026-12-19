<h1 align="center">FoldResponse</h1>
<p align="center"><strong>Learning to fold paper with two dexterous hands in simulation</strong></p>

<p align="center">
  <a href="https://huggingface.co/datasets/syt2004/FoldResponse"><img src="media/badges/dataset.svg" alt="Hugging Face · 69 demonstrations"></a>
  <a href="https://huggingface.co/datasets/syt2004/FoldResponse/tree/main/outputs/fold_response_100k/policy"><img src="media/badges/models.svg" alt="Hugging Face · 5 policy checkpoints"></a>
  <a href="#train-from-the-released-data"><img src="media/badges/training.svg" alt="PyTorch training instructions"></a>
</p>

<p align="center">
  <a href="https://github.com/syt2004/FoldResponse/raw/main/media/foldresponse.mp4"><img src="media/preview.gif" width="720" alt="Two simulated dexterous hands folding a pink sheet of paper"></a>
</p>

<p align="center">
  <a href="https://github.com/syt2004/FoldResponse/raw/main/media/foldresponse.mp4"><strong>Watch video</strong></a> &nbsp;·&nbsp;
  <a href="media/foldresponse-original.mp4">Original MP4</a> &nbsp;·&nbsp;
  <a href="#install">Install</a> &nbsp;·&nbsp;
  <a href="#run-a-closed-loop-demo">Run the demo</a> &nbsp;·&nbsp;
  <a href="#compare-checkpoints">Compare checkpoints</a>
</p>

## 1. Folding paper with two hands

A crease tells a robot **where to fold**. How should it grasp the paper, move a flap, let go and reach for the next fold? FoldResponse studies how a single policy can learn these decisions across **23 origami designs**.

Two simulated Sharpa Wave 01 hands start with a flat sheet. Given the current fold goal and recent observations of the hands and paper, the policy predicts wrist and finger motion. The controller executes a short sequence, observes how the paper moved and asks for a new prediction.

| Yacht · Training design | Heart · Held-out design |
| :---: | :---: |
| ![Final yacht from the 25k checkpoint](media/yacht.png) | ![Final heart from the same checkpoint](media/heart.png) |
| **4/4** operations · 10,310 simulation ticks | **14/14** operations · 39,921 simulation ticks |

Both images are final frames from single closed-loop runs with the **same 25,000-step checkpoint** and the default initial conditions. The counts show progress within each run. They do not estimate success rates.

> [!NOTE]
> The demo uses **kinematically assisted simulation**. The executor handles geometric pinch constraints, helps move the paper with the wrists and advances through a supplied fold sequence. These results do not establish unassisted contact performance or real-world transfer.

## 2. From simulated demonstrations to a shared policy

### Building the dataset

We converted [PurelandFold](https://huggingface.co/datasets/mayaweiz/PurelandFold) tutorial keyframes into goals in paper coordinates, crease segments and meshes. With libuipc we simulated two floating hands manipulating a supported, pre-scored sheet without arm constraints. We recorded observations, actions, next observations and operation boundaries.

The **69 trajectories** contain **3,387,768 transitions**. Some trajectories start from a shared successful sequence and branch later. We also omitted redundant fold–unfold cycles on the pre-scored sheet where the paper returned to its starting shape. The manifest records these choices. Reproduction starts from the released trajectories. The collection controller is excluded.

| Split | Contents | What it tests |
| --- | --- | --- |
| Training | 66 trajectories covering 23 designs | Shared control across designs |
| Validation | 3 trajectories of bird, car and tulip | New trajectories of known designs |
| Held-out designs | Heart, cup, rocket and penguin, with goal assets only | Transfer to designs without robot demonstrations |

The four held-out designs have been used for development or evaluation. Their geometric goals specify the sequence, so the transfer test measures execution given a plan.

### Learning how paper responds

What happens if the fingers open now, or if the hand waits before grasping? We simulated seven short action alternatives at each of 100 training states. A response model learns to predict paper motion and contact from the resulting 700 branches. A metric loss brings together states that react similarly to the same actions, even across designs. We reserve 23 more states for diagnostics and check whether changing the action changes predictive performance.

### Training the shared policy

We use imitation learning with the temporal U-Net from [Diffusion Policy](https://github.com/real-stanford/diffusion_policy). The policy conditions on the response representation and five observations sampled from the last two seconds. It predicts 64 future bimanual targets in the current goal frame at 10 Hz. During execution the controller uses a short portion of a prediction, observes the result and replans. The policy receives neither a task ID nor a reference hand trajectory at inference.

| Stage | Cumulative steps | Training signal |
| --- | ---: | --- |
| Response pretraining | 1,200, separate model | Motion, contact and cross-design response similarity |
| Shared policy | 6,000 | Demonstration actions and response features |
| Harder comparisons | 12,000 | Similar poses with different responses |
| Correction distillation | 100,000 | Demonstrations plus 16 verified recovery clips |

The first policy stage starts from scratch with the pretrained response encoder. Each later stage resumes the previous policy checkpoint.

## 3. Install, download and reproduce

| Choose a workflow | Download | What you get |
| --- | ---: | --- |
| [Run the demo](#run-a-closed-loop-demo) | 234 MB | Scene assets and the 25k policy |
| [Train from scratch](#train-from-the-released-data) | 97.2 GB | Demonstrations, response probes, correction clips and scene assets |
| [Compare checkpoints](#compare-checkpoints) | 692 MB | Scene assets and the 14k, 25k and 90k policies |

**Requirements** · Linux x86-64, Python 3.11, Git, Bash and an NVIDIA driver compatible with the CUDA 12.1 PyTorch wheel. We tested on an A100 with 40 GB of memory. Headless rendering requires EGL and FFmpeg. The examples use GPU 0. Only load checkpoints from sources you trust.

### Install

For a private checkout, authenticate Git with a GitHub account that has repository access before cloning. On Ubuntu, install the system tools if needed. If [uv](https://docs.astral.sh/uv/) is already on your PATH, skip the three lines that create and activate the installer environment.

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

If the dataset is private, sign in once with a Hugging Face account that has read access before using any download profile.

```bash
.venv-learn/bin/hf auth login
```

### Run a closed-loop demo

Run these commands from the repository root. The demo uses the released checkpoint and scenes, so you can skip the training dataset.

```bash
unset FOLD_RUN_DIR
P=.venv-learn/bin/python
$P scripts/download_release.py --profile demo
$P scripts/compare_fold_response_100k.py --gpus 0 --steps 25000 --works yacht
CASE=outputs/fold_response_100k/comparison/evaluation/25000/standard/yacht_nominal
cat "$CASE/result.json"
CUDA_VISIBLE_DEVICES=0 $P scripts/render_policy_artifacts.py "$CASE/rollout" --fps 10
```

For the yacht, check for `"complete": true`, `"failure": null` and `"operations": 4` in `result.json`. Open `rollout/final_top.png` and `rollout/replay.mp4` to inspect the outcome. To run the held-out heart, replace `--works yacht` with `--works heart` and use `heart_nominal` in the output path.

### Train from the released data

The downloader pins [a verified Hugging Face revision](https://huggingface.co/datasets/syt2004/FoldResponse/tree/4696817489ed8f0dab0bd9fe76566daa4802539a). The training profile includes the response probes and correction clips as well as the demonstrations. The HDF5 files alone are insufficient to reproduce all stages.

Allow about 97.2 GB for the training files, 7.8 GB for the rebuilt cache, and additional space for environments and checkpoints. Budget at least 125 GB of free space for a full run. The download script checks each file against [the SHA-256 manifest](deploy/files.json). Run it again to resume. The HDF5 index has relative links to the episode files, so keep the directory layout intact.

```bash
export CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export FOLD_RUN_DIR=outputs/repro_01
P=.venv-learn/bin/python
$P scripts/download_release.py --profile train
$P scripts/prepare_diffusion_cache.py --config configs/fold_response_v1.json
$P scripts/train_response_world.py --data outputs/fold_response_v1/world_branches --out "$FOLD_RUN_DIR/world" --steps 1200
$P scripts/train_fold_response_100k.py
```

Successful preprocessing reports 69 episodes across 23 designs. The response results are in `$FOLD_RUN_DIR/world/best.json`. The shared policy saves `policy/latest.pt`, selected checkpoints and `policy/best.json`. To resume interrupted policy training, keep the same run directory and run `.venv-learn/bin/python scripts/train_fold_response_100k.py --resume`.

### Compare checkpoints

To evaluate **your own completed 100k run**, keep `FOLD_RUN_DIR` set to your training directory and run the last line below. To evaluate **the released checkpoints**, run the entire block.

```bash
unset FOLD_RUN_DIR
P=.venv-learn/bin/python
$P scripts/download_release.py --profile comparison
$P scripts/compare_fold_response_100k.py --gpus 0 --steps 14000 25000 90000 --works yacht heart
```

Omit `--works` for the 13-design comparison. The evaluator skips cases with an existing result, including failed attempts. To rerun a case, move its entire case directory outside the comparison folder first. Choose a fresh run directory for independent training. Use `--profile all` to download all five policy checkpoints, training data and scene assets. The 4k checkpoint was selected by the offline composite score, the 14k checkpoint by the correction-stage score, and the 90k checkpoint by wrist error. These selections do not rank physical task success.

---

**Acknowledgments**

Tutorial geometry was adapted from [mayaweiz/PurelandFold](https://huggingface.co/datasets/mayaweiz/PurelandFold) under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The scene bundle includes Sharpa's hand model notices. The vendored Diffusion Policy components retain their [MIT license](third_party/diffusion_policy/LICENSE). We use [libuipc](https://github.com/spiriMirror/libuipc) for the physical demonstrations and [Newton](https://github.com/newton-physics/newton) for rendering. Badges by [Shields.io](https://shields.io/).
