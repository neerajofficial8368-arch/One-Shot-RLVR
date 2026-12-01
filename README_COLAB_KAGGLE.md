# Running One-Shot-RLVR on Colab, Kaggle, and macOS

## Short answer

The original training launcher is an 8-GPU Linux/CUDA experiment. It cannot run
unchanged on macOS, Apple Silicon, or a CPU-only runtime. Standard hosted Colab
and Kaggle notebooks do not provide eight GPUs, so they cannot reproduce the paper
run unchanged either.

You can still use a compatible cloud GPU for a reduced one-GPU smoke test. That
test changes the batch size, response length, number of sampled responses, tensor
parallelism, and number of training steps. Its result is not comparable to the
original 8-GPU experiment.

The project launcher is [scripts/train/training_1.5b_pi1_r128.sh](scripts/train/training_1.5b_pi1_r128.sh).
It uses vLLM, FlashAttention, and `trainer.n_gpus_per_node=8`.

Do not run the CUDA installation commands below in the Mac environment. The
commands are for a fresh Linux NVIDIA runtime only.

## Which platform should I use?

| Platform                        | Recommended use                                            | Important limitation                                            |
| ------------------------------- | ---------------------------------------------------------- | --------------------------------------------------------------- |
| macOS / Apple Silicon           | Evaluation and data preparation only                       | This CUDA/vLLM training path is not supported                   |
| Colab hosted L4 or A100         | Experimental one-GPU smoke test                            | It is not the original 8-GPU experiment                         |
| Colab hosted T4                 | Data preparation or evaluation                             | The default FlashAttention build targets newer GPUs             |
| Colab connected to a GCP VM     | Exact reproduction, if the VM has 8 compatible NVIDIA GPUs | The VM is billed separately by Google Cloud                     |
| Kaggle GPU notebook             | Data preparation or evaluation                             | Standard P100/T4 sessions are not the supported training target |
| Linux server with 8 NVIDIA GPUs | Exact reproduction                                         | Recommended for the original launcher                           |

vLLM 0.6.3 requires Linux, Python 3.8--3.12, and an NVIDIA GPU with compute
capability 7.0 or newer. This repository also imports FlashAttention in the
training workers; the default FlashAttention CUDA path is intended for Ampere,
Ada, or Hopper GPUs. Prefer an L4, A100, or H100.

## macOS-compatible smoke test

The original RLVR training launcher cannot run on macOS because it requires
CUDA, vLLM, and FlashAttention. To verify the repository on an Apple Silicon
Mac, activate a Python environment containing PyTorch, Transformers, pandas,
and pyarrow, then run:

```bash
conda create -y -n rlvr_mac python=3.11
conda activate rlvr_mac
python -m pip install torch==2.6.0 transformers pandas pyarrow
export HF_HUB_DISABLE_XET=1
python scripts/macos_smoke_test.py
```

This loads one bundled `pi1_r128` example, generates one response with
`Qwen/Qwen2.5-Math-1.5B` using Apple MPS or CPU, and runs the repository's
standalone math reward checker. It is an inference/reward smoke test only; it
is not RLVR training and is not comparable to the eight-GPU experiment.

Official resource references:

- [Colab FAQ](https://research.google.com/colaboratory/faq.html)
- [Colab GCP Marketplace runtime](https://research.google.com/colaboratory/marketplace.html)
- [Kaggle notebook environment](https://www.kaggle.com/docs/notebooks)
- [vLLM 0.6.3 installation requirements](https://docs.vllm.ai/en/v0.6.3/getting_started/installation.html)
- [FlashAttention GPU support](https://github.com/Dao-AILab/flash-attention#nvidia-cuda-support)

## Google Colab setup

In Colab, select **Runtime > Change runtime type > L4 or A100 GPU** if one is
available. A standard T4 is not the supported target for the default
FlashAttention build used by this repository.

### 1. Clone the project

Run this in a new Colab notebook:

```Shell
!nvidia-smi
!git clone https://github.com/ypwang61/One-Shot-RLVR.git /content/One-Shot-RLVR
%cd /content/One-Shot-RLVR
```

Check the runtime before installing:

```python
!python --version
!python -c "import torch; print('torch:', torch.__version__); print('cuda:', torch.cuda.is_available()); print('gpus:', torch.cuda.device_count()); print('gpu:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none'); print('capability:', torch.cuda.get_device_capability(0) if torch.cuda.is_available() else 'none')"
```

Use a fresh runtime if Python is newer than 3.12, the platform is not Linux
x86_64, CUDA is unavailable, the GPU capability is below 8.0, or the runtime
does not provide an L4/A100/H100-class GPU.

### 2. Install the training environment

Run these cells in order. Installing in a fresh runtime avoids conflicts with
Colab's preinstalled packages.

```Shell
!python -m pip install -U pip setuptools wheel ninja
!python -m pip install torch==2.4.0 torchvision==0.19.0 torchaudio==2.4.0 --index-url https://download.pytorch.org/whl/cu121
!python -m pip install -r requirements_train.txt
!python -m pip install --no-deps -e .
```

FlashAttention may compile locally. Limit its parallel build jobs so the runtime
does not run out of system RAM:

```Shell
!MAX_JOBS=2 python -m pip install flash-attn --no-build-isolation
```

Verify the important imports:

```python
!python -c "import torch, ray, vllm, flash_attn, verl; print('CUDA:', torch.cuda.is_available()); print('GPU count:', torch.cuda.device_count()); print('imports: OK')"
```

If this import check fails, save the complete error before trying another install.
Most vLLM errors at this point mean that the runtime has an unsupported Python,
GPU, CUDA, or preinstalled package combination.

## Kaggle setup

In the Kaggle notebook settings, enable **Internet** and choose **Accelerator >
GPU**. Kaggle's standard P100/T4 options are not enough for the original 8-GPU
run and are not the supported target for the default FlashAttention build.

### 1. Clone the project

```Python
!nvidia-smi
!git clone https://github.com/ypwang61/One-Shot-RLVR.git /kaggle/working/One-Shot-RLVR
%cd /kaggle/working/One-Shot-RLVR
```

Check Python and the GPU:

```python
!python --version
!python -c "import torch; print('torch:', torch.__version__); print('cuda:', torch.cuda.is_available()); print('gpus:', torch.cuda.device_count()); print('gpu:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none'); print('capability:', torch.cuda.get_device_capability(0) if torch.cuda.is_available() else 'none')"
```

If Kaggle reports Python 3.13, the pinned vLLM 0.6.3 wheel is not the right
choice for that runtime. Use a Python 3.10--3.12 Linux runtime instead. If the
GPU is a P100 or T4, stop after the diagnostic step and use Kaggle for data or
evaluation only.

For a compatible Kaggle runtime, the installation is the same as Colab:

```python
!python -m pip install -U pip setuptools wheel ninja
!python -m pip install torch==2.4.0 torchvision==0.19.0 torchaudio==2.4.0 --index-url https://download.pytorch.org/whl/cu121
!python -m pip install -r requirements_train.txt
!python -m pip install --no-deps -e .
!MAX_JOBS=2 python -m pip install flash-attn --no-build-isolation
```

The free P100 option should not be treated as a supported vLLM target because
vLLM 0.6.3 requires compute capability 7.0 or newer. A T4 can satisfy vLLM's
compute-capability requirement, but the project's FlashAttention dependency may
still require a different attention build. Prefer an Ampere-or-newer GPU.

## One-GPU smoke test

The repository includes a separate reduced launcher at
[scripts/train/training_1.5b_pi1_r128_cloud_1gpu.sh](scripts/train/training_1.5b_pi1_r128_cloud_1gpu.sh).
It does not modify the original 8-GPU training script.

Use the first `REPO_DIR` line in Colab and the second one in Kaggle:

```python
%%bash
set -euo pipefail

REPO_DIR=/content/One-Shot-RLVR
# REPO_DIR=/kaggle/working/One-Shot-RLVR
cd "$REPO_DIR"

export CHECKPOINTS_DIR="$REPO_DIR/checkpoints"
export WANDB_MODE=offline
export PYTHON_BIN=python
mkdir -p "$CHECKPOINTS_DIR"

bash scripts/train/training_1.5b_pi1_r128_cloud_1gpu.sh
```

This is a smoke test only. It uses exactly one training step, one sampled response, a
shorter response limit, and one GPU. It cannot reproduce the reported results.

### If vLLM fails on the cloud GPU

Try the slower Hugging Face rollout path. This is another modified smoke test:

```python
%%bash
set -euo pipefail

REPO_DIR=/content/One-Shot-RLVR
# REPO_DIR=/kaggle/working/One-Shot-RLVR
cd "$REPO_DIR"

export CHECKPOINTS_DIR="$REPO_DIR/checkpoints"
export WANDB_MODE=offline
export ROLLOUT_NAME=hf
export PYTHON_BIN=python

bash scripts/train/training_1.5b_pi1_r128_cloud_1gpu.sh
```

The Hugging Face fallback is slower and still requires a CUDA Linux runtime for
the FSDP workers.

## Exact original training run

Run the original launcher only when the runtime reports eight compatible GPUs:

```bash
cd /path/to/One-Shot-RLVR

export CHECKPOINTS_DIR="$PWD/checkpoints"
mkdir -p "$CHECKPOINTS_DIR"

nvidia-smi -L
test "$(nvidia-smi -L | wc -l)" -ge 8

conda activate rlvr_train
bash scripts/train/training_1.5b_pi1_r128.sh
```

Standard hosted Colab and Kaggle notebooks should not be used for this exact
command. To use Colab for the exact experiment, connect Colab to an 8-GPU GCP
VM or another Linux machine with compatible NVIDIA GPUs. Do not run `conda activate rlvr_train` in a hosted notebook unless you created that environment;
the notebook examples use the active `python` interpreter directly.

## Checkpoints and W&B

The cloud smoke test writes checkpoints below:

```text
/content/One-Shot-RLVR/checkpoints/                         # Colab
/kaggle/working/One-Shot-RLVR/checkpoints/                   # Kaggle
```

Kaggle saves notebook output under `/kaggle/working`; keep an eye on its output
limit. Colab's local runtime storage is temporary, so copy important checkpoints
to Google Drive after the run rather than training directly on Drive.

To use W&B instead of offline logging:

```bash
export WANDB_API_KEY=your_key_here
export WANDB_MODE=online
```

Do not commit the API key to the repository or notebook output.

## Common errors

### `No module named verl`

Run from the repository root and install the local package after the pinned
requirements. `--no-deps` prevents pip from replacing the pinned vLLM stack:

```bash
cd /path/to/One-Shot-RLVR
python -m pip install --no-deps -e .
```

### `No matching distribution found for vllm==0.6.3`

Check Python and the platform:

```bash
python --version
python -c "import platform; print(platform.system(), platform.machine())"
```

Use Linux x86_64 with Python 3.10, 3.11, or 3.12 and an Ampere-or-newer GPU.
Do not install this vLLM version in the macOS environment used for local
development.

### `CUDA is not available`, `NCCL error`, or `No CUDA GPUs are available`

The notebook is not connected to an NVIDIA GPU, or the selected GPU runtime was
lost. Restart the runtime and confirm:

```bash
nvidia-smi
python -c "import torch; print(torch.cuda.is_available()); print(torch.cuda.device_count())"
```

### `CUDA out of memory`

Use the one-GPU smoke-test overrides above, lower `data.max_response_length`, or
switch the temporary launcher to `rollout.name=hf`. Do not interpret that result
as the original experiment.

## Error report

If a command still fails, paste the first complete error block together with:

```bash
python --version
python -c "import sys, platform; print(sys.executable); print(platform.platform())"
nvidia-smi -L
python -m pip show torch vllm flash-attn verl
```

The first error and this diagnostic output are needed to distinguish an
unsupported Mac/Python/GPU runtime from a package conflict or a project error.
