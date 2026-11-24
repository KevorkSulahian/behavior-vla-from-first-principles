# Audit: `setup_remote.sh` @ ca556f74 (sha256 894e9c24…)

**Verdict: do NOT run on this host.** The script assumes a disposable cloud VM. It was inspected as source
and has **not** been executed.

| Line(s) | Action | Scope | Risk on a personal WSL machine | Host-safe translation |
|---|---|---|---|---|
| 11–12 | `PYTHON_VERSION=3.11`, `CUDA_VERSION=12.4` (set, not otherwise used; `uv` takes Python from `requires-python` `>=3.11,<3.12`) | env | none | Use a separate uv env pinned to 3.11 inside `historical/` |
| 17, 21–25 | `sudo apt-get update && install` git-lfs, build-essential, cmake, GL/GLFW/GLEW, xorg-dev, ffmpeg, … | **system** | Modifies system packages | Do it inside a container (`historical/Dockerfile`, WP4), or ask the user to approve the exact list |
| 27 | `git lfs install` | user git config | Adds LFS filters to `~/.gitconfig` | Container only |
| 30–33 | `curl … uv/install.sh \| sh` if uv is missing | user | uv is already installed (0.11.7) → skipped | n/a |
| 37–40 | `git config --global filter.lfs.smudge/process … --skip`, `lfs.fetchinclude ""`, `lfs.fetchexclude "*"` | **GLOBAL git config** | **Silently disables LFS downloads in every repo for this user** | Never on host. Use `GIT_LFS_SKIP_SMUDGE=1` scoped to one command |
| 43–47 | init openpi submodule / clone the wensi-ai fork | repo | none (already cloned at the pin) | Keep the pinned submodule. Never `--remote` |
| 52 | `uv sync --extra dev` (JAX 0.5.3 cuda12, etc.) | project venv | Large download (multi-GB CUDA wheels) | Gate with size estimate (WP4) |
| 66–67 | `uv pip install -e bddl`, `-e OmniGibson[eval]` | project venv | Pulls the Isaac Sim stack (very large) | Gate. Container preferred |
| 72 | `ipykernel install --user --name=b1k` | user Jupyter | Adds a global kernel spec | Acceptable, but use a distinct name |
| 75–76 | `wandb login`, `huggingface-cli login --add-to-git-credential` when env vars are set | **user credentials** | Writes tokens into the git credential store | Never set these env vars when running the script. Use read-only tokens if needed |
| 79–80 | `ldconfig -p`, `ls` libcuda | read-only | none | ok |
| 83–84 | `sudo ln -sf /lib/x86_64-linux-gnu/libcuda.so.1 …/libcuda.so` (two paths) | **system libraries** | **On WSL2 the driver shim is `/usr/lib/wsl/lib/libcuda.so`. On this host `/lib/x86_64-linux-gnu/libcuda.so.1 → libcuda.so.580.178.04` (a native Linux driver lib) ALREADY exists, so the symlink would bind the native lib rather than the WSL shim.** | Not needed on WSL if `/usr/lib/wsl/lib/libcuda.so` exists. Otherwise use `LIBRARY_PATH`/`LD_LIBRARY_PATH` inside the env |
| 87 | `sudo ldconfig` | **system** | Rebuilds the loader cache | Container only |

## Rollback notes (in case someone already ran it)
* Undo the git config: `git config --global --unset filter.lfs.smudge; git config --global --unset filter.lfs.process; git config --global --unset lfs.fetchinclude; git config --global --unset lfs.fetchexclude`, then `git lfs install` to restore the default filters.
* Undo the symlinks: `sudo rm /usr/lib/x86_64-linux-gnu/libcuda.so /lib/x86_64-linux-gnu/libcuda.so` (only if they did not exist before), then `sudo ldconfig`.
* Remove the kernel: `jupyter kernelspec remove b1k`.

## Plan for WP4 (requires approval)
Build `historical/Dockerfile` from `nvidia/cuda:12.4.x-cudnn-devel-ubuntu22.04` and replicate lines 21–25 and 52–67 inside it.
Mount `historical/upstream/behavior-1k-solution` read-only. Run with `--gpus all` (requires Docker plus the NVIDIA
container toolkit, which **is not installed** on this host — see `reports/hardware_profile.md`).
