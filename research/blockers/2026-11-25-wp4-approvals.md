# Blocker: Work Package 4 needs user approval (2026-11-25)

**Not a failure.** These gates are by design. Independent work (WP2/WP3, CPU-only) can proceed meanwhile.

| # | Decision needed | Size / cost | Why | Evidence |
|---|---|---|---|---|
| 1 | Download **one** checkpoint | **12.646 GB** (> 5 GB gate). Suggest checkpoint_4 (popcorn only) or checkpoint_2 (radio + 15 others) | Gate E | `models/manifests/behavior_submission_89545bc1.json` |
| 2 | Historical JAX env (Python 3.11, jax[cuda12]==0.5.3, openpi fork) | several GB of CUDA wheels (exact size TBD by dry-run) | Gate D | `historical/manifests/pins.yaml` |
| 3 | Simulator env (Python 3.10, Isaac Sim 4.5.0, OmniGibson) plus BEHAVIOR assets | large; Isaac wheels + scene assets (size TBD, will measure before downloading) | Gate D/F | C-SIM-001, C-SIM-002 |
| 4 | Container tooling: Docker + NVIDIA container toolkit are **absent** | system-level install → requires explicit approval, or choose uv/conda envs instead | Setup safety | `reports/hardware_profile.md` |
| 5 | Host oddity (informational): `/lib/x86_64-linux-gnu/libcuda.so.1 → libcuda.so.580.178.04` (native Linux driver lib) coexists with the WSL shim `/usr/lib/wsl/lib/libcuda.so` | none (read-only observation) | May matter for JAX/Isaac CUDA loading under WSL2 | doctor output |

No sudo, no global config change, no download above 5 GB has been performed.

## Attempts so far
1. Read-only inspection of `setup_remote.sh` → audit, not executed.
2. HF metadata queries (no weights downloaded).
3. `norm_stats.json` (18 MB) downloaded and sha256-recorded.
