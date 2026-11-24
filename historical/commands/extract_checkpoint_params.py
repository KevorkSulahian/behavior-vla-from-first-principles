#!/usr/bin/env python
# ============================================================================
# DERIVED FROM : openpi.models.model.restore_params (orbax) as used by policy_config.create_trained_policy
# COMMIT       : ca556f74 / openpi 01177e02
# RUN WITH     : historical/upstream/behavior-1k-solution/.venv/bin/python <this> --ckpt ~/models/checkpoint_4
# SIDE EFFECTS : CPU only (JAX_PLATFORMS=cpu); writes historical/verification/params_<ckpt>.npz + .json
# ============================================================================
"""Extract small, interpretable learned tensors from a released checkpoint:
kv_transform {k,v}_coeffs [18,18], task_embeddings [50,2048], task_stage_embeddings [596,1024],
stage_pred_from_vlm kernel [2048,15]."""

import argparse
import json
import os
import pathlib

os.environ["JAX_PLATFORMS"] = "cpu"
COURSE = pathlib.Path(__file__).resolve().parents[2]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    a = ap.parse_args()
    ck = pathlib.Path(os.path.expanduser(a.ckpt)).resolve()
    import numpy as np
    from openpi.models import model as _model
    params = _model.restore_params(ck / "params", restore_type=np.ndarray)
    flat = {}

    def walk(d, prefix=()):
        for k, v in d.items():
            if isinstance(v, dict):
                walk(v, prefix + (k,))
            else:
                flat["/".join(prefix + (k,))] = v
    walk(params)
    want = {k: v for k, v in flat.items() if any(s in k for s in ("kv_transform", "task_embeddings", "task_stage_embeddings", "stage_pred_from_vlm"))}
    out = COURSE / f"historical/verification/params_{ck.name}"
    np.savez_compressed(str(out) + ".npz", **{k.replace("/", "__"): np.asarray(v, np.float32) for k, v in want.items()})
    summary = {"n_leaves": len(flat), "total_params": int(sum(np.prod(v.shape) for v in flat.values())),
               "extracted": {k: list(v.shape) for k, v in want.items()}}
    kc = next((np.asarray(v, np.float32) for k, v in want.items() if k.endswith("k_coeffs") or "k_coeffs" in k), None)
    if kc is not None:
        summary["k_coeffs_identity_deviation_fro"] = float(np.linalg.norm(kc - np.eye(kc.shape[0])))
        summary["k_coeffs_diag_mean"] = float(np.diag(kc).mean())
        summary["k_coeffs_offdiag_absmax"] = float(np.abs(kc - np.diag(np.diag(kc))).max())
    (pathlib.Path(str(out) + ".json")).write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
