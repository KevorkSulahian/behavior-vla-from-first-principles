"""Reproducible experiment runs: experiments/results/<run_id>/ with the files required by the brief.

    with Run("exp017_beta_sweep", config={...}, seeds={...}) as run:
        ...
        run.metric("mse", 0.1); run.artifact(path)
"""

from __future__ import annotations

import contextlib
import io
import json
import platform
import random
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]


def _git(path: Path) -> str | None:
    try:
        return subprocess.check_output(["git", "-C", str(path), "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        return None


def seed_everything(seed: int) -> dict:
    random.seed(seed); np.random.seed(seed)
    out = {"python": seed, "numpy": seed}
    try:
        import torch
        torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
        out["torch"] = seed
    except ImportError:
        pass
    return out


def hardware() -> dict:
    hw = {"platform": platform.platform(), "python": sys.version.split()[0], "cpu_count": __import__("os").cpu_count()}
    try:
        import torch
        hw["torch"] = torch.__version__
        hw["cuda"] = torch.cuda.is_available()
        if torch.cuda.is_available():
            hw["gpu"] = torch.cuda.get_device_name(0)
            hw["vram_total_mib"] = torch.cuda.get_device_properties(0).total_memory // 2**20
    except ImportError:
        pass
    return hw


class Run:
    def __init__(self, name: str, config: dict, seed: int = 0, notes: str = ""):
        ts = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
        self.dir = ROOT / "experiments" / "results" / f"{name}_{ts}"
        self.config, self.seed, self.notes = config, seed, notes
        self.metrics, self.timings, self.artifacts = {}, {}, []

    def __enter__(self):
        self.dir.mkdir(parents=True, exist_ok=True)
        self.seeds = seed_everything(self.seed)
        self._out, self._err = io.StringIO(), io.StringIO()
        self._redir = contextlib.ExitStack()
        self._redir.enter_context(_Tee(sys.stdout, self._out, "stdout"))
        self._redir.enter_context(_Tee(sys.stderr, self._err, "stderr"))
        self._t0 = time.perf_counter()
        return self

    def metric(self, k, v):
        self.metrics[k] = v

    def timing(self, k, v):
        self.timings[k] = v

    def artifact(self, path, description=""):
        self.artifacts.append({"path": str(Path(path).resolve().relative_to(ROOT)), "description": description})

    def __exit__(self, exc_type, exc, tb):
        self.timings["total_s"] = time.perf_counter() - self._t0
        self._redir.close()
        up = ROOT / "historical/upstream/behavior-1k-solution"
        w = lambda n, o: (self.dir / n).write_text(o if isinstance(o, str) else json.dumps(o, indent=2, default=float))  # noqa: E731
        w("config.yaml", yaml.safe_dump(self.config, sort_keys=False))
        w("environment.txt", subprocess.run([sys.executable, "-m", "pip", "freeze"], capture_output=True, text=True).stdout
          or subprocess.run(["uv", "pip", "freeze"], capture_output=True, text=True, cwd=ROOT).stdout)
        w("git_commits.json", {"course": _git(ROOT), "solution": _git(up), "behavior_1k": _git(up / "BEHAVIOR-1K"), "openpi": _git(up / "openpi")})
        w("hardware.json", hardware())
        w("seeds.json", self.seeds)
        w("stdout.log", self._out.getvalue()); w("stderr.log", self._err.getvalue())
        w("metrics.json", self.metrics); w("timings.json", self.timings)
        w("artifacts_manifest.json", self.artifacts)
        w("notes.md", self.notes + (f"\n\nFAILED: {exc_type.__name__}: {exc}\n" if exc_type else ""))
        print(f"run saved -> {self.dir.relative_to(ROOT)}")
        return False


class _Tee(contextlib.AbstractContextManager):
    def __init__(self, stream, buf, which):
        self.stream, self.buf, self.which = stream, buf, which

    def write(self, s):
        self.stream.write(s); self.buf.write(s)

    def flush(self):
        self.stream.flush()

    def __enter__(self):
        setattr(sys, self.which, self)
        return self

    def __exit__(self, *a):
        setattr(sys, self.which, self.stream)
        return False
