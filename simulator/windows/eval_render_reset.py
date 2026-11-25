"""Official BEHAVIOR evaluator + a one-time renderer reset (Windows workaround for C-SIM-006).

WHY: on this Windows host, RTX Real-Time ("RaytracedLighting") sometimes starts in a broken state in which
~25-70% of camera frames lose opaque geometry. Whether a launch is broken is random. Switching the renderer to
PathTracing for a few frames and back to RaytracedLighting clears the broken state in the same process
(render_probe_radio_switch1.log: 69% -> 0%). Switching to PathTracing a SECOND time crashed the GPU, so this
toggles exactly once.

WHAT IT CHANGES: nothing in the evaluator, protocol or render mode. Episodes are still rendered with
RaytracedLighting at OmniGibson's settings. The toggle happens right after the environment is built, before
any episode starts. eval.py is executed unmodified via runpy with the same hydra overrides.

USAGE (Windows, cwd = C:\\b1k\\BEHAVIOR-1K):  python <this file> policy=websocket task.name=... (same args as eval.py)
"""
import runpy
import sys
from pathlib import Path

import omnigibson as og
from omnigibson.envs import env_base

EVAL_PY = Path(og.__file__).parent / "learning" / "eval.py"
_done = {"toggled": False}


def _renderer_reset(n_frames: int = 8):
    import carb
    s = carb.settings.get_settings()
    mode = s.get("/rtx/rendermode")
    s.set_int("/rtx/pathtracing/spp", 1)
    s.set_int("/rtx/pathtracing/totalSpp", 1)
    s.set_int("/rtx/pathtracing/maxBounces", 2)
    s.set_string("/rtx/rendermode", "PathTracing")
    for _ in range(n_frames):
        og.sim.render()
    s.set_string("/rtx/rendermode", mode or "RaytracedLighting")
    for _ in range(n_frames):
        og.sim.render()
    print(f"[eval_render_reset] renderer toggled PathTracing -> {s.get('/rtx/rendermode')} once", flush=True)


_orig_init = env_base.Environment.__init__


def _init(self, *a, **k):
    _orig_init(self, *a, **k)
    if not _done["toggled"]:
        _done["toggled"] = True
        _renderer_reset()


env_base.Environment.__init__ = _init

if __name__ == "__main__":
    sys.argv = [str(EVAL_PY), *sys.argv[1:]]
    runpy.run_path(str(EVAL_PY), run_name="__main__")
