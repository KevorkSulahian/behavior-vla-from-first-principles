"""Re-derive the transcribed constants from the pinned sources (no imports of upstream code)."""
import ast
import re

from behavior_course.robotics import r1pro as R


def test_task_num_stages_matches_pinned(upstream):
    src = (upstream / "src/b1k/models/pi_behavior_config.py").read_text()
    m = re.search(r"TASK_NUM_STAGES = \((.*?)\)\n", src, re.S)
    vals = ast.literal_eval("(" + re.sub(r"#.*", "", m.group(1)) + ")")
    assert tuple(vals) == R.TASK_NUM_STAGES


def test_delta_mask_spec_matches_pinned(upstream):
    src = (upstream / "src/b1k/training/config.py").read_text()
    assert "make_bool_mask(-3, 3, -1, 7, -1, 7, -1)" in src
    assert 'fast_encoded_dims="0:6,7:23"' in src


def test_action_groups_match_pinned(upstream):
    src = (upstream / "BEHAVIOR-1K/OmniGibson/omnigibson/learning/utils/eval_utils.py").read_text()
    block = src[src.index('"R1Pro": OrderedDict', src.index("ACTION_QPOS_INDICES")):]
    block = block[: block.index("}")]
    found = {k: (int(a), int(b)) for k, a, b in re.findall(r'"(\w+)": np\.s_\[(\d+):(\d+)\]', block)}
    assert found == R.ACTION_GROUPS


def test_task_ids_radio_popcorn(upstream):
    src = (upstream / "BEHAVIOR-1K/OmniGibson/omnigibson/learning/utils/eval_utils.py").read_text()
    assert '"turning_on_radio": 0,' in src and '"make_microwave_popcorn": 40,' in src
