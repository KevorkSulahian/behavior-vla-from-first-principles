#!/usr/bin/env bash
# ============================================================================
# DERIVED FROM : behavior-1k-solution README / scripts/serve_b1k.py (setup_remote.sh echo, L99-L102)
# COMMIT       : ca556f74a455cef7987a2be4537b5ac85cc56dd7
# SIDE EFFECTS : starts a websocket policy server; loads a ~12.6 GB checkpoint onto the GPU
# REQUIRES     : historical env (WP4), checkpoint_4 downloaded (APPROVAL REQUIRED), VRAM: UNKNOWN (to profile)
# TESTED DATE  : never
# TESTED HW    : -
# OBSERVED     : NOT RUN. Do not describe as working.
# ============================================================================
set -euo pipefail
echo "Blocked: WP4 approval gate (checkpoint download + historical env)." >&2
exit 2
# uv run scripts/serve_b1k.py policy:checkpoint --policy.config pi_behavior_b1k_fast --policy.dir ~/models/checkpoint_4
