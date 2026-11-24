# Track B — historical reproduction

* `upstream/` (git-ignored): `behavior-1k-solution` @ `ca556f74`, with submodules BEHAVIOR-1K @ `684a8305` and openpi (wensi-ai fork) @ `01177e02`. Re-create it with `make freeze`.
* `verification/setup_remote_audit.md`: why `setup_remote.sh` must not run on this host, and the container plan.
* `commands/`: one script per historical command, each with a provenance header. **None has been executed yet.**
* `manifests/`: pinned dependency facts.

Rules: never `git submodule update --remote`. Never edit `upstream/`. Patches go in `patches/` with a reason.
Never write "works" for a command until it has run successfully.
