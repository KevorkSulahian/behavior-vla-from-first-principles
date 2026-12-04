#!/usr/bin/env bash
# Rebuild the GeCO hackathon Space (submissions/geco-space) and the agent-trace dataset (submissions/geco-trace)
# from the repo: code snapshot, results, logs, standalone report page, scrubbed of personal data.
#   bash submissions/build_geco_space.sh
# Needs: .venv (book deps), quarto, submissions/scrub_terms.txt (private terms, not committed).
set -euo pipefail
cd "$(dirname "$0")/.."
S=submissions/geco-space
P=experiments/results/phase2
RUNS="G0_20261130T222645Z G1_20261130T222906Z G2_20261201T214434Z G0_s2000_20261202T122643Z G2_s2000_20261202T122643Z"
# the retrains with Goal-only normalisation statistics, once their evaluations exist
for r in "$P"/G0n_2* "$P"/G2n_2*; do
  [ -f "$r/eval_libero_spatial/ood_scores.json" ] && RUNS="$RUNS $(basename "$r")"
done
QUARTO=$(command -v quarto || echo "$HOME/.local/bin/quarto")

# code: the full experiment package plus the metrics module (README.md and run_geco.sh are kept)
rm -rf "$S/code/experiments" "$S/code/src" "$S/results" "$S/logs"
mkdir -p "$S/code/experiments" "$S/code/src/behavior_course/metrics" "$S/results" "$S/logs/smoke"
rsync -a --exclude __pycache__ experiments/lerobot "$S/code/experiments/"
cp src/behavior_course/__init__.py "$S/code/src/behavior_course/"
cp src/behavior_course/metrics/__init__.py src/behavior_course/metrics/geco.py "$S/code/src/behavior_course/metrics/"

# results and logs (every run, including smoke runs and the retried evaluations)
for r in $RUNS; do
  mkdir -p "$S/results/$r" "$S/logs/$r"
  cp "$P/$r/run.json" "$S/results/$r/"
  for j in "$P/$r"/geco_diagnose*.json; do [ -f "$j" ] && cp "$j" "$S/results/$r/"; done
  for d in "$P/$r"/eval_*/; do
    n=$(basename "$d"); mkdir -p "$S/results/$r/$n"
    cp "$d"/eval_info.json "$d"/ood_scores.json "$d"/task_descriptions.json "$S/results/$r/$n/" 2>/dev/null || true
  done
  cp "$P/$r"/*.log "$S/logs/$r/"
done
for d in "$P"/G0_smoke_* "$P"/G1_smoke_* "$P"/G2_smoke_*; do
  mkdir -p "$S/logs/smoke/$(basename "$d")"; cp "$d"/*.log "$d"/run.json "$S/logs/smoke/$(basename "$d")/" 2>/dev/null || true
done
cp "$P/geco_smoke.out" "$S/logs/smoke/" 2>/dev/null || true
for f in geco_kmax_launch.log geco_diag_e.log geco_g2_diag_e.log geco_g2_sweep.log geco_g2_full_launch.log \
         geco_g1_e_launch.log geco_g2_resume.log geco_g1_e_resume.log geco_g2_e_launch.log; do
  cp "$P/$f" "$S/logs/" 2>/dev/null || true
done
.venv/bin/python experiments/lerobot/geco_report.py --g0 "$P/G0_20261130T222645Z" --geco "$P/G1_20261130T222906Z" --geco "$P/G2_20261201T214434Z" \
  $( [ -d "$P/G2_s2000_20261202T122643Z" ] && echo --geco "$P/G2_s2000_20261202T122643Z" ) \
  --json "$S/results/geco_report.json" > /dev/null
# Table 5's filter rows, calibrated (experiments/lerobot/geco_filters.py)
.venv/bin/python experiments/lerobot/geco_filters.py > "$S/logs/geco_filters.out" && cp "$P/geco_filters.json" "$S/results/"

# the independent review (scripts, outputs, logs of the seed-2000 runs)
rm -rf "$S/review" && [ -d research/review-lor-seed2000 ] && cp -r research/review-lor-seed2000 "$S/review"

# standalone report page from the book chapter (book cross-references turned into plain text)
B=$(mktemp -d)
.venv/bin/python - "$B" <<'EOF'
import re, sys
B = sys.argv[1]
s = open("book/chapters/64-geco-reproduction.qmd").read()
s = re.sub(r"flow matching \(@sec-m10\), action chunks \(@sec-m12\),\s*SmolVLA.s VLM \+ action expert \(@sec-m09\),"
           r"\s*and the Phase 2 setup on LIBERO \(@sec-m38\)",
           "flow matching, action chunks, SmolVLA (a VLM plus a flow-matching action expert), and LIBERO", s)
s = s.replace("see @sec-m10", "see the flow-matching chapter of the companion book")
s = re.sub(r"\s*\(@sec-m\d+\)", "", s)
s = re.sub(r"@sec-m\d+", "the companion book", s)
s = re.sub(r"\n\[Download the chapter notebook\]\([^)]*\)\n", "\n", s)
s = re.sub(r"^# [^\n]*\n", "", s, count=1)
head = ('---\ntitle: "Reproduction: Generative Control as Optimization (GeCO), OOD detection on a VLA"\n'
        "format:\n  html:\n    embed-resources: true\n    toc: true\n    include-before-body: nav.html\n"
        "bibliography: references.bib\nexecute:\n  echo: false\n---\n")
open(f"{B}/index.qmd", "w").write(head + s)
EOF
cp book/references.bib "$B/"
.venv/bin/python submissions/book_pages.py --nav-root > "$B/nav.html"
(cd "$B" && GECO_SPACE=1 PATH="$OLDPWD/.venv/bin:$PATH" QUARTO_PYTHON="$OLDPWD/.venv/bin/python" "$QUARTO" render index.qmd --quiet)
cp "$B/index.html" "$S/index.html"
python3 submissions/dedupe_scripts.py "$S/index.html"
# every rollout of the final GeCO policy, browsable (videos copied to media/)
rm -rf "$S/media"
.venv/bin/python submissions/episode_gallery.py "$P/G2_20261201T214434Z" _k10_e "$S"
rm -rf "$B"

# explainer pages from the book (flow matching, two labs, the run reports): learn/*.html, shared assets in learn/lib
rm -rf "$S/learn"
.venv/bin/python submissions/book_pages.py "$S" --no-trace

# the agent trace: GeCO turns only (filter_trace.py), scrubbed, then the readable page; then verify everything
python3 submissions/filter_trace.py submissions/geco-trace/trace.jsonl
python3 submissions/scrub.py "$S" submissions/geco-trace > /dev/null
python3 submissions/trace_viewer.py submissions/geco-trace/trace.jsonl "$S/trace.html"
python3 submissions/scrub.py --check "$S" submissions/geco-trace
du -sh "$S" submissions/geco-trace
