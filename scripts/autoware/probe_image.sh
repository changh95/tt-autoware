#!/usr/bin/env bash
# probe_image.sh - record the Autoware image facts and prove GPU compute (CUDA + TensorRT) works inside it.
#
# USAGE: scripts/autoware/probe_image.sh [--x11] [--no-gpu]
#   --x11     additionally run the GLX probe and rviz2 against $DISPLAY (reports whether NVIDIA graphics is available)
#   --no-gpu  run the facts part without a GPU (the compute probes will then fail, by design)
# Output: stdout (tee it into ~/ttaw-phase0/logs/ yourself). Nothing is written to the repo or the host except via run.sh's
# standard mounts. Compiles tiny probes from scripts/autoware/probe/ inside a --rm container.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
X11=(); GPU=(); PX=0
for a in "$@"; do
  case "$a" in
    --x11) X11=(--x11); PX=1 ;;
    --no-gpu) GPU=(--no-gpu) ;;
    -h|--help) sed -n '2,/^set -euo/p' "${BASH_SOURCE[0]}" | sed '$d' | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) echo "probe_image.sh: unknown option $a" >&2; exit 1 ;;
  esac
done
exec "$SCRIPT_DIR/run.sh" --name "ttaw-aw-probe-$$" "${GPU[@]}" "${X11[@]}" -v "$SCRIPT_DIR/probe:/probe:ro" -e "TTAW_PROBE_X11=$PX" -- bash /probe/collect_facts.sh
