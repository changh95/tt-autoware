#!/usr/bin/env bash
# bevformer_compare.sh - compare BEVFormer detection lists (Phase 3d): compare_bevformer.py (the BEVFormer profile on top of compare_detections.py) in a --no-gpu Autoware container (it needs rosbag2_py to read
# replay bags; a run-file directory of the fp32 CPU reference needs nothing). The BEVFormer twin of bevdet_compare.sh; writes compare.json, compare.md and csv/ to --out.
#
# USAGE   source scripts/env.sh; scripts/autoware/bevformer_compare.sh --out DIR --run LABEL=PATH [--run LABEL=PATH ...] [--pair B:A[:cross|noise|other] ...] [--name NAME] [--dry-run] [-- extra compare args]
#   PATH   a replay output directory (with replay_bag/), a rosbag2 directory, a run-file directory (detections_run.json: ref_bevformer_cpu.py, the fp32 CPU reference) or a directory with a probe recorder's
#          bboxes.jsonl (no metadata.yaml in it)
#   --pair B:A:KIND   B against A, A = the BASELINE (the TensorRT run); KIND cross (the object of the comparison), noise (a same-backend repeat), other. Default: every later run against the first.
#   compare_bevformer.py is called with its profile (bevformer: score = classification[0].probability, frame LIDAR_TOP, band ge0.2, 0.5 m primary), --frame-step 5 --expect-frames 15 (the 2 Hz bags: 16 key
#   frames, the node publishes 15 sets) plus the extra arguments after `--` (for example --topic /my/boxes --dist 0.25,0.5,1,2).
# Exit codes: 0 done, 2 usage, otherwise compare_detections.py's (2 = unreadable run). The container is removed on exit.
set -uo pipefail
SD="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=../env.sh
source "$SD/../env.sh"
OUT=""; NAME="ttaw-p3d-compare"; DRY=0; RUNS=(); PAIRS=(); EXTRA=()
die() { echo "bevformer_compare.sh: $*" >&2; exit 2; }
while [ $# -gt 0 ]; do
  case "$1" in
    --out) OUT="${2:?}"; shift 2 ;;
    --run) RUNS+=("${2:?}"); shift 2 ;;
    --pair) PAIRS+=("${2:?}"); shift 2 ;;
    --name) NAME="${2:?}"; shift 2 ;;
    --dry-run) DRY=1; shift ;;
    -h|--help) sed -n '2,/^set -uo/p' "${BASH_SOURCE[0]}" | sed '$d' | sed 's/^# \{0,1\}//'; exit 0 ;;
    --) shift; EXTRA=("$@"); break ;;
    *) die "unknown argument '$1' (see --help)" ;;
  esac
done
[ -n "$OUT" ] || die "--out DIR is required"
[ "${#RUNS[@]}" -ge 2 ] || die "at least two --run LABEL=PATH"
[[ "$NAME" =~ ^ttaw-[A-Za-z0-9][A-Za-z0-9_.-]*$ ]] && [[ ! "$NAME" =~ ^ttaw-aw- ]] || die "container name '$NAME' must match ^ttaw-... and must not start with ttaw-aw-"
[ ! -e "$OUT" ] || [ -z "$(ls -A "$OUT" 2>/dev/null)" ] || die "--out $OUT exists and is not empty"
mounts=(); cargs=()
for r in "${RUNS[@]}"; do
  [[ "$r" == *=* ]] || die "--run wants LABEL=PATH, got '$r'"
  l="${r%%=*}"; p="${r#*=}"
  [[ "$l" =~ ^[A-Za-z0-9_.-]+$ ]] || die "label '$l' must match [A-Za-z0-9_.-]+"
  [ -d "$p" ] || die "$p is not a directory"
  if [ -f "$p/replay_bag/metadata.yaml" ]; then p="$p/replay_bag"
  elif [ ! -f "$p/metadata.yaml" ] && [ ! -f "$p/detections_run.json" ] && [ ! -f "$p/bboxes.jsonl" ]; then die "$p is no replay output directory (replay_bag/metadata.yaml), bag, run-file directory or recorder directory"; fi
  p="$(readlink -f "$p")"
  mounts+=(-v "$p:/ttaw_cmp/$l:ro"); cargs+=(--run "$l=/ttaw_cmp/$l")
done
for p in "${PAIRS[@]}"; do cargs+=(--pair "$p"); done
mkdir -p "$TTAW_HOME/tmp/p3d/emptyws"
CMD=("$SD/run.sh" --no-gpu --rm --name "$NAME" --ws "$TTAW_HOME/tmp/p3d/emptyws" -e CUDA_VISIBLE_DEVICES= -e ROS_LOG_DIR=/ttaw_out/ros_log -v "$SD:/ttaw_scripts:ro" "${mounts[@]}" -v "$OUT:/ttaw_out" --
     python3 /ttaw_scripts/compare_bevformer.py --frame-step 5 --expect-frames 15 "${cargs[@]}" --json /ttaw_out/compare.json --md /ttaw_out/compare.md --csv /ttaw_out/csv --quiet "${EXTRA[@]}")
if [ "$DRY" = 1 ]; then printf '%q ' "${CMD[@]}"; echo; exit 0; fi
docker inspect "$NAME" >/dev/null 2>&1 && die "container $NAME exists"
mkdir -p "$OUT"; printf '%q ' "${CMD[@]}" >"$OUT/compare_command.txt"; echo >>"$OUT/compare_command.txt"
TTAW_AW_QUIET=1 "${CMD[@]}" </dev/null 2>&1 | tee "$OUT/compare_console.txt"
rc=${PIPESTATUS[0]}
docker rm -f "$NAME" >/dev/null 2>&1 || true
[ "$rc" != 0 ] || echo "[bevformer_compare] wrote $OUT/compare.md and compare.json"
exit "$rc"
