#!/usr/bin/env bash
# cp_contract_check.sh - the CenterPoint node against the REAL TT server: the chip-window contract check of the node author (Phase 3).
#
# Two steps, in this order, against a server that the CALLER started (this script starts and stops nothing and takes no chip lock):
#   1. cp_contract_check.py (host, stdlib only, loopback http://127.0.0.1:20000): the wire contract of the node's request writer (C1 to C6: health, info,
#      stream mode equals the pre-densified result of the PandaSet 2-sweep cloud, the node's params accepted, reset and single sweep, the 400/422 answers).
#      Run it BEFORE anything else talks to the freshly started server: it reports the first-request cost.
#   2. cp_node_plumbing.sh --server <in-network URL>: the patched node (backend tt, --no-gpu container, make_tt_cp_param.py parameter file) fed by the PandaSet
#      bag, against the real server: DetectedObjects at the input stamps, the rate, the tt debug topics, the diagnostics. Needs the server container on the ttaw
#      network (ttserve.sh start centerpoint <profile> --attach-net ttaw).
#
# CHIP WINDOW (the lead stops the Diffusion Planner server and the owner's RViz container first; nothing here does):
#   source scripts/env.sh
#   scripts/tt/ttserve.sh start centerpoint base --wait 600 --attach-net ttaw
#   scripts/autoware/cp_contract_check.sh --profile base            # about 2 minutes; output in $TTAW_HOME/logs/p3_cpnode/<UTC>_contract_base/
#   scripts/tt/ttserve.sh stop centerpoint base                     # tiny: stop, then start centerpoint tiny ... and --profile tiny
#
# USAGE   cp_contract_check.sh [--profile base|tiny] [--url http://127.0.0.1:20000] [--bag DIR] [--no-node] [--timeout-ms N] [--out DIR]
#   --url      the server as seen from the HOST (step 1); step 2 uses http://tt-model-centerpoint-p150-<profile>:20000 on the ttaw network
#   --no-node  step 1 only        --bag  input bag of step 2 (default $TTAW_HOME/data/bags/pandaset_019)
# Exit 0 = both steps passed (warnings allowed), 1 = a check failed, 2 = usage / server not reachable / server not on the ttaw network.
set -euo pipefail

SD="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=../env.sh
source "$SD/../env.sh"
PROFILE=base; URL=http://127.0.0.1:20000; BAG="$TTAW_HOME/data/bags/pandaset_019"; NODE=1; TMO=""; OUT=""
die() { echo "cp_contract_check.sh: $*" >&2; exit 2; }
while [ $# -gt 0 ]; do
  case "$1" in
    --profile) PROFILE="${2:?}"; shift 2 ;;
    --url) URL="${2:?}"; shift 2 ;;
    --bag) BAG="${2:?}"; shift 2 ;;
    --no-node) NODE=0; shift ;;
    --timeout-ms) TMO="${2:?}"; shift 2 ;;
    --out) OUT="${2:?}"; shift 2 ;;
    -h|--help) sed -n '2,/^set -euo/p' "${BASH_SOURCE[0]}" | sed '$d' | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) die "unknown argument '$1' (see --help)" ;;
  esac
done
case "$PROFILE" in base|tiny) ;; *) die "--profile base|tiny" ;; esac
[ -n "$OUT" ] || OUT="$TTAW_HOME/logs/p3_cpnode/$(date -u +%Y%m%dT%H%M%SZ)_contract_$PROFILE"
mkdir -p "$OUT"

echo "== step 1: wire contract against $URL (profile $PROFILE)"
rc1=0
python3 "$SD/cp_contract_check.py" --url "$URL" --profile "$PROFILE" --out "$OUT/contract.json" 2>&1 | tee "$OUT/contract.log" || rc1=${PIPESTATUS[0]}
[ "$rc1" != 2 ] || die "the server at $URL is not reachable (ttserve.sh status centerpoint $PROFILE)"
[ "$NODE" = 1 ] || exit "$rc1"

CONT="tt-model-centerpoint-p150-$PROFILE"
nets="$(docker inspect -f '{{range $k, $v := .NetworkSettings.Networks}}{{$k}} {{end}}' "$CONT" 2>/dev/null || true)"
[[ " $nets" == *" ttaw "* ]] || die "$CONT is not on the docker network ttaw (restart it with --attach-net ttaw, or: docker network connect ttaw $CONT); step 1 result: exit $rc1"
echo "== step 2: the node against the real server, bag $BAG"
rc2=0
ARGS=(--server "http://$CONT:20000" --profile "$PROFILE" --bag "$BAG" --out "$OUT/node" --no-negative-control)
[ -z "$TMO" ] || ARGS+=(--timeout-ms "$TMO")
"$SD/cp_node_plumbing.sh" "${ARGS[@]}" || rc2=$?
echo "== contract check: step 1 exit $rc1, step 2 exit $rc2 (results in $OUT)"
[ "$rc1" = 0 ] && [ "$rc2" = 0 ]
