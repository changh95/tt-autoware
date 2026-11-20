#!/usr/bin/env bash
# scan_pickles.sh - static scan of the PandaSet *.pkl.gz files WITHOUT unpickling them.
#
# PandaSet lidar clouds and annotations are gzipped pickles of pandas DataFrames from a third-party mirror.
# Unpickling arbitrary data executes arbitrary code, so Phase 0 never loads them. This script checks, from the
# opcode stream only, that every file imports nothing but the numpy/pandas array reconstruction functions
# (see ALLOWED in scan_pickles.py).
#
# Usage:
#   scripts/data/scan_pickles.sh                 # scan $TTAW_DATA/pandaset, write the report next to the data
#   scripts/data/scan_pickles.sh /path/to/dataset  # scan another dataset directory (<dir>/<seq>/...)
#   scripts/data/scan_pickles.sh --selftest      # only run the negative controls (hand-made malicious opcodes)
#   scripts/data/scan_pickles.sh -v              # one line per file
#
# Environment (TTAW_HOME / TTAW_DATA come from scripts/env.sh):
#   SCAN_VENV     isolated venv holding the scanners        (default $TTAW_HOME/venv/scan)
#   SCAN_PYTHON   interpreter for a NEW venv, uv syntax      (default 3.12)
#   SCAN_REPORT   JSON report path   (default <dataset>.provenance/pickle-scan.json)
#
# Idempotent: the venv is created once and picklescan/fickling are (re)installed only if the pinned versions are
# missing. The negative controls always run first; a failing selftest aborts before any verdict is printed.
# Exit status 0 = CLEAN (all three scanner views agree, nothing outside the allowlist), 1 = FLAGGED, 2 = usage.
# No sudo. Nothing is installed outside $SCAN_VENV. Pickles are never loaded.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1091
. "$SCRIPT_DIR/../env.sh"

PICKLESCAN_VERSION="1.0.5"
FICKLING_VERSION="0.1.13"
VENV="${SCAN_VENV:-$TTAW_HOME/venv/scan}"
PY="$VENV/bin/python"

log() { printf '[scan_pickles] %s\n' "$*"; }
die() { printf '[scan_pickles] ERROR: %s\n' "$*" >&2; exit 1; }

SELFTEST_ONLY=0
VERBOSE=()
ROOT=""
for arg in "$@"; do
  case "$arg" in
    --selftest) SELFTEST_ONLY=1 ;;
    -v|--verbose) VERBOSE=(-v) ;;
    -h|--help) sed -n '2,/^set -euo/p' "${BASH_SOURCE[0]}" | sed '$d' | sed 's/^# \{0,1\}//'; exit 0 ;;
    -*) echo "unknown option: $arg" >&2; exit 2 ;;
    *) [ -z "$ROOT" ] || { echo "only one dataset directory allowed" >&2; exit 2; }; ROOT="$arg" ;;
  esac
done
ROOT="${ROOT:-${TTAW_DATA:?TTAW_DATA is not set (source scripts/env.sh)}/pandaset}"

# ---- isolated venv with pinned scanners ------------------------------------------------------------------
have_pinned() {
  [ -x "$PY" ] && "$PY" -I - "$PICKLESCAN_VERSION" "$FICKLING_VERSION" <<'EOF' >/dev/null 2>&1
import sys
from importlib.metadata import version
sys.exit(0 if (version("picklescan"), version("fickling")) == (sys.argv[1], sys.argv[2]) else 1)
EOF
}

if ! have_pinned; then
  UV="$(command -v uv || true)"
  [ -n "$UV" ] || UV="$HOME/.local/bin/uv"
  if [ -x "$UV" ]; then
    [ -x "$PY" ] || { log "creating venv $VENV"; "$UV" venv "$VENV" --python "${SCAN_PYTHON:-3.12}" >/dev/null; }
    log "installing picklescan==$PICKLESCAN_VERSION fickling==$FICKLING_VERSION into $VENV"
    "$UV" pip install --quiet --python "$PY" "picklescan==$PICKLESCAN_VERSION" "fickling==$FICKLING_VERSION"
  else
    [ -x "$PY" ] || { log "creating venv $VENV (no uv found, using python3 -m venv)"; python3 -m venv "$VENV"; }
    "$PY" -m pip install --quiet "picklescan==$PICKLESCAN_VERSION" "fickling==$FICKLING_VERSION"
  fi
  have_pinned || die "pinned scanners are not importable in $VENV"
fi

# ---- negative controls first, then the real scan ---------------------------------------------------------
log "negative controls (hand-made malicious opcode streams must all be flagged)"
"$PY" -I "$SCRIPT_DIR/scan_pickles.py" --selftest || die "selftest failed: the scanner cannot be trusted"
[ "$SELFTEST_ONLY" = 1 ] && exit 0

[ -d "$ROOT" ] || die "dataset directory not found: $ROOT (run pandaset_extract.py first)"
REPORT="${SCAN_REPORT:-${ROOT%/}.provenance/pickle-scan.json}"
log "scanning $ROOT"
set +e
"$PY" -I "$SCRIPT_DIR/scan_pickles.py" --root "$ROOT" --report "$REPORT" ${VERBOSE[@]+"${VERBOSE[@]}"}
rc=$?
set -e
exit "$rc"
