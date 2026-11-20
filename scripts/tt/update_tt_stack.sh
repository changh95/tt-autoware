#!/usr/bin/env bash
# update_tt_stack.sh - update the Tenstorrent host stack with tt-cli ("tt update") on a SHARED chip.
#
# usage: scripts/tt/update_tt_stack.sh [--dry-run] [--yes] [--force]   (extra args go to "tt update")
#
# What "tt update" does (tt-cli 1.2.x, golden v4.0.0, tt-installer 3.6.3; checked with --dry-run on 2026-11-20):
#   - flashes device firmware when the golden bundle is newer (tt-flash; the device is reset),
#   - installs KMD / hugepages tools / SFPI through apt with sudo,
#   - (re)creates the managed venv ~/.tenstorrent-venv with the golden Python and tt-smi / tt-flash,
#   - pulls the TT-Metalium container.
#   It never reboots (tt passes --reboot-option=never) and never downgrades unless --force is given.
#
# What this wrapper adds:
#   - refuses to run while any process has /dev/tenstorrent/0 open or a tt-model container is running;
#   - holds the shared chip flock ($TTAW_CHIP_LOCK) for the whole update, so no other experiment can start on the chip;
#   - records a before/after snapshot (versions, packages, tt-smi -s) in $TTAW_HOME/run/update/<UTC stamp>/;
#   - runs "tt update" with the caller's ORIGINAL PATH / DOCKER_HOST (not the rootless Docker that env.sh adds), so the
#     installer's container step sees the same runtime as on earlier installs.
#
# "tt update" asks for sudo itself (password prompt): run this from a terminal (in Claude Code: "! <command>").
# Env: TT_BIN (tt-cli binary, default $TTAW_HOME/venv/tt-cli/bin/tt)  TT_SMI_BIN (default ~/.tenstorrent-venv/bin/tt-smi)
#      TTAW_UPDATE_LOCK_WAIT (seconds to wait for the chip lock, default 300)
set -euo pipefail
for a in "$@"; do case "$a" in -h|--help) sed -n '2,/^set -euo/p' "${BASH_SOURCE[0]}" | sed '$d' | sed 's/^# \{0,1\}//'; exit 0 ;; esac; done   # help of THIS wrapper, nothing is run

ORIG_PATH="$PATH"
ORIG_DOCKER_HOST="${DOCKER_HOST-}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1091
. "$HERE/../env.sh"

TT_BIN="${TT_BIN:-$TTAW_HOME/venv/tt-cli/bin/tt}"
SMI_BIN="${TT_SMI_BIN:-$HOME/.tenstorrent-venv/bin/tt-smi}"
[ -x "$TT_BIN" ] || { echo "ERROR: tt not found at $TT_BIN (run scripts/tt/install_tt_tooling.sh first)" >&2; exit 2; }

dry=0
for a in "$@"; do [ "$a" = "--dry-run" ] && dry=1; done

stamp="$(date -u +%Y%m%dT%H%M%SZ)"
out="$TTAW_HOME/run/update/$stamp"
mkdir -p "$out"

snapshot() { # $1 = pre|post
  local d="$out/$1"
  mkdir -p "$d"
  {
    echo "date_utc: $(date -u +%FT%TZ)"
    echo "kernel: $(uname -r)"
    modinfo tenstorrent 2>/dev/null | grep -E '^(version|srcversion)' || echo "tenstorrent module: not found"
    echo "--- dpkg"
    dpkg -l 2>/dev/null | awk '/tenstorrent/ || $2 == "sfpi" || $2 == "dkms" {print $1, $2, $3}'
    echo "--- 1G hugepages total / free: $(cat /sys/kernel/mm/hugepages/hugepages-1048576kB/nr_hugepages 2>/dev/null || echo ?) / $(cat /sys/kernel/mm/hugepages/hugepages-1048576kB/free_hugepages 2>/dev/null || echo ?)"
    echo "--- hugepages service: $(systemctl is-active tenstorrent-hugepages.service 2>/dev/null || true)"
    echo "--- /opt/tenstorrent: $(ls /opt/tenstorrent 2>/dev/null | tr '\n' ' ')"
    if [ -x "$HOME/.tenstorrent-venv/bin/python" ]; then
      echo "--- ~/.tenstorrent-venv: $("$HOME/.tenstorrent-venv/bin/python" --version 2>&1)"
      "$HOME/.tenstorrent-venv/bin/python" -m pip list --format=freeze 2>/dev/null | grep -iE '^(tt[-_]|tenstorrent|pyluwen|huggingface)' || true
    fi
  } >"$d/host.txt" 2>&1 || true
  "$SMI_BIN" -s >"$d/tt-smi.json" 2>"$d/tt-smi.err" || true
}

fw_summary() { # $1 = snapshot dir
  python3 -I - "$1/tt-smi.json" <<'PY' 2>/dev/null || echo "(no tt-smi snapshot)"
import json, sys
try:
    d = json.load(open(sys.argv[1]))
except Exception:
    print("(tt-smi snapshot unreadable)"); raise SystemExit
for i, x in enumerate(d.get("device_info", [])):
    print(f"device {i}: {x.get('board_info', {}).get('board_type')}  fw_bundle={x.get('firmwares', {}).get('fw_bundle_version')}")
PY
}

# ---- guards: nothing may be using the chip -------------------------------------------------------------
if fuser /dev/tenstorrent/0 >/dev/null 2>&1; then
  echo "ERROR: something has /dev/tenstorrent/0 open:" >&2
  fuser -v /dev/tenstorrent/0 >&2 || true
  exit 3
fi
running_names="$(docker ps --format '{{.Names}}' 2>/dev/null || true)"   # captured first: 'cmd | grep -q' is unsafe under pipefail
if grep -qE '^tt-model-' <<<"$running_names"; then
  echo "ERROR: a tt-model container is running; stop it first (scripts/tt/ttserve.sh stop <model>)" >&2
  exit 3
fi

exec 9>"$TTAW_CHIP_LOCK"
if ! flock -w "${TTAW_UPDATE_LOCK_WAIT:-300}" 9; then
  echo "ERROR: could not take the chip lock $TTAW_CHIP_LOCK (another experiment is using the chip)" >&2
  exit 4
fi

echo "== chip lock held; snapshots go to $out"
snapshot pre
echo "== before:"
fw_summary "$out/pre"
grep -E '^(version|--- dpkg)' -A4 "$out/pre/host.txt" | head -12 || true

echo "== running: tt update $*"
set +e
if [ -n "$ORIG_DOCKER_HOST" ]; then
  env PATH="$ORIG_PATH" DOCKER_HOST="$ORIG_DOCKER_HOST" "$TT_BIN" update "$@" 2>&1 | tee "$out/tt-update.log"
else
  env -u DOCKER_HOST PATH="$ORIG_PATH" "$TT_BIN" update "$@" 2>&1 | tee "$out/tt-update.log"
fi
rc=${PIPESTATUS[0]}
set -e

if [ "$dry" = 1 ]; then
  echo "== dry run finished (rc=$rc); nothing was changed"
  exit "$rc"
fi

snapshot post
echo "== after:"
fw_summary "$out/post"
echo "== host changes (pre -> post):"
diff -u "$out/pre/host.txt" "$out/post/host.txt" || true
echo "== tt update rc=$rc; log: $out/tt-update.log"
echo "Next: validate the pinned images on the new stack, e.g."
echo "  TTSERVE_EXPECT_FW= scripts/tt/ttserve.sh preflight diffusion-planner-p150"
echo "If the firmware version did not change, the device may need a reset (tt-smi -r): that is your decision, this script never resets."
exit "$rc"
