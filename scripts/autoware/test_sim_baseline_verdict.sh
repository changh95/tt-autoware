#!/usr/bin/env bash
# test_sim_baseline_verdict.sh - pure-function test of sim_baseline_verdict (sim_common.sh); starts no container, touches no GPU or chip.
#
# sim_baseline_verdict reads a provenance.txt and prints one BASELINE line. This test builds provenance files by hand and, when the
# workspaces exist, from the real overlay_fingerprint.txt files, and checks the line:
#   * unchanged verdicts for provenance files without a planner row (every Phase 0 file; the stored BASELINE line of each real
#     $TTAW_HOME/logs/aw_sim/*/provenance.txt is compared with the recomputed one),
#   * "BASELINE: NO (planner patched ...)" for a planner row with worktree = dirty (with and without a recorded patch sha256),
#   * its combination with the prebuilt-image case, and UNKNOWN taking precedence.
#
# USAGE   scripts/autoware/test_sim_baseline_verdict.sh [-h]        exit 0 = all checks passed
set -euo pipefail
[ "${1:-}" != -h ] && [ "${1:-}" != --help ] || { sed -n '2,/^set -euo/p' "${BASH_SOURCE[0]}" | sed '$d' | sed 's/^# \{0,1\}//'; exit 0; }
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=sim_common.sh
source "$SCRIPT_DIR/sim_common.sh"

T="$(mktemp -d)"; trap 'rm -rf "$T"' EXIT
PASS=0; FAIL=0
check() {   # NAME EXPECTED-PREFIX FILE
  local got; got="$(sim_baseline_verdict "$3")"
  if [[ "$got" == "$2"* ]]; then PASS=$((PASS + 1)); echo "PASS  $1: $got"
  else FAIL=$((FAIL + 1)); echo "FAIL  $1: got '$got', expected a line starting with '$2'"; fi
}

# prefixes FILE [PKG=PREFIX ...]   the five "  <pkg> <prefix>" lines; every package under /ws/install unless overridden
prefixes() {
  local f="$1" p o v; shift
  echo "package prefixes (/ws/install = overlay ..., /opt/autoware = prebuilt image):" >>"$f"
  for p in $SIM_PROV_PKGS; do
    v="/ws/install/$p"
    for o in "$@"; do [ "${o%%=*}" = "$p" ] && v="${o#*=}"; done
    printf '  %-34s %s\n' "$p" "$v" >>"$f"
  done
}
# fingerprint FILE WORKTREE   planner and client rows in the fingerprint format (tab separated), prefixed by two blanks like sim_provenance does
fingerprint() {
  { echo "overlay_fingerprint:"
    printf '  repo\tuniverse/autoware_universe\t9ceaccf\t9ceaccf\t0.53.1(815d3f1)\n'
    printf '  pkg\tautoware_diffusion_planner\t0.53.0\tuniverse/autoware_universe\t9ceaccf026c31ffc5319bc9eeb4bd7bede0af3fd\t%s\tpinned\t/ws/install/autoware_diffusion_planner\n' "$2"
    printf '  pkg\tautoware_tt_client\t0.1.0\tuniverse/autoware_universe\t9ceaccf026c31ffc5319bc9eeb4bd7bede0af3fd\t%s\tpinned\t/ws/install/autoware_tt_client\n' "$2"
  } >>"$1"
}
SHA=0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef
patchsha() { printf 'overlay_patch_sha256 (written by overlay_sync.sh):\n  # planner worktree equals the tracked patch\n  %s  0001-diffusion-planner-tt-backend.patch\n  %s  autoware_tt_client (tree)\n' "$SHA" "$SHA" >>"$1"; }

# 1. old style: no planner row at all
f="$T/old_yes"; : >"$f"; prefixes "$f"; check "no planner row, all overlay" "BASELINE: yes" "$f"
f="$T/old_pre"; : >"$f"; prefixes "$f" autoware_launch=/opt/autoware/autoware_launch; check "no planner row, one prebuilt" "BASELINE: NO (prebuilt image packages, not the overlay: autoware_launch)" "$f"
f="$T/old_unknown"; : >"$f"; prefixes "$f" "autoware_launch=NOT FOUND (x)"; check "no planner row, one missing" "BASELINE: UNKNOWN (no existing prefix for: autoware_launch" "$f"
# 2. clean planner row (the TensorRT baseline AW_WS has one after Phase 1): still yes
f="$T/clean"; : >"$f"; fingerprint "$f" clean; prefixes "$f"; check "planner row clean" "BASELINE: yes" "$f"
# 3. dirty planner row
f="$T/dirty_sha"; : >"$f"; fingerprint "$f" dirty; patchsha "$f"; prefixes "$f"
check "planner row dirty, patch sha recorded" "BASELINE: NO (planner patched: autoware_diffusion_planner worktree is dirty, TT variant, patch sha256 ${SHA:0:12})" "$f"
f="$T/dirty_nosha"; : >"$f"; fingerprint "$f" dirty; prefixes "$f"
check "planner row dirty, no sha line" "BASELINE: NO (planner patched: autoware_diffusion_planner worktree is dirty, TT variant, patch sha256 not recorded)" "$f"
f="$T/dirty_pre"; : >"$f"; fingerprint "$f" dirty; patchsha "$f"; prefixes "$f" autoware_lidar_centerpoint=/opt/autoware/autoware_lidar_centerpoint
check "planner dirty AND a prebuilt package" "BASELINE: NO (prebuilt image packages, not the overlay: autoware_lidar_centerpoint; planner patched:" "$f"
f="$T/dirty_unknown"; : >"$f"; fingerprint "$f" dirty; prefixes "$f" "autoware_trajectory_modifier=NOT FOUND (x)"
check "planner dirty but a package missing" "BASELINE: UNKNOWN (no existing prefix for: autoware_trajectory_modifier" "$f"
# only the client dirty (planner row clean): not a patched planner
f="$T/client_only"; : >"$f"; { echo "overlay_fingerprint:"
  printf '  pkg\tautoware_diffusion_planner\t0.53.0\tuniverse/autoware_universe\t9ceaccf\tclean\tpinned\t/ws/install/autoware_diffusion_planner\n'
  printf '  pkg\tautoware_tt_client\t0.1.0\tuniverse/autoware_universe\t9ceaccf\tdirty\tpinned\t/ws/install/autoware_tt_client\n'; } >>"$f"; prefixes "$f"
check "only the client row dirty" "BASELINE: yes" "$f"
# a provenance file that does not exist: every package is "missing"
check "missing file" "BASELINE: UNKNOWN" "$T/does_not_exist"

# 4. real Phase 0 provenance files keep their verdict: (a) the new function gives the same line as the function in git HEAD (the Phase 0 one)
#    when HEAD still has it, (b) the class (yes / NO / UNKNOWN) equals the one stored in the file (the wording of "yes" changed during Phase 0)
OLD="$T/sim_common_head.sh"
if git -C "$SCRIPT_DIR" show HEAD:scripts/autoware/sim_common.sh >"$OLD" 2>/dev/null && grep -q '^sim_baseline_verdict()' "$OLD"; then
  eval "$(sed -n '/^sim_baseline_verdict()/,/^}/p' "$OLD" | sed 's/^sim_baseline_verdict()/old_sim_baseline_verdict()/')"
  grep -q 'planner patched' "$OLD" && echo "INFO  git HEAD already has the Phase 1 verdict; the HEAD comparison below is then trivially equal"
else old_sim_baseline_verdict() { sim_baseline_verdict "$@"; }; echo "INFO  no Phase 0 sim_common.sh in git HEAD: comparing the function with itself"; fi
n=0; same_old=0; same_class=0; p1=0
for f in "$TTAW_HOME"/logs/aw_sim/*/provenance.txt; do
  [ -f "$f" ] || continue
  stored="$(grep -m1 '^BASELINE:' "$f" || true)"; [ -n "$stored" ] || continue
  n=$((n + 1)); got="$(sim_baseline_verdict "$f")"
  if grep -qP '^  pkg\tautoware_diffusion_planner\t' "$f"; then
    # a Phase 1 file (has a planner row): the line the script stored must be what the pure function says now
    p1=$((p1 + 1)); if [ "$got" = "$stored" ]; then same_old=$((same_old + 1)); else FAIL=$((FAIL + 1)); echo "FAIL  stored verdict of Phase 1 file $f: '$stored', now '$got'"; fi
  elif [ "$got" = "$(old_sim_baseline_verdict "$f")" ]; then same_old=$((same_old + 1))
  else FAIL=$((FAIL + 1)); echo "FAIL  verdict differs from the Phase 0 function for $f: '$got'"; fi
  if [ "${got%% (*}" = "${stored%% (*}" ]; then same_class=$((same_class + 1)); else FAIL=$((FAIL + 1)); echo "FAIL  verdict class differs from the stored line for $f: stored '$stored', now '$got'"; fi
done
PASS=$((PASS + 1)); echo "INFO  $n real provenance files ($p1 written by Phase 1 runs): $same_old identical to the Phase 0 function's line (Phase 0 files) or to the stored line (Phase 1 files), $same_class with the stored verdict class"

# 5. real fingerprints, assembled like sim_provenance does (grep of the fingerprint, install prefixes from the workspace)
real() {   # NAME WS EXPECT
  local ws="$2" f="$T/real_$1" p
  [ -f "$ws/overlay_fingerprint.txt" ] || { echo "SKIP  $1: no $ws/overlay_fingerprint.txt"; return 0; }
  { echo "overlay_fingerprint:"
    grep -E $'^(# (generated|image|manifest|underlay|mode)|repo|pkg\t(autoware_diffusion_planner|autoware_tt_client)\t)' "$ws/overlay_fingerprint.txt" | sed 's/^/  /'
    [ -f "$ws/overlay_patch.sha256" ] && { echo "overlay_patch_sha256 (written by overlay_sync.sh):"; sed 's/^/  /' "$ws/overlay_patch.sha256"; }
    echo "package prefixes:"
    for p in $SIM_PROV_PKGS; do [ -d "$ws/install/$p" ] && printf '  %-34s /ws/install/%s\n' "$p" "$p" || printf '  %-34s /opt/autoware/%s\n' "$p" "$p"; done
  } >"$f"
  check "real fingerprint $1 ($(awk -F'\t' '$2 == "autoware_diffusion_planner" { print "planner " $6 }' "$ws/overlay_fingerprint.txt"))" "$3" "$f"
  grep -E $'^  pkg\t(autoware_diffusion_planner|autoware_tt_client)\t' "$f" | cut -f2,6,7 | sed 's/^/        row: /'
}
real "AW_WS (TensorRT baseline)" "$TTAW_HOME/aw_ws" "BASELINE: yes"
if [ -f "$TTAW_HOME/aw_ws_tt/overlay_fingerprint.txt" ]; then
  if awk -F'\t' '$2 == "autoware_diffusion_planner" { exit !($6 == "dirty") }' "$TTAW_HOME/aw_ws_tt/overlay_fingerprint.txt"; then
    real "aw_ws_tt (patched)" "$TTAW_HOME/aw_ws_tt" "BASELINE: NO (planner patched"
  else real "aw_ws_tt (unpatched copy)" "$TTAW_HOME/aw_ws_tt" "BASELINE: yes"; fi
fi

echo "result: $PASS passed, $FAIL failed"
[ "$FAIL" = 0 ]
