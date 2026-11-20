#!/usr/bin/env bash
# build_overlay.sh - build the Autoware overlay workspace on top of the prebuilt image (tt-autoware, track A).
#
# The image ghcr.io/autowarefoundation/autoware:universe-devel-cuda-humble-2.0.0 ships autoware.repos@2.0.0
# prebuilt in /opt/autoware (universe 0.53.1, launch 0.53.0, core 1.10.0). The TT port is written against
# autoware_universe 9ceaccf, so this script builds an overlay workspace whose packages come from
# phase0.repos (universe 9ceaccf026c3..., autoware_launch f8385426f767...) and shadows the underlay.
#
# STRATEGY  "delta" (default). Only the packages whose content differs from the underlay revision are rebuilt,
#   plus every package that depends on one of them (closure under reverse dependencies, computed over the
#   overlay sources AND the underlay packages), plus the packages the TT port builds on (--pin) and the whole
#   launch repo. core/ is never imported: autoware_core 1.10.0 stays the prebuilt one (a source build of
#   core 1.10.0 on humble breaks autoware_qp_interface; fixed in 1.10.1). "full" builds every non-core
#   package of the manifest (hours; not needed, kept as an escape hatch).
#
# STEPS (all inside one container started through run.sh, name ttaw-aw-build, no GPU needed)
#   1 vcs import --shallow of the repos of phase0.repos that differ from underlay-2.0.0.repos (never core/) and are
#     not in src/ yet; an existing repo whose HEAD is not the pin is re-fetched only if its worktree is clean
#   2 overlay_plan.py   -> overlay_plan.json, overlay_packages.txt (changed / reverse deps / pinned)
#   3 rosdep check (and rosdep install if something is missing) for the selected packages
#   4 colcon build --packages-select <plan>  (Release, BUILD_TESTING=OFF, CMAKE_CUDA_ARCHITECTURES=120)
#   5 overlay_check.py fingerprint -> overlay_fingerprint.txt (every overlay package with its git revision)
#   6 overlay_check.py verify + `ros2 pkg prefix` of the key packages; sizes and wall time -> overlay_build_history.log
#   (--tests adds step 4b between 4 and 5: rebuild only the named packages with BUILD_TESTING=ON, then colcon test for them)
#
# USAGE
#   scripts/autoware/build_overlay.sh [options]
#     --ws DIR            host workspace (src build install log), mounted at /ws   (default: $TTAW_HOME/aw_ws)
#     --repos FILE        manifest to import        (default: phase0.repos next to this script)
#     --underlay-repos F  manifest of the underlay  (default: underlay-2.0.0.repos next to this script)
#     --mode delta|full   see STRATEGY                                            (default: delta)
#     --pin PKG           package that must resolve to the overlay although unchanged (repeatable; default:
#                         autoware_diffusion_planner autoware_lidar_centerpoint, plus all of autoware_launch)
#     --workers N         colcon --parallel-workers                               (default: 8)
#     --jobs N            MAKEFLAGS=-jN per package                               (default: 6)
#     --cuda-arch A       CMAKE_CUDA_ARCHITECTURES                                (default: 120 = RTX 5090 / Blackwell)
#     --tests "PKG..."    after the normal build (BUILD_TESTING=OFF for every package) rebuild ONLY these packages with
#                         -DBUILD_TESTING=ON (same other cmake arguments) and run colcon test / colcon test-result for them only
#                         (repeatable; names separated by blanks or commas; each must be in the build selection). The result
#                         goes to <ws>/overlay_test_result.txt and the history log. Steps 5 and 6 still run. Exit code 4 = the
#                         test build failed, 5 = tests ran and some failed (only when everything else passed). The next build
#                         WITHOUT --tests flips these packages back to BUILD_TESTING=OFF (cmake reconfigure and rebuild).
#     --no-rosdep         skip step 3
#     --verify            do not build: re-check the existing workspace (steps 5 and 6)
#     --promote-to DIR    after a successful build in --ws, move src build install log and the overlay_* files
#                         into DIR (refuses if DIR/install exists). Use it to build in a private staging dir while
#                         another container, which sources DIR/install on every start, is running. Refused for a workspace that
#                         holds the marker file .ttaw-no-promote (overlay_sync.sh init creates it in $TTAW_HOME/aw_ws_tt: the
#                         Phase 1 staging workspace must never replace the TensorRT baseline).
#     --name NAME         container name                                          (default: ttaw-aw-build)
#     --dry-run           print the run.sh command and stop
#   Environment: TTAW_AW_IMAGE (image override), TTAW_HOME / AUTOWARE_DATA (see scripts/env.sh).
#
# IDEMPOTENT: a second run imports nothing, re-plans, lets colcon do its incremental no-op build and rewrites
#   the fingerprint. Local edits in src/ (Phase 1 changes to autoware_diffusion_planner) are never overwritten.
#
# EXAMPLES
#   scripts/autoware/build_overlay.sh                      # build / update $TTAW_HOME/aw_ws
#   scripts/autoware/build_overlay.sh --verify             # check it
#   scripts/autoware/run.sh -- ros2 pkg prefix autoware_diffusion_planner   # -> /ws/install/autoware_diffusion_planner
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
IN_CONTAINER=0
[ "${1:-}" = "--inner" ] && { IN_CONTAINER=1; shift; }

die() { echo "build_overlay.sh: $*" >&2; exit 1; }
log() { echo "[build_overlay $(date +%H:%M:%S)] $*"; }

# ---------------------------------------------------------------------------------------------- option parsing
if [ "$IN_CONTAINER" = 0 ]; then
  # shellcheck source=../env.sh
  source "$SCRIPT_DIR/../env.sh"
  WS="$TTAW_HOME/aw_ws"
else
  WS=/ws
fi
REPOS="$SCRIPT_DIR/phase0.repos"
UNDERLAY_REPOS="$SCRIPT_DIR/underlay-2.0.0.repos"
MODE=delta
PINS=()
WORKERS=8
JOBS=6
CUDA_ARCH=120
ROSDEP=1
VERIFY_ONLY=0
PROMOTE=""
NAME=ttaw-aw-build
DRY=0
TESTS=""

while [ $# -gt 0 ]; do
  case "$1" in
    --ws)             [ $# -ge 2 ] || die "--ws needs a value"; WS="$2"; shift 2 ;;
    --repos)          [ $# -ge 2 ] || die "--repos needs a value"; REPOS="$2"; shift 2 ;;
    --underlay-repos) [ $# -ge 2 ] || die "--underlay-repos needs a value"; UNDERLAY_REPOS="$2"; shift 2 ;;
    --mode)           [ $# -ge 2 ] || die "--mode needs a value"; MODE="$2"; shift 2 ;;
    --pin)            [ $# -ge 2 ] || die "--pin needs a value"; PINS+=("$2"); shift 2 ;;
    --workers)        [ $# -ge 2 ] || die "--workers needs a value"; WORKERS="$2"; shift 2 ;;
    --jobs)           [ $# -ge 2 ] || die "--jobs needs a value"; JOBS="$2"; shift 2 ;;
    --cuda-arch)      [ $# -ge 2 ] || die "--cuda-arch needs a value"; CUDA_ARCH="$2"; shift 2 ;;
    --tests)          [ $# -ge 2 ] || die "--tests needs a value"; TESTS="$TESTS $2"; shift 2 ;;
    --no-rosdep)      ROSDEP=0; shift ;;
    --verify)         VERIFY_ONLY=1; shift ;;
    --promote-to)     [ $# -ge 2 ] || die "--promote-to needs a value"; PROMOTE="$2"; shift 2 ;;
    --name)           [ $# -ge 2 ] || die "--name needs a value"; NAME="$2"; shift 2 ;;
    --dry-run)        DRY=1; shift ;;
    -h|--help)        sed -n '2,/^set -euo/p' "${BASH_SOURCE[0]}" | sed '$d' | sed 's/^# \{0,1\}//'; exit 0 ;;
    *)                die "unknown option '$1' (see --help)" ;;
  esac
done
[ "$MODE" = delta ] || [ "$MODE" = full ] || die "--mode must be delta or full"
[ ${#PINS[@]} -gt 0 ] || PINS=(autoware_diffusion_planner autoware_lidar_centerpoint)
TESTS="$(printf '%s' "$TESTS" | tr ',' ' ' | xargs -n1 2>/dev/null | sort -u | paste -sd' ' -)"   # blanks/commas -> one sorted, unique blank-separated list
[ -z "$TESTS" ] || [[ "$TESTS" =~ ^[A-Za-z0-9_\ -]+$ ]] || die "--tests: package names only (letters, digits, _ and -): '$TESTS'"
[ -z "$TESTS" ] || [ "$VERIFY_ONLY" = 0 ] || die "--tests cannot be combined with --verify"
KEY_PKGS=("${PINS[@]}")
case " ${PINS[*]} " in *" autoware_launch "*) ;; *) KEY_PKGS+=(autoware_launch) ;; esac

# =============================================================================================== host side
if [ "$IN_CONTAINER" = 0 ]; then
  [ -f "$REPOS" ] || die "manifest not found: $REPOS"
  [ -f "$UNDERLAY_REPOS" ] || die "underlay manifest not found: $UNDERLAY_REPOS"
  # run.sh bind-mounts the scripts dir read-only and the manifests are passed by name relative to it only if
  # they live there; other paths are mounted separately.
  FWD=(--mode "$MODE" --workers "$WORKERS" --jobs "$JOBS" --cuda-arch "$CUDA_ARCH")
  for p in "${PINS[@]}"; do FWD+=(--pin "$p"); done
  [ "$ROSDEP" = 1 ] || FWD+=(--no-rosdep)
  [ "$VERIFY_ONLY" = 0 ] || FWD+=(--verify)
  [ -z "$TESTS" ] || FWD+=(--tests "$TESTS")
  VOLS=(-v "$SCRIPT_DIR:/ttaw_scripts:ro")
  REPOS_IN=/ttaw_scripts/$(basename "$REPOS"); UNDERLAY_IN=/ttaw_scripts/$(basename "$UNDERLAY_REPOS")
  if [ "$(cd "$(dirname "$REPOS")" && pwd)" != "$SCRIPT_DIR" ]; then
    VOLS+=(-v "$(cd "$(dirname "$REPOS")" && pwd)/$(basename "$REPOS"):/ttaw_manifests/phase0.repos:ro"); REPOS_IN=/ttaw_manifests/phase0.repos
  fi
  if [ "$(cd "$(dirname "$UNDERLAY_REPOS")" && pwd)" != "$SCRIPT_DIR" ]; then
    VOLS+=(-v "$(cd "$(dirname "$UNDERLAY_REPOS")" && pwd)/$(basename "$UNDERLAY_REPOS"):/ttaw_manifests/underlay.repos:ro"); UNDERLAY_IN=/ttaw_manifests/underlay.repos
  fi
  FWD+=(--repos "$REPOS_IN" --underlay-repos "$UNDERLAY_IN")

  command -v docker >/dev/null 2>&1 || die "docker not found; source scripts/env.sh needs \$TTAW_HOME/env.local.sh"
  IMAGE="${TTAW_AW_IMAGE:-ghcr.io/autowarefoundation/autoware:universe-devel-cuda-humble-2.0.0}"
  IMAGE_ID="$(docker image inspect -f '{{.Id}}' "$IMAGE" 2>/dev/null || echo unknown)"
  mkdir -p "$WS"
  CMD=("$SCRIPT_DIR/run.sh" --name "$NAME" --no-gpu --ws "$WS" --rm "${VOLS[@]}"
       -e "TTAW_IMAGE_REF=$IMAGE" -e "TTAW_IMAGE_ID=$IMAGE_ID"
       -- bash /ttaw_scripts/build_overlay.sh --inner "${FWD[@]}")
  if [ "$DRY" = 1 ]; then printf '%q ' "${CMD[@]}"; echo; exit 0; fi
  if [ -n "$PROMOTE" ] && [ -e "$PROMOTE/install" ]; then die "--promote-to: $PROMOTE/install already exists"; fi
  if [ -n "$PROMOTE" ] && [ -e "$WS/.ttaw-no-promote" ]; then die "--promote-to: $WS is a staging workspace that must never be promoted (marker .ttaw-no-promote)"; fi
  TTAW_AW_QUIET=1 "${CMD[@]}"
  if [ -n "$PROMOTE" ]; then
    mkdir -p "$PROMOTE"
    for item in src build install log overlay_plan.json overlay_packages.txt overlay.repos overlay_fingerprint.txt overlay_build_history.log; do
      [ -e "$WS/$item" ] || continue
      [ ! -e "$PROMOTE/$item" ] || die "--promote-to: $PROMOTE/$item already exists, not overwriting"
      mv "$WS/$item" "$PROMOTE/$item"
    done
    echo "[build_overlay] promoted the overlay from $WS to $PROMOTE; verifying it in place"
    PINFLAGS=(); for p in "${PINS[@]}"; do PINFLAGS+=(--pin "$p"); done
    exec "$0" --verify --ws "$PROMOTE" --repos "$REPOS" --underlay-repos "$UNDERLAY_REPOS" --name "$NAME" "${PINFLAGS[@]}"
  fi
  exit 0
fi

# =============================================================================================== container side
[ -d /opt/autoware ] && [ -d /ws ] || die "--inner must run inside the Autoware container (use build_overlay.sh without --inner)"
cd /ws
mkdir -p src
PLAN=/ws/overlay_plan.json
SELECT=/ws/overlay_packages.txt
FPRINT=/ws/overlay_fingerprint.txt
HISTORY=/ws/overlay_build_history.log
FILTERED=/ws/overlay.repos
MISSING=/ws/.overlay_missing.repos

# Build in a clean environment: the overlay itself must not be sourced while it is being (re)built.
strip_overlay() {
  local v val new
  for v in AMENT_PREFIX_PATH CMAKE_PREFIX_PATH COLCON_PREFIX_PATH LD_LIBRARY_PATH PATH PYTHONPATH PKG_CONFIG_PATH; do
    val="${!v-}"; [ -n "$val" ] || continue
    new="$(printf '%s' "$val" | tr ':' '\n' | { grep -v '^/ws/install' || true; } | paste -sd: -)"
    export "$v=$new"
  done
}

fingerprint_and_verify() {
  python3 /ttaw_scripts/overlay_check.py fingerprint --ws /ws --plan "$PLAN" --repos "$REPOS" \
    --underlay-repos "$UNDERLAY_REPOS" --out "$FPRINT"
  # a fresh shell that sources the overlay exactly like run.sh does for every later command
  local keys=() k
  for k in "${KEY_PKGS[@]}"; do keys+=(--key "$k"); done
  bash -c '
    set +u
    . /opt/ros/humble/setup.bash; . /opt/autoware/setup.bash; . /ws/install/setup.bash
    set -u
    for p in "$@"; do printf "ros2 pkg prefix %-34s %s\n" "$p" "$(ros2 pkg prefix "$p")"; done
  ' _ "${KEY_PKGS[@]}"
  bash -c '
    set +u
    . /opt/ros/humble/setup.bash; . /opt/autoware/setup.bash; . /ws/install/setup.bash
    set -u
    exec python3 /ttaw_scripts/overlay_check.py verify "$@"
  ' _ --ws /ws --plan "$PLAN" --repos "$REPOS" --fingerprint "$FPRINT" "${keys[@]}"
}

if [ "$VERIFY_ONLY" = 1 ]; then
  [ -f "$PLAN" ] && [ -f "$FPRINT" ] && [ -d /ws/install ] || die "nothing to verify: $PLAN, $FPRINT or /ws/install missing (build first)"
  # refresh the fingerprint (worktree state) and verify
  fingerprint_and_verify
  exit $?
fi

for t in vcs rosdep colcon git cmake python3; do command -v "$t" >/dev/null || die "$t not found in the container"; done
T0=$(date +%s)
strip_overlay

# ---- 1. import ---------------------------------------------------------------------------------------------
log "1/6 import: $REPOS (mode=$MODE; core/ excluded)"
python3 - "$REPOS" "$UNDERLAY_REPOS" "$MODE" "$FILTERED" "$MISSING" <<'PY'
import os, sys, yaml
repos, under, mode, out, missing = sys.argv[1:6]
m = yaml.safe_load(open(repos))["repositories"]
u = yaml.safe_load(open(under))["repositories"]
keep = {}
for k, v in m.items():
    if k.startswith("core/"):
        continue                      # autoware_core & friends: prebuilt in the image, never imported
    if mode == "delta" and u.get(k, {}).get("version") == v["version"]:
        continue                      # same revision as the underlay: nothing to overlay
    keep[k] = v
todo = {k: v for k, v in keep.items() if not os.path.isdir(os.path.join("/ws/src", k, ".git"))}
yaml.safe_dump({"repositories": keep}, open(out, "w"), default_flow_style=False, sort_keys=True)
yaml.safe_dump({"repositories": todo}, open(missing, "w"), default_flow_style=False, sort_keys=True)
print(f"filtered manifest: {len(keep)} of {len(m)} repos -> {out}: {', '.join(sorted(keep))}; to clone now: {len(todo)}")
PY
# Only repos that are not there yet go through vcs: `vcs import --skip-existing` crashes (vcs2l 1.1.7, git.py
# _check_version_type) on an existing checkout pinned to a commit hash. Existing ones are handled by sync_repo below.
if [ -n "$(python3 -c 'import sys, yaml; print(" ".join(yaml.safe_load(open(sys.argv[1]))["repositories"]))' "$MISSING")" ]; then
  vcs import --shallow src < "$MISSING"
fi
rm -f "$MISSING"

# make sure every repo is at its pin (a manifest change after the first import), without touching local edits
sync_repo() {
  local key="$1" ver="$2" dir="/ws/src/$1" want have
  [ -d "$dir/.git" ] || die "$dir was not imported"
  if [[ "$ver" =~ ^[0-9a-f]{40}$ ]]; then want="$ver"; else want="$(git -C "$dir" rev-parse -q --verify "refs/tags/$ver^{commit}" 2>/dev/null || true)"; fi
  have="$(git -C "$dir" rev-parse HEAD)"
  if [ -n "$want" ] && [ "$want" = "$have" ]; then log "  $key at $ver ($have)"; return 0; fi
  if [ -n "$(git -C "$dir" status --porcelain)" ]; then
    die "$key is at $have but the manifest pins $ver, and the worktree has local changes: not touching it (commit/stash them, then re-run)"
  fi
  log "  $key: moving $have -> $ver"
  if [[ "$ver" =~ ^[0-9a-f]{40}$ ]]; then
    git -C "$dir" fetch --quiet --depth 1 origin "$ver"
    git -C "$dir" -c advice.detachedHead=false checkout --quiet --detach FETCH_HEAD
  else   # tag pin: keep a local tag so the next run recognises the checkout as already pinned
    git -C "$dir" fetch --quiet --depth 1 origin "+refs/tags/$ver:refs/tags/$ver"
    git -C "$dir" -c advice.detachedHead=false checkout --quiet --detach "refs/tags/$ver^{commit}"
  fi
}
while read -r key ver; do
  sync_repo "$key" "$ver"
done < <(python3 -c 'import sys, yaml
for k, v in sorted(yaml.safe_load(open(sys.argv[1]))["repositories"].items()): print(k, v["version"])' "$FILTERED")

# ---- 2. plan -----------------------------------------------------------------------------------------------
log "2/6 plan"
PLAN_ARGS=(--src /ws/src --repos "$REPOS" --underlay-repos "$UNDERLAY_REPOS" --mode "$MODE" --out "$PLAN" --select-file "$SELECT")
for p in "${PINS[@]}"; do PLAN_ARGS+=(--pin "$p"); done
[ -d /ws/src/launcher/autoware_launch/.git ] && PLAN_ARGS+=(--whole-repo launcher/autoware_launch)
python3 /ttaw_scripts/overlay_plan.py "${PLAN_ARGS[@]}"
mapfile -t SELECTED < "$SELECT"
log "  ${#SELECTED[@]} packages selected"

# ---- 3. rosdep ---------------------------------------------------------------------------------------------
if [ "$ROSDEP" = 1 ]; then
  log "3/6 rosdep"
  PKG_PATHS="$(colcon list --base-paths src --packages-select "${SELECTED[@]}" --paths-only | tr '\n' ' ')"
  SKIP_KEYS="$(ls /opt/autoware | tr '\n' ' ')"   # everything the underlay provides is not a rosdep key
  rosdep_check() {
    # shellcheck disable=SC2086
    rosdep check --from-paths $PKG_PATHS --ignore-src --rosdistro humble --skip-keys "$SKIP_KEYS"
  }
  if ! rosdep_check >/tmp/rosdep_check.log 2>&1; then
    cat /tmp/rosdep_check.log
    log "  missing dependencies: trying rosdep install (apt, needs network)"
    apt-get update -qq || true
    # shellcheck disable=SC2086
    rosdep install -y -r --from-paths $PKG_PATHS --ignore-src --rosdistro humble --skip-keys "$SKIP_KEYS" || true
    rosdep_check >/tmp/rosdep_check.log 2>&1 \
      || { cat /tmp/rosdep_check.log; die "dependencies still unresolved: neither the underlay, the imported sources nor rosdep provide them"; }
  fi
  log "  $(tail -1 /tmp/rosdep_check.log)"
else
  log "3/6 rosdep skipped"
fi

# ---- 4. build ----------------------------------------------------------------------------------------------
log "4/6 colcon build: ${#SELECTED[@]} packages, --parallel-workers $WORKERS, MAKEFLAGS=-j$JOBS, CUDA arch $CUDA_ARCH"
export MAKEFLAGS="-j$JOBS"
export CUDAARCHS="$CUDA_ARCH"
export PYTHONWARNINGS="ignore:::setuptools.command.install,ignore:::setuptools.command.easy_install"
TB=$(date +%s)
set +e
nice -n 10 colcon build --base-paths src --packages-select "${SELECTED[@]}" \
  --parallel-workers "$WORKERS" --continue-on-error \
  --event-handlers console_start_end+ console_stderr- status- summary+ desktop_notification- \
  --cmake-args -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=OFF "-DCMAKE_CUDA_ARCHITECTURES=$CUDA_ARCH" -DCMAKE_EXPORT_COMPILE_COMMANDS=ON
RC=$?
set -e
TE=$(date +%s)
log "  colcon rc=$RC, $((TE - TB)) s"
if [ "$RC" != 0 ]; then
  log "build FAILED; tail of the failing packages' logs:"
  for d in /ws/log/latest_build/*/; do
    p="$(basename "$d")"; [ -f "$d/stderr.log" ] && [ -s "$d/stderr.log" ] || continue
    grep -q -E 'error|Error' "$d/stderr.log" 2>/dev/null || continue
    echo "----- $p"; grep -E 'error|Error' "$d/stderr.log" | head -15 || true   # '|| true': SIGPIPE from head must not abort the failure report
  done
  echo "$(date -u +%FT%TZ) mode=$MODE packages=${#SELECTED[@]} rc=$RC wall=$((TE - T0))s FAILED" >> "$HISTORY"
  exit "$RC"
fi

# ---- 4b. tests (only with --tests) -------------------------------------------------------------------------
TEST_RC=0; TEST_NOTE=""
if [ -n "$TESTS" ]; then
  read -r -a TEST_PKGS <<<"$TESTS"
  for p in "${TEST_PKGS[@]}"; do
    case " ${SELECTED[*]} " in *" $p "*) ;; *) die "--tests: $p is not in the build selection ($SELECT); pin it (--pin $p) or choose a selected package" ;; esac
  done
  log "4b/6 tests: colcon build --packages-select ${TEST_PKGS[*]} with BUILD_TESTING=ON, then colcon test"
  TTR=/ws/overlay_test_result.txt
  { echo "# overlay_test_result: written by build_overlay.sh --tests at $(date -u +%FT%TZ)"; echo "# packages: ${TEST_PKGS[*]}"; } >"$TTR"
  set +e
  nice -n 10 colcon build --base-paths src --packages-select "${TEST_PKGS[@]}" \
    --parallel-workers "$WORKERS" --continue-on-error \
    --event-handlers console_start_end+ console_stderr- status- summary+ desktop_notification- \
    --cmake-args -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON "-DCMAKE_CUDA_ARCHITECTURES=$CUDA_ARCH" -DCMAKE_EXPORT_COMPILE_COMMANDS=ON
  BRC=$?
  if [ "$BRC" != 0 ]; then
    TEST_RC=4; TEST_NOTE="test build FAILED (rc=$BRC)"; echo "# $TEST_NOTE" >>"$TTR"
  else
    # colcon test needs the build environment of the workspace: a fresh shell that sources the overlay like run.sh does
    nice -n 10 bash -c '
      set +u
      . /opt/ros/humble/setup.bash; . /opt/autoware/setup.bash; . /ws/install/setup.bash
      set -u
      cd /ws
      exec colcon test --base-paths src --packages-select "$@" --parallel-workers 2 --event-handlers console_cohesion+ summary+ desktop_notification-
    ' _ "${TEST_PKGS[@]}"
    TRC=$?
    for p in "${TEST_PKGS[@]}"; do
      echo "== colcon test-result $p (build/$p)" | tee -a "$TTR"
      colcon test-result --test-result-base "build/$p" --all 2>&1 | tee -a "$TTR" || true
    done
    # colcon test-result exits non-zero on failures too; the Summary line is the record
    SUMMARY="$(grep -E '^Summary:' "$TTR" | paste -sd';' - | sed 's/Summary: //g')"
    if [ "$TRC" != 0 ] || [ -z "$SUMMARY" ] || grep -E '^Summary:' "$TTR" | grep -qvE ' 0 errors, 0 failures'; then TEST_RC=5; fi
    TEST_NOTE="colcon test rc=$TRC; ${SUMMARY:-no Summary line}"
    echo "# $TEST_NOTE" >>"$TTR"
  fi
  set -e
  log "  tests: $TEST_NOTE (full result: $TTR)"
fi

# ---- 5/6. fingerprint, verify, sizes -----------------------------------------------------------------------
log "5/6 fingerprint + verify"
set +e
fingerprint_and_verify
VRC=$?
set -e
SIZES="$(du -sh --apparent-size src build install log 2>/dev/null | tr '\t' ' ' | paste -sd, - || true)"
echo "$(date -u +%FT%TZ) mode=$MODE packages=${#SELECTED[@]} workers=$WORKERS jobs=$JOBS cuda_arch=$CUDA_ARCH build_rc=$RC verify_rc=$VRC colcon_wall=$((TE - TB))s total_wall=$(( $(date +%s) - T0 ))s${TESTS:+ tests=[$TESTS] test_rc=$TEST_RC ($TEST_NOTE)} sizes(apparent): $SIZES" | tee -a "$HISTORY"
log "6/6 done (verify rc=$VRC${TESTS:+, test rc=$TEST_RC})"
[ "$VRC" = 0 ] || exit "$VRC"
exit "$TEST_RC"
