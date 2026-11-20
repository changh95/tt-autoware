#!/usr/bin/env bash
# build_derived_image.sh - build the tt-autoware derived Autoware image (Phase 1, P1-2): the prebuilt Autoware image plus
# ros-humble-demo-nodes-cpp (scripts/autoware/Dockerfile.derived), so that planning_setting:=diffusion_planner needs no per-container apt step.
#
# Real Docker only (source scripts/env.sh puts it on PATH; the default 'docker' is a podman shim and is refused). Needs network ONCE for apt
# (packages.ros.org) while the layer is built; the base image must already be pulled (this script never pulls). No GPU, no chip is touched:
# the build runs no GPU code and the optional verification container is started with run.sh --no-gpu.
#
# USAGE
#   scripts/autoware/build_derived_image.sh [options]
#     --tag REPO:TAG   name of the new image; the repository part must start with "ttaw-" so that no foreign image can ever be retagged
#                      (default ttaw-autoware:humble-2.0.0-dp). An existing image of that name is replaced (it becomes untagged, never deleted).
#     --base IMAGE     base image, must exist locally (default ghcr.io/autowarefoundation/autoware:universe-devel-cuda-humble-2.0.0)
#     --no-cache       ignore the Docker build cache for the apt layer (re-download; use after a ROS package update)
#     --no-verify      skip the post-build container check
#     --dry-run        print what would be done (and the docker build command) without building
#     -h, --help
#
# AFTER THE BUILD the script checks, and fails if any check fails:
#   1. the base image ID is the same before and after (the base is never modified or retagged);
#   2. the new image's layers start with ALL layers of the base (it only adds layers on top);
#   3. unless --no-verify: a throw-away container 'ttaw-img-verify-<pid>' (run.sh --no-gpu --image NEW, empty scratch workspace)
#      resolves 'ros2 pkg prefix demo_nodes_cpp' and finds the parameter_blackboard executable.
# It then prints the added size and the history lines of the new layers (docker image ls / docker history).
#
# SELECTING THE IMAGE (run.sh's default image is NOT changed; every script that goes through run.sh honours TTAW_AW_IMAGE)
#   export TTAW_AW_IMAGE=ttaw-autoware:humble-2.0.0-dp          # whole shell
#   TTAW_AW_IMAGE=ttaw-autoware:humble-2.0.0-dp scripts/autoware/run_planning_sim.sh --planner diffusion_planner
#   scripts/autoware/run.sh --image ttaw-autoware:humble-2.0.0-dp -- ...
# run_planning_sim.sh then finds demo_nodes_cpp (its check 'ros2 pkg prefix demo_nodes_cpp') and skips its apt step.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=../env.sh
source "$SCRIPT_DIR/../env.sh"

DOCKERFILE="$SCRIPT_DIR/Dockerfile.derived"
TAG="ttaw-autoware:humble-2.0.0-dp"
BASE="ghcr.io/autowarefoundation/autoware:universe-devel-cuda-humble-2.0.0"
NO_CACHE=0; VERIFY=1; DRY=0

die() { echo "build_derived_image.sh: $*" >&2; exit 1; }
log() { echo "[derived-image $(date +%H:%M:%S)] $*" >&2; }
usage() { sed -n '2,/^set -euo/p' "${BASH_SOURCE[0]}" | sed '$d' | sed 's/^# \{0,1\}//'; }

while [ $# -gt 0 ]; do
  case "$1" in
    --tag)       [ $# -ge 2 ] || die "--tag needs a value"; TAG="$2"; shift 2 ;;
    --base)      [ $# -ge 2 ] || die "--base needs a value"; BASE="$2"; shift 2 ;;
    --no-cache)  NO_CACHE=1; shift ;;
    --no-verify) VERIFY=0; shift ;;
    --dry-run)   DRY=1; shift ;;
    -h|--help)   usage; exit 0 ;;
    *)           die "unknown option '$1' (see --help)" ;;
  esac
done

# The tag must be ours: repository starts with ttaw-, explicit tag, nothing that could address another image.
[[ "$TAG" =~ ^ttaw-[a-z0-9]+([._-][a-z0-9]+)*:[A-Za-z0-9_][A-Za-z0-9_.-]{0,127}$ ]] \
  || die "tag '$TAG' must look like ttaw-<name>:<tag> (lower-case repository starting with 'ttaw-', explicit tag, no registry/path)"
[ "$TAG" != "$BASE" ] || die "--tag and --base are the same image"
[ -f "$DOCKERFILE" ] || die "$DOCKERFILE not found"

# Real Docker only (same check as run.sh): the podman shim on the default PATH has no CDI and is not supported.
command -v docker >/dev/null 2>&1 || die "docker not found; source scripts/env.sh (needs \$TTAW_HOME/env.local.sh)"
docker_ver="$(docker --version 2>&1 || true)"
case "$docker_ver" in
  *[Pp]odman*) die "'docker' is the podman shim; set the real Docker in \$TTAW_HOME/env.local.sh (PATH + DOCKER_HOST)" ;;
esac

docker image inspect "$BASE" >/dev/null 2>&1 || die "base image '$BASE' is not present locally; run: docker pull $BASE (this script never pulls)"
BASE_ID="$(docker image inspect -f '{{.Id}}' "$BASE")"
BASE_LAYERS="$(docker image inspect -f '{{json .RootFS.Layers}}' "$BASE")"
OLD_ID="$(docker image inspect -f '{{.Id}}' "$TAG" 2>/dev/null || true)"

BUILD=(docker build --pull=false --build-arg "BASE_IMAGE=$BASE" -t "$TAG")
[ "$NO_CACHE" = 1 ] && BUILD+=(--no-cache)
BUILD+=(-)    # Dockerfile on stdin = no build context at all (the file has no COPY/ADD)

log "base   $BASE"
log "        id $BASE_ID"
log "new    $TAG${OLD_ID:+ (replaces $OLD_ID, which is left in the image store untagged)}"
if [ "$DRY" = 1 ]; then
  printf '%q ' "${BUILD[@]}"; echo "< $DOCKERFILE"
  log "dry run: nothing built"
  exit 0
fi

log "building (apt needs network once; log below)"
"${BUILD[@]}" <"$DOCKERFILE" || die "docker build failed (network for packages.ros.org? try again, or see the output above)"

# ---- checks ----------------------------------------------------------------------------------------------------------
NEW_ID="$(docker image inspect -f '{{.Id}}' "$TAG")"
BASE_ID_AFTER="$(docker image inspect -f '{{.Id}}' "$BASE" 2>/dev/null || echo MISSING)"
[ "$BASE_ID_AFTER" = "$BASE_ID" ] || die "CHECK 1 FAILED: base image ID changed: $BASE_ID -> $BASE_ID_AFTER"
log "check 1 ok: base image ID unchanged ($BASE_ID)"

NEW_LAYERS="$(docker image inspect -f '{{json .RootFS.Layers}}' "$TAG")"
case "$NEW_LAYERS" in
  "${BASE_LAYERS%]}",*) ;;
  *) die "CHECK 2 FAILED: the layers of $TAG do not start with all layers of $BASE" ;;
esac
n_base="$(docker image inspect -f '{{len .RootFS.Layers}}' "$BASE")"; n_new="$(docker image inspect -f '{{len .RootFS.Layers}}' "$TAG")"
log "check 2 ok: $TAG = the $n_base layers of the base + $((n_new - n_base)) new layer(s)"

if [ "$VERIFY" = 1 ]; then
  scratch="$(mktemp -d)"; trap 'rm -rf "$scratch"' EXIT
  log "check 3: throw-away container ttaw-img-verify-$$ (run.sh --no-gpu, empty scratch workspace)"
  out="$(TTAW_AW_QUIET=1 "$SCRIPT_DIR/run.sh" --no-gpu --name "ttaw-img-verify-$$" --image "$TAG" --ws "$scratch" -- bash -c \
          'p="$(ros2 pkg prefix demo_nodes_cpp)" && echo "prefix: $p" && ros2 pkg executables demo_nodes_cpp | grep -x "demo_nodes_cpp parameter_blackboard"')" \
    || die "CHECK 3 FAILED: demo_nodes_cpp / parameter_blackboard not usable in $TAG"
  echo "$out" | sed 's/^/    /' >&2
  log "check 3 ok"
fi

# ---- size report -----------------------------------------------------------------------------------------------------
echo >&2
docker image ls --filter "reference=$BASE" --filter "reference=$TAG" --format 'table {{.Repository}}:{{.Tag}}\t{{.ID}}\t{{.Size}}' >&2 || true
echo >&2
log "newest history lines of $TAG (the apt layer is the first non-zero line; SIZE of a layer is its own, not cumulative):"
docker history --format 'table {{.Size}}\t{{.CreatedBy}}' "$TAG" 2>/dev/null | head -n 5 | cut -c1-170 >&2 || true
echo >&2
log "done: $TAG ($NEW_ID)"
log "use it:  export TTAW_AW_IMAGE=$TAG   (run.sh's default image is unchanged)"
