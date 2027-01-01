#!/usr/bin/env bash
# setup_qb2.sh - Clean-state QuietBox2 (Ubuntu 24.04 + 4x Blackhole p300c x2) setup & asset downloader
#                for the QuietBox2 CES Demo (Phase 1 KITScenes + Phase 2 CARLA 1.0 Closed-Loop + tt-raster).
#
# Safety invariants:
#   * 100% chip-free: NEVER opens /dev/tenstorrent/*, NEVER calls tt-smi -r / tt-flash / tt update,
#     NEVER kills running containers or processes.
#   * 100% idempotent: every stage checks what is already installed/downloaded and skips satisfied steps.
#   * Secrets-safe: never reads, prints, or stores tokens; gated HuggingFace / Epic GitHub steps rely on
#     standard user CLI auth (`hf auth login` / `git` credential helper) and fail with clear instructions.
#
# Usage:
#   ces-demo/demo-1/scripts/setup_qb2.sh --check                  # Read-only audit of current QB2 state
#   ces-demo/demo-1/scripts/setup_qb2.sh --phase1 [options]       # Phase 1: host + python + images + weights + kitscenes + verify
#   ces-demo/demo-1/scripts/setup_qb2.sh --phase2 [options]       # Phase 2: host + python + images + weights + ttraster + carla-bin + verify
#   ces-demo/demo-1/scripts/setup_qb2.sh --phase2-fwd [options]   # Phase 2 + full Forward-Shading Shipping source build (Town04_Opt + Town05_Opt)
#   ces-demo/demo-1/scripts/setup_qb2.sh --all [options]          # Phase 1 + Phase 2 (prebuilt CARLA 1.0 binary) + verify
#   ces-demo/demo-1/scripts/setup_qb2.sh --stage <NAME> [...]     # Run specific stage(s) only (repeatable)
#
# Stages:
#   host       Check OS/KMD/FW/hugepages/Docker, write ~/ttaw-phase0/env.local.sh & ~/.config/tt-raster/host.env,
#              and install apt packages + udev/sysctl rules (when --install-apt is passed)
#   python     Install uv (if absent) & create isolated venvs: tt-model, kitscenes, carla10
#   images     Pull pinned VisionPilot + AutoE2E TT model images (via tt-model), pull Autoware Humble 2.0.0,
#              and create Docker bridge network `ttaw`
#   weights    Prefetch pinned HuggingFace model weights (auto_speed, auto_steer, auto_drive, auto_e2e)
#   kitscenes  Download AutoE2E v3.5 val shards + raw KITScenes Multimodal scenes & run prepare_kitscenes.py
#   ttraster   Clone & build tt-metal + patched tt-raster + patched Mesa 26.3.0 (lavapipe UE5.8 + Tensix offload)
#   carla-bin  Download official CARLA_1.0.tar.gz + AdditionalMaps_1.0.tar.gz & install carla-1.0 Python wheel
#   carla-fwd  Build UE 5.8 + Forward-Shading CARLA 1.0 Shipping from source (Town04_Opt + Town05_Opt; needs Epic GitHub)
#   verify     Run config check, unit tests (Phase 1 + Phase 2), and launcher --dry-run checks
#
# Options:
#   --check                 Read-only audit of all Phase 1 & Phase 2 prerequisites/artifacts (no changes)
#   --install-apt           Run sudo apt-get install + write /etc/udev & /etc/sysctl rules in `host` stage
#   --scenes "ID1 ID2"      KITScenes scene short IDs (default: "ba826f49 d96782f8")
#   --jobs N                Parallel compile jobs for tt-metal / tt-raster / Mesa / CARLA (default: nproc)
#   --experiments-dir DIR   Host build root for tt-metal/tt-raster/mesa/carla (default: $HOME/experiments)
#   --ttaw-home DIR         Work/venv/logs root (default: $HOME/ttaw-phase0)
#   --data-dir DIR          Dataset root outside git (default: $HOME/data/tt-autoware)
#   --config PATH           Path to ces_demo.ini
#   --dry-run               Print planned actions and exit 0 without modifying system/Docker/files
#   -h, --help              Show this help text
set -euo pipefail

SELF="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/$(basename "${BASH_SOURCE[0]}")"
SCRIPT_DIR="$(dirname "$SELF")"
CES_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
REPO_ROOT="$(cd "$CES_ROOT/../.." && pwd)"
PATCH_DIR="$CES_ROOT/patches"
CONFIG_PY="$SCRIPT_DIR/ces_config.py"
CONFIG_FILE="${CES_DEMO_CONFIG:-$CES_ROOT/config/ces_demo.ini}"

TTAW_HOME="${TTAW_HOME:-$HOME/ttaw-phase0}"
TTAW_DATA="${TTAW_DATA:-$HOME/data/tt-autoware}"
EXPERIMENTS_DIR="${EXPERIMENTS_DIR:-$HOME/experiments}"
HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"
JOBS="$(nproc 2>/dev/null || echo 8)"
SCENES="ba826f49 d96782f8"

# Pinned upstream commits & URLs verified on QuietBox2 (2026-12-23)
TTM_REPO_URL="https://github.com/tenstorrent/tt-model-manager.git"
TTM_COMMIT="0ca9e4001e81e14504a12a4f398ad1858b92d137"
TT_METAL_REPO_URL="https://github.com/tenstorrent/tt-metal.git"
TT_METAL_COMMIT="3973f4fbb0c"
TT_RASTER_REPO_URL="https://github.com/changh95/tt-raster.git"
TT_RASTER_COMMIT="f76a123"
MESA_REPO_URL="https://gitlab.freedesktop.org/mesa/mesa.git"
MESA_TAG="mesa-26.3.0"
CARLA_BIN_URL="https://downloads.carlasim.com/Linux/CARLA_1.0.tar.gz"
CARLA_MAPS_URL="https://downloads.carlasim.com/Linux/AdditionalMaps_1.0.tar.gz"
CARLA_UE5_REPO_URL="https://github.com/CarlaUnreal/UnrealEngine.git"
CARLA_UE5_BRANCH="ue58-dev-carla"
CARLA_SRC_REPO_URL="https://github.com/carla-simulator/carla.git"
CARLA_SRC_TAG="1.0"
CARLA_CONTENT_REPO_URL="https://bitbucket.org/carla-simulator/carla-content.git"
CARLA_CONTENT_BRANCH="ue58-dev-carla"
CARLA_COOK_MAPS="/Game/Carla/Maps/Town04_Opt+/Game/Carla/Maps/Town05_Opt"

APT_PACKAGES=(
  git git-lfs curl wget unzip rsync ca-certificates pkg-config build-essential
  cmake ninja-build python3 python3-venv python3-pip
  clang-20 lld-20 llvm-20-dev glslang-tools
  flex bison libvulkan-dev vulkan-tools mesa-utils libgl-dev xvfb ffmpeg
  libx11-dev libxext-dev libxcb1-dev libx11-xcb-dev
  libxcb-glx0-dev libxcb-dri2-0-dev libxcb-dri3-dev libxcb-present-dev
  libxcb-sync-dev libxcb-randr0-dev libxcb-shm0-dev libxshmfence-dev
  libxrandr-dev libxfixes-dev libxxf86vm-dev libdrm-dev libexpat1-dev
  libpng-dev libtiff-dev libjpeg-dev
)

CHECK_ONLY=0
INSTALL_APT=0
DRY=0
STAGES=()

log()  { printf '[setup_qb2 %s] %s\n' "$(date +%H:%M:%S)" "$*"; }
warn() { printf '[setup_qb2 %s] WARN: %s\n' "$(date +%H:%M:%S)" "$*" >&2; }
die()  { printf '[setup_qb2] ERROR: %s\n' "$1" >&2; exit "${2:-1}"; }
usage(){ sed -n '2,/^set -euo/p' "$SELF" | sed '$d' | sed 's/^# \{0,1\}//'; }

run_cmd() {
  if [ "$DRY" = 1 ]; then
    printf '  [dry-run]'
    printf ' %q' "$@"
    printf '\n'
    return 0
  fi
  "$@"
}

add_stage() {
  local s="$1" cur
  for cur in "${STAGES[@]:-}"; do
    [ "$cur" = "$s" ] && return 0
  done
  STAGES+=("$s")
}

while [ $# -gt 0 ]; do
  case "$1" in
    --check)           CHECK_ONLY=1; shift ;;
    --phase1)          for s in host python images weights kitscenes verify; do add_stage "$s"; done; shift ;;
    --phase2)          for s in host python images weights ttraster carla-bin verify; do add_stage "$s"; done; shift ;;
    --phase2-fwd)      for s in host python images weights ttraster carla-bin carla-fwd verify; do add_stage "$s"; done; shift ;;
    --all)             for s in host python images weights kitscenes ttraster carla-bin verify; do add_stage "$s"; done; shift ;;
    --stage)           add_stage "${2:?--stage requires a name}"; shift 2 ;;
    --install-apt)     INSTALL_APT=1; shift ;;
    --scenes)          SCENES="${2:?}"; shift 2 ;;
    --jobs)            JOBS="${2:?}"; shift 2 ;;
    --experiments-dir) EXPERIMENTS_DIR="${2:?}"; shift 2 ;;
    --ttaw-home)       TTAW_HOME="${2:?}"; shift 2 ;;
    --data-dir)        TTAW_DATA="${2:?}"; shift 2 ;;
    --config)          CONFIG_FILE="${2:?}"; shift 2 ;;
    --dry-run)         DRY=1; shift ;;
    -h|--help)         usage; exit 0 ;;
    *)                 usage >&2; die "unknown option: $1" 2 ;;
  esac
done

if [ "$CHECK_ONLY" = 0 ] && [ "${#STAGES[@]}" -eq 0 ]; then
  usage
  exit 2
fi

if [ "${#STAGES[@]}" -gt 0 ]; then
  for s in "${STAGES[@]}"; do
    case "$s" in
      host|python|images|weights|kitscenes|ttraster|carla-bin|carla-fwd|verify) ;;
      *) die "unknown stage '$s' (valid: host python images weights kitscenes ttraster carla-bin carla-fwd verify)" 2 ;;
    esac
  done
fi

# Load single-source-of-truth pins from ces-demo/demo-1/config/ces_demo.ini
eval "$(python3 -B "$CONFIG_PY" host --config "$CONFIG_FILE" --shell)"
eval "$(python3 -B "$CONFIG_PY" model vision-pilot --config "$CONFIG_FILE" --shell | sed 's/^MOD_/VP_/')"
eval "$(python3 -B "$CONFIG_PY" model auto-e2e --config "$CONFIG_FILE" --shell | sed 's/^MOD_/AE_/')"

export PATH="$HOME/.local/bin:$PATH"
CES_HOME="$TTAW_HOME/ces-demo"
VENV_TTM="$TTAW_HOME/venv/tt-model"
VENV_KS="$TTAW_HOME/venv/kitscenes"
VENV_CARLA="$TTAW_HOME/venv/carla10"
TT_METAL_DIR="$EXPERIMENTS_DIR/tt-metal"
TT_RASTER_DIR="$EXPERIMENTS_DIR/tt-raster"
MESA_SRC_DIR="$EXPERIMENTS_DIR/refs/mesa"
MESA_BUILD_DIR="$EXPERIMENTS_DIR/mesa-build-llvm"
MESA_PREFIX_DIR="$EXPERIMENTS_DIR/mesa-install-llvm"
CARLA_BIN_DIR="$EXPERIMENTS_DIR/carla-1.0"
CARLA_SRC_ROOT="$EXPERIMENTS_DIR/carla-1.0-src"
CARLA_FWD_PKG="$CARLA_SRC_ROOT/carla/Build/Package/Carla-1.0-Linux-Shipping"

# --------------------------------------------------------------------------- Read-only Audit (--check)
cmd_check() {
  local miss=0
  ok()   { printf '  [ OK ] %-26s %s\n' "$1" "$2"; }
  ms()   { printf '  [MISS] %-26s %s\n' "$1" "$2"; miss=$((miss+1)); }
  nt()   { printf '  [NOTE] %-26s %s\n' "$1" "$2"; }

  echo "=== QuietBox2 CES Demo Clean-State Audit (chip-free) ==="
  echo "  TTAW_HOME=$TTAW_HOME  |  TTAW_DATA=$TTAW_DATA  |  EXPERIMENTS_DIR=$EXPERIMENTS_DIR"

  echo "--- 1. Host & Blackhole Platform ---"
  local kmd_v; kmd_v="$(modinfo -F version tenstorrent 2>/dev/null || cat /sys/module/tenstorrent/version 2>/dev/null || true)"
  [ -n "$kmd_v" ] && ok "tt-kmd" "version $kmd_v (ini pin: $CFG_EXPECT_KMD)" || ms "tt-kmd" "kernel module 'tenstorrent' not loaded"
  local devs=0 i
  for i in 0 1 2 3; do [ -c "/dev/tenstorrent/$i" ] && devs=$((devs+1)); done
  [ "$devs" -ge 4 ] && ok "blackhole-devices" "$devs/4 devices (/dev/tenstorrent/0..3)" || ms "blackhole-devices" "only $devs/4 /dev/tenstorrent/0..3 nodes found"
  if grep -qE '^[^ ]+ /dev/hugepages-1G hugetlbfs ' /proc/mounts; then
    local hp_free hp_tot
    hp_free="$(cat /sys/kernel/mm/hugepages/hugepages-1048576kB/free_hugepages 2>/dev/null || echo 0)"
    hp_tot="$(cat /sys/kernel/mm/hugepages/hugepages-1048576kB/nr_hugepages 2>/dev/null || echo 0)"
    ok "hugepages-1G" "${hp_free}/${hp_tot} free at /dev/hugepages-1G"
  else
    ms "hugepages-1G" "/dev/hugepages-1G not mounted"
  fi
  if docker version --format '{{.Server.Version}}' >/dev/null 2>&1; then
    ok "docker" "server $(docker version --format '{{.Server.Version}}')"
  else
    ms "docker" "Docker daemon unreachable (need real Docker >= $CFG_MIN_DOCKER_MAJOR)"
  fi
  [ -f "$TTAW_HOME/env.local.sh" ] && ok "env.local.sh" "$TTAW_HOME/env.local.sh" || ms "env.local.sh" "run --stage host"
  [ -f "$HOME/.config/tt-raster/host.env" ] && ok "tt-raster host.env" "$HOME/.config/tt-raster/host.env" || ms "tt-raster host.env" "run --stage host"
  command -v uv >/dev/null 2>&1 && ok "uv" "$(uv --version)" || ms "uv" "run --stage python"
  command -v clang-20 >/dev/null 2>&1 && ok "clang-20" "$(clang-20 --version | head -n1)" || nt "clang-20" "needed for --stage ttraster (sudo apt install clang-20 lld-20 llvm-20-dev)"
  command -v glslangValidator >/dev/null 2>&1 && ok "glslangValidator" "present" || nt "glslangValidator" "needed for --stage ttraster (sudo apt install glslang-tools)"

  echo "--- 2. Python Virtual Environments ---"
  [ -x "$VENV_TTM/bin/tt-model" ] && ok "venv/tt-model" "$VENV_TTM/bin/tt-model" || ms "venv/tt-model" "run --stage python"
  [ -x "$VENV_KS/bin/python" ] && ok "venv/kitscenes" "$VENV_KS/bin/python" || ms "venv/kitscenes" "run --stage python"
  [ -x "$VENV_CARLA/bin/python" ] && ok "venv/carla10" "$VENV_CARLA/bin/python" || ms "venv/carla10" "run --stage python"

  echo "--- 3. Docker Images & Network ---"
  docker network inspect "$CFG_NETWORK" >/dev/null 2>&1 && ok "docker-net/$CFG_NETWORK" "present" || ms "docker-net/$CFG_NETWORK" "run --stage images"
  docker image inspect "$VP_IMAGE" >/dev/null 2>&1 && ok "image/vision-pilot" "$VP_IMAGE" || ms "image/vision-pilot" "run --stage images"
  docker image inspect "$AE_IMAGE" >/dev/null 2>&1 && ok "image/auto-e2e" "$AE_IMAGE" || ms "image/auto-e2e" "run --stage images"
  docker image inspect "$CFG_AUTOWARE_IMAGE" >/dev/null 2>&1 && ok "image/autoware" "$CFG_AUTOWARE_IMAGE" || ms "image/autoware" "run --stage images"

  echo "--- 4. Model Weights & Phase 1 KITScenes ---"
  [ -d "$HF_HOME/hub/models--AutowareFoundation--auto_speed" ] && ok "weights/auto_speed" "cached" || ms "weights/auto_speed" "run --stage weights"
  [ -d "$HF_HOME/hub/models--AutowareFoundation--auto_e2e" ] && ok "weights/auto_e2e" "cached" || ms "weights/auto_e2e" "run --stage weights"
  for sc in $SCENES; do
    if [ -f "$TTAW_DATA/ces-kitscenes/$sc/frames.json" ] && [ -f "$TTAW_DATA/ces-kitscenes/$sc/autoe2e_calibration.json" ]; then
      ok "kitscenes/$sc" "$TTAW_DATA/ces-kitscenes/$sc"
    else
      nt "kitscenes/$sc" "not extracted (Phase 1 only; run --stage kitscenes)"
    fi
  done

  echo "--- 5. Phase 2 Graphics Stack (tt-metal + tt-raster + Mesa 26.3.0 + CARLA 1.0) ---"
  [ -f "$TT_METAL_DIR/build_Release/lib/libtt_metal.so" ] && ok "tt-metal" "$TT_METAL_DIR/build_Release" || ms "tt-metal" "run --stage ttraster"
  [ -f "$TT_RASTER_DIR/build/core/libttraster.so" ] && ok "tt-raster" "$TT_RASTER_DIR/build/core/libttraster.so" || ms "tt-raster" "run --stage ttraster"
  [ -f "$MESA_PREFIX_DIR/share/vulkan/icd.d/lvp_icd.x86_64.json" ] && ok "mesa-26.3.0-icd" "$MESA_PREFIX_DIR/share/vulkan/icd.d/lvp_icd.x86_64.json" || ms "mesa-26.3.0-icd" "run --stage ttraster"
  [ -x "$CARLA_BIN_DIR/server/CarlaUnreal.sh" ] && ok "carla-1.0-prebuilt" "$CARLA_BIN_DIR/server" || nt "carla-1.0-prebuilt" "not installed (run --stage carla-bin)"
  if [ -x "$CARLA_FWD_PKG/CarlaUnreal.sh" ]; then
    ok "carla-1.0-fwd-shipping" "$CARLA_FWD_PKG (fast 5+ FPS Town04_Opt + Town05_Opt)"
  else
    nt "carla-1.0-fwd-shipping" "not built (optional full-speed build; run --stage carla-fwd)"
  fi
  [ -f "$CARLA_FWD_PKG/CarlaUnreal/Content/Carla/Maps/OpenDrive/Town05_Opt.xodr" ] || [ -f "$CARLA_BIN_DIR/server/CarlaUnreal/Packs/AdditionalMaps/Content/Maps/OpenDrive/Town05_Opt.xodr" ] \
    && ok "xodr/Town05_Opt" "present" || nt "xodr/Town05_Opt" "run --stage carla-bin or --stage carla-fwd"

  echo "--- 6. Repository Patches ---"
  for pf in tt-raster-ue58-blackhole.patch mesa-26.3.0-lavapipe-ue58-ttraster.patch carla-1.0-forward-shading-ttraster.patch; do
    [ -s "$PATCH_DIR/$pf" ] && ok "patch/$pf" "$(wc -l < "$PATCH_DIR/$pf") lines" || ms "patch/$pf" "missing from $PATCH_DIR"
  done

  echo "=== Audit complete: $miss required item(s) missing ==="
  return 0
}

if [ "$CHECK_ONLY" = 1 ]; then
  cmd_check
  exit 0
fi

# --------------------------------------------------------------------------- Stage 1: host
stage_host() {
  log "=== STAGE: host ==="
  run_cmd mkdir -p "$TTAW_HOME"/{src,venv,logs,run,tmp} "$CES_HOME"/{logs,run,videos} "$TTAW_DATA" "$EXPERIMENTS_DIR" "$HOME/.config/tt-raster"

  # Write ~/ttaw-phase0/env.local.sh if missing (never clobber an existing file)
  if [ ! -f "$TTAW_HOME/env.local.sh" ]; then
    log "writing $TTAW_HOME/env.local.sh"
    if [ "$DRY" = 1 ]; then
      echo "  [dry-run] write $TTAW_HOME/env.local.sh"
    else
      cat >"$TTAW_HOME/env.local.sh" <<EOF
# QuietBox2 machine-local settings for tt-autoware / CES Demo (NOT in git).
export TTAW_HOME="\${TTAW_HOME:-$TTAW_HOME}"
export TTAW_DATA="\${TTAW_DATA:-$TTAW_DATA}"
export AUTOWARE_DATA="\${AUTOWARE_DATA:-\$HOME/autoware_data}"
export EXPERIMENTS_DIR="\${EXPERIMENTS_DIR:-$EXPERIMENTS_DIR}"
export TTAW_CHIP_LOCK="\${TTAW_CHIP_LOCK:-\$TTAW_HOME/ttaw-chip.lock}"

# QuietBox2 host stack pins (TT-KMD $CFG_EXPECT_KMD, p300c FW bundle $CFG_EXPECT_FW)
export TTSERVE_EXPECT_KMD="\${TTSERVE_EXPECT_KMD-$CFG_EXPECT_KMD}"
export TTSERVE_EXPECT_FW="\${TTSERVE_EXPECT_FW-$CFG_EXPECT_FW}"

# Real Docker (/usr/bin/docker) and local user tools (uv, etc.)
export PATH="/usr/bin:\$HOME/.local/bin:\$PATH"

export XDG_RUNTIME_DIR="\${XDG_RUNTIME_DIR:-/run/user/\$(id -u)}"
if [ -z "\${DOCKER_HOST-}" ] && [ -S "/run/user/\$(id -u)/docker.sock" ]; then
  export DOCKER_HOST="unix:///run/user/\$(id -u)/docker.sock"
fi
EOF
    fi
  else
    log "keeping existing $TTAW_HOME/env.local.sh"
  fi

  # Permanent Board 1 (Chip 2 & Chip 3) isolation for tt-raster so it NEVER touches Chip 0/1!
  if [ ! -f "$HOME/.config/tt-raster/host.env" ]; then
    log "writing $HOME/.config/tt-raster/host.env (strict Chip 2 & 3 isolation)"
    if [ "$DRY" = 1 ]; then
      echo "  [dry-run] write $HOME/.config/tt-raster/host.env (TT_RASTER_ALLOWED_NODES=2,3)"
    else
      cat >"$HOME/.config/tt-raster/host.env" <<'EOF'
TT_RASTER_ALLOWED_NODES="2,3"
TT_RASTER_NODE="2"
TT_RASTER_MC_NODES="2,3"
TT_RASTER_POOL="2,3"
EOF
    fi
  else
    log "keeping existing $HOME/.config/tt-raster/host.env"
  fi

  if [ "$INSTALL_APT" = 1 ]; then
    log "installing Ubuntu 24.04 system build & graphics packages via sudo apt-get"
    run_cmd sudo apt-get update
    run_cmd sudo apt-get install -y "${APT_PACKAGES[@]}"
    if [ ! -f /etc/udev/rules.d/50-tenstorrent.rules ]; then
      log "installing /etc/udev/rules.d/50-tenstorrent.rules (0666 permissions for Docker)"
      if [ "$DRY" = 1 ]; then
        echo "  [dry-run] sudo tee /etc/udev/rules.d/50-tenstorrent.rules && sudo udevadm control --reload-rules"
      else
        sudo tee /etc/udev/rules.d/50-tenstorrent.rules >/dev/null <<'EOF'
SUBSYSTEM=="tenstorrent", MODE="0666"
SUBSYSTEM=="tenstorrent", ATTRS{device}=="0x401e", ATTR{tt_asic_id}=="?*", SYMLINK+="tenstorrent/by-id/wormhole-%s{tt_asic_id}"
SUBSYSTEM=="tenstorrent", ATTRS{device}=="0xb140", ATTR{tt_asic_id}=="?*", SYMLINK+="tenstorrent/by-id/blackhole-%s{tt_asic_id}"
EOF
        sudo udevadm control --reload-rules && sudo udevadm trigger
      fi
    fi
    if [ ! -f /etc/sysctl.d/99-ttaw-dds.conf ]; then
      log "installing /etc/sysctl.d/99-ttaw-dds.conf (CycloneDDS receive buffer)"
      if [ "$DRY" = 1 ]; then
        echo "  [dry-run] sudo tee /etc/sysctl.d/99-ttaw-dds.conf && sudo sysctl --system"
      else
        printf 'net.core.rmem_max=2147483647\n' | sudo tee /etc/sysctl.d/99-ttaw-dds.conf >/dev/null
        sudo sysctl --system >/dev/null
      fi
    fi
  else
    log "skipping sudo apt/udev/sysctl changes (pass --install-apt on a fresh Ubuntu 24.04 machine)"
  fi
}

# --------------------------------------------------------------------------- Stage 2: python
stage_python() {
  log "=== STAGE: python (uv + tt-model, kitscenes, carla10 venvs) ==="
  if ! command -v uv >/dev/null 2>&1; then
    log "installing uv -> ~/.local/bin/uv"
    if [ "$DRY" = 1 ]; then
      echo "  [dry-run] curl -LsSf https://astral.sh/uv/install.sh | sh"
    else
      curl -LsSf https://astral.sh/uv/install.sh | sh
      export PATH="$HOME/.local/bin:$PATH"
    fi
  fi

  # 1) tt-model-manager venv (pinned commit 0ca9e40)
  local ttm_src="$TTAW_HOME/src/tt-model-manager"
  if [ ! -d "$ttm_src/.git" ]; then
    run_cmd git clone "$TTM_REPO_URL" "$ttm_src"
  fi
  if [ "$DRY" = 1 ]; then
    echo "  [dry-run] git -C $ttm_src checkout --detach $TTM_COMMIT"
    echo "  [dry-run] UV_PROJECT_ENVIRONMENT=$VENV_TTM uv sync --frozen --python 3.12 --directory $ttm_src"
  else
    if [ "$(git -C "$ttm_src" rev-parse HEAD)" != "$TTM_COMMIT" ]; then
      git -C "$ttm_src" fetch --quiet origin
      git -C "$ttm_src" checkout --quiet --detach "$TTM_COMMIT"
    fi
    if [ ! -x "$VENV_TTM/bin/tt-model" ]; then
      UV_PROJECT_ENVIRONMENT="$VENV_TTM" uv sync --frozen --python 3.12 --directory "$ttm_src"
    else
      log "venv/tt-model already installed ($("$VENV_TTM/bin/tt-model" --version 2>/dev/null || echo ok))"
    fi
  fi

  # 2) kitscenes venv (Python 3.12: kitscenes, cv2, scipy, huggingface_hub, pyarrow, rosbags)
  if [ ! -x "$VENV_KS/bin/python" ]; then
    run_cmd uv venv --python 3.12 "$VENV_KS"
    run_cmd uv pip install --python "$VENV_KS/bin/python" \
      "kitscenes==0.2.0" "numpy" "scipy" "opencv-python-headless" \
      "huggingface-hub" "pyarrow" "pyyaml" "pillow" "rosbags" "tqdm" "requests"
  else
    log "venv/kitscenes already installed"
  fi

  # 3) carla10 host helper venv (Python 3.12: numpy, cv2, pillow; carla wheel installed in carla-bin stage)
  if [ ! -x "$VENV_CARLA/bin/python" ]; then
    run_cmd uv venv --python 3.12 "$VENV_CARLA"
    run_cmd uv pip install --python "$VENV_CARLA/bin/python" \
      "numpy" "opencv-python-headless" "pillow"
  else
    log "venv/carla10 already installed"
  fi
}

# --------------------------------------------------------------------------- Stage 3: images
stage_images() {
  log "=== STAGE: images (VisionPilot + AutoE2E + Autoware Humble 2.0.0 + Docker network) ==="
  if [ "$DRY" = 0 ]; then
    docker version >/dev/null 2>&1 || die "Docker daemon unreachable"
  fi

  # Create shared bridge network `ttaw`
  if [ "$DRY" = 1 ]; then
    echo "  [dry-run] docker network create $CFG_NETWORK (if missing)"
  elif ! docker network inspect "$CFG_NETWORK" >/dev/null 2>&1; then
    docker network create "$CFG_NETWORK"
  fi

  # Pull VisionPilot & AutoE2E OCI images at exact pinned revisions via tt-model
  local ttm_bin="$VENV_TTM/bin/tt-model"
  pull_tt_model() {
    local repo="$1" rev="$2" expected_img="$3"
    if [ "$DRY" = 0 ] && docker image inspect "$expected_img" >/dev/null 2>&1; then
      log "image already loaded: $expected_img"
      return 0
    fi
    log "pulling $repo @ $rev (downloads ~3.2 GB OCI layers + docker load)"
    run_cmd "$ttm_bin" pull --no-update-check --revision "$rev" "$repo"
  }
  pull_tt_model "$VP_REPO" "$VP_REVISION" "$VP_IMAGE"
  pull_tt_model "$AE_REPO" "$AE_REVISION" "$AE_IMAGE"

  # Pull Autoware ROS 2 Humble 2.0.0 image (~12 GB download, ~36 GB uncompressed)
  if [ "$DRY" = 0 ] && docker image inspect "$CFG_AUTOWARE_IMAGE" >/dev/null 2>&1; then
    log "image already present: $CFG_AUTOWARE_IMAGE"
  else
    log "pulling $CFG_AUTOWARE_IMAGE (~12 GB download)"
    run_cmd docker pull "$CFG_AUTOWARE_IMAGE"
  fi
}

# --------------------------------------------------------------------------- Stage 4: weights
stage_weights() {
  log "=== STAGE: weights (prefetch HuggingFace weights into $HF_HOME, chip-free) ==="
  local py="$VENV_KS/bin/python"
  if [ "$DRY" = 1 ]; then
    echo "  [dry-run] $py prefetch: $VP_WEIGHTS_REPO@$VP_WEIGHTS_REVISION, changh95/auto_steer-p150, changh95/auto_drive-p150, $AE_WEIGHTS_REPO@$AE_WEIGHTS_REVISION (models/kitscenes-epoch-5/*)"
    return 0
  fi
  [ -x "$py" ] || die "venv/kitscenes missing ($py); run --stage python first"
  HF_HOME="$HF_HOME" "$py" - "$VP_WEIGHTS_REPO" "$VP_WEIGHTS_REVISION" "$AE_WEIGHTS_REPO" "$AE_WEIGHTS_REVISION" <<'PYEOF'
import sys
from huggingface_hub import snapshot_download

vp_w_repo, vp_w_rev, ae_w_repo, ae_w_rev = sys.argv[1:5]
targets = [
    (vp_w_repo, vp_w_rev, ["models/autospeed_2_fp32.onnx", "*.json", "*.yaml"]),
    ("changh95/auto_steer-p150", None, ["weights/*"]),
    ("changh95/auto_drive-p150", None, ["weights/*"]),
    (ae_w_repo, ae_w_rev, ["models/kitscenes-epoch-5/*"]),
]
for repo, rev, pats in targets:
    print(f"[weights] prefetch {repo} (rev={rev or 'main'}) patterns={pats}", flush=True)
    path = snapshot_download(repo_id=repo, revision=rev, allow_patterns=pats)
    print(f"[weights]   -> {path}", flush=True)
PYEOF
}

# --------------------------------------------------------------------------- Stage 5: kitscenes (Phase 1)
stage_kitscenes() {
  log "=== STAGE: kitscenes (Phase 1: AutoE2E v3.5 val shards + KITScenes Multimodal + prepare_kitscenes.py) ==="
  local py="$VENV_KS/bin/python"
  local val_dir="$TTAW_DATA/auto_e2e/hf_kitscenes_val"
  local ks_dir="$TTAW_DATA/kitscenes"
  local out_dir="$TTAW_DATA/ces-kitscenes"
  run_cmd mkdir -p "$val_dir" "$ks_dir" "$out_dir"

  # 1) Download AutoE2E v3.5 preprocessed validation shards for default scenes (public HF repo AutowareFoundation/auto_e2e)
  if [ "$DRY" = 1 ]; then
    echo "  [dry-run] download AutoE2E v3.5 val shards from $AE_WEIGHTS_REPO@$AE_WEIGHTS_REVISION -> $val_dir"
    echo "  [dry-run] download KITScenes Multimodal scenes ($SCENES) into $ks_dir (requires gated HF auth)"
    echo "  [dry-run] $py $SCRIPT_DIR/prepare_kitscenes.py --kitscenes-root $ks_dir --autoe2e-val-root $val_dir --out $out_dir --scenes $SCENES"
    return 0
  fi
  [ -x "$py" ] || die "venv/kitscenes missing ($py); run --stage python first"

  HF_HOME="$HF_HOME" "$py" - "$AE_WEIGHTS_REPO" "$AE_WEIGHTS_REVISION" "$val_dir" <<'PYEOF'
import json, shutil, sys
from pathlib import Path
from huggingface_hub import hf_hub_download

repo, rev, dst_s = sys.argv[1:4]
dst = Path(dst_s)
prefix = "datasets/kitscenes-val"
files = [
    "README.md",
    "source_inventory.json",
    "v3.5/shards/manifest.json",
    "v3.5/geo/sample_pose.parquet",
    "v3.5/geo/summary.json",
    "v3.5/geo/episode_paths/ba826f49-37df-54f1-1f9e-b3df77208a5d.f64",
    "v3.5/geo/episode_paths/d96782f8-760b-8970-bfad-2a3552d207a4.f64",
    "v3.5/rig/b0fba525642fe9aa79e6b204c631c59a8a35cc668b40def2b2c45074359896a.json",
    "v3.5/rig/c9994fbf27e97a35a0dccf147dc21317b06a3c15d4f24d713f38fe312ca5160f.json",
    "v3.5/rig/ff7312b9877c486aeb9a088506547cfe531d8b39724be18f5f1970dc0f002341.json",
    "v3.5/shards/part-136e2609ba11bd64-train-000000.tar",
    "v3.5/pool/part-136e2609ba11bd64/frame_pool.tar",
    "v3.5/shards/part-d646a7f28b51e27f-train-000000.tar",
    "v3.5/pool/part-d646a7f28b51e27f/frame_pool.tar",
]
for rel in files:
    out_p = dst / rel
    if out_p.is_file() and out_p.stat().st_size > 0:
        continue
    out_p.parent.mkdir(parents=True, exist_ok=True)
    try:
        cached = hf_hub_download(repo_id=repo, revision=rev, filename=f"{prefix}/{rel}")
        shutil.copy2(cached, out_p)
        print(f"[kitscenes-val] {rel} ({out_p.stat().st_size / 1e6:.2f} MB)", flush=True)
    except Exception as exc:
        if "rig/" in rel:
            continue  # optional rig metadata filename
        raise RuntimeError(f"failed to fetch {prefix}/{rel} from {repo}@{rev}: {exc}") from exc

pmap = {
    "part-136e2609ba11bd64": ["ba826f49-37df-54f1-1f9e-b3df77208a5d"],
    "part-d646a7f28b51e27f": ["d96782f8-760b-8970-bfad-2a3552d207a4"],
}
pmap_p = dst / "partition_scenes.json"
if not pmap_p.is_file():
    pmap_p.write_text(json.dumps(pmap, indent=2) + "\n", encoding="utf-8")
PYEOF

  # 2) Raw KITScenes Multimodal v2.0.0 scenes (gated dataset on HuggingFace: KIT-MRT/KITScenes-Multimodal)
  local need_ks=0 sc
  for sc in $SCENES; do
    [ -f "$out_dir/$sc/frames.json" ] || need_ks=1
  done
  if [ "$need_ks" = 1 ]; then
    if [ ! -d "$ks_dir/data" ]; then
      log "downloading raw KITScenes Multimodal scenes ($SCENES) into $ks_dir (requires HF gated access to KIT-MRT/KITScenes-Multimodal)"
      "$VENV_KS/bin/kitscenes" download "$ks_dir" --scenes $SCENES --components front-camera --no-aerial \
        || die "KITScenes download failed. Accept terms at https://huggingface.co/datasets/KIT-MRT/KITScenes-Multimodal and run 'hf auth login' (or export HF_TOKEN) first."
    fi
    log "preparing synchronized 10 Hz VisionPilot + 2 Hz AutoE2E bundles -> $out_dir"
    "$py" -B "$SCRIPT_DIR/prepare_kitscenes.py" \
      --kitscenes-root "$ks_dir" \
      --autoe2e-val-root "$val_dir" \
      --out "$out_dir" \
      --scenes $SCENES
  else
    log "all requested KITScenes bundles ($SCENES) already exist under $out_dir"
  fi
}

# --------------------------------------------------------------------------- Stage 6: ttraster (Phase 2 graphics)
stage_ttraster() {
  log "=== STAGE: ttraster (tt-metal + patched tt-raster + patched Mesa 26.3.0 lavapipe) ==="
  local p_ttr="$PATCH_DIR/tt-raster-ue58-blackhole.patch"
  local p_mesa="$PATCH_DIR/mesa-26.3.0-lavapipe-ue58-ttraster.patch"
  [ -s "$p_ttr" ] || die "missing patch: $p_ttr"
  [ -s "$p_mesa" ] || die "missing patch: $p_mesa"

  # 1) Clone & build tenstorrent/tt-metal (C++ Release, clang-20, no Python bindings)
  if [ ! -d "$TT_METAL_DIR/.git" ]; then
    log "cloning $TT_METAL_REPO_URL -> $TT_METAL_DIR"
    run_cmd git clone "$TT_METAL_REPO_URL" "$TT_METAL_DIR"
  fi
  if [ "$DRY" = 1 ]; then
    echo "  [dry-run] git -C $TT_METAL_DIR checkout $TT_METAL_COMMIT && git -C $TT_METAL_DIR submodule update --init --recursive"
    echo "  [dry-run] (cd $TT_METAL_DIR && ./build_metal.sh --release --disable-profiler --without-python-bindings --toolchain-path cmake/x86_64-linux-clang-20-libstdcpp-toolchain.cmake)"
  else
    if [ "$(git -C "$TT_METAL_DIR" rev-parse --short=11 HEAD)" != "${TT_METAL_COMMIT:0:11}" ]; then
      git -C "$TT_METAL_DIR" fetch --quiet origin
      git -C "$TT_METAL_DIR" checkout --quiet "$TT_METAL_COMMIT"
    fi
    git -C "$TT_METAL_DIR" submodule update --init --recursive
    if [ ! -f "$TT_METAL_DIR/build_Release/lib/libtt_metal.so" ]; then
      log "building tt-metal Release with clang-20 (~15-25 min cold)"
      (cd "$TT_METAL_DIR" && ./build_metal.sh --release --disable-profiler --without-python-bindings --toolchain-path cmake/x86_64-linux-clang-20-libstdcpp-toolchain.cmake)
    else
      log "tt-metal already built ($TT_METAL_DIR/build_Release)"
    fi
  fi

  # 2) Clone, patch & build changh95/tt-raster
  if [ ! -d "$TT_RASTER_DIR/.git" ]; then
    log "cloning $TT_RASTER_REPO_URL -> $TT_RASTER_DIR"
    run_cmd git clone "$TT_RASTER_REPO_URL" "$TT_RASTER_DIR"
  fi
  if [ "$DRY" = 1 ]; then
    echo "  [dry-run] git -C $TT_RASTER_DIR checkout $TT_RASTER_COMMIT"
    echo "  [dry-run] git -C $TT_RASTER_DIR apply $p_ttr"
    echo "  [dry-run] TT_METAL_HOME=$TT_METAL_DIR $TT_RASTER_DIR/scripts/build.sh -j $JOBS"
  else
    if [ ! -f "$TT_RASTER_DIR/build/core/libttraster.so" ]; then
      if git -C "$TT_RASTER_DIR" apply --reverse --check "$p_ttr" 2>/dev/null; then
        log "tt-raster UE 5.8 Blackhole patch already applied"
      else
        git -C "$TT_RASTER_DIR" checkout --quiet "$TT_RASTER_COMMIT"
        git -C "$TT_RASTER_DIR" apply "$p_ttr"
        log "applied $p_ttr"
      fi
      TT_METAL_HOME="$TT_METAL_DIR" "$TT_RASTER_DIR/scripts/build.sh" -j "$JOBS"
    else
      log "tt-raster already built ($TT_RASTER_DIR/build/core/libttraster.so)"
    fi
  fi

  # 3) Clone Mesa 26.3.0, apply lavapipe UE 5.8 patch + build_mesa.sh --llvm
  if [ ! -d "$MESA_SRC_DIR/.git" ]; then
    run_cmd mkdir -p "$(dirname "$MESA_SRC_DIR")"
    run_cmd git clone --depth 1 --branch "$MESA_TAG" "$MESA_REPO_URL" "$MESA_SRC_DIR"
  fi
  if [ "$DRY" = 1 ]; then
    echo "  [dry-run] git -C $MESA_SRC_DIR apply $p_mesa"
    echo "  [dry-run] TT_RASTER_MESA_SRC=$MESA_SRC_DIR TT_RASTER_MESA_BUILD=$MESA_BUILD_DIR TT_RASTER_MESA_PREFIX=$MESA_PREFIX_DIR $TT_RASTER_DIR/scripts/build_mesa.sh --llvm"
  else
    if git -C "$MESA_SRC_DIR" apply --reverse --check "$p_mesa" 2>/dev/null; then
      log "Mesa 26.3.0 lavapipe UE 5.8 patch already applied"
    else
      git -C "$MESA_SRC_DIR" apply "$p_mesa"
      log "applied $p_mesa"
    fi
    if [ ! -f "$MESA_PREFIX_DIR/share/vulkan/icd.d/lvp_icd.x86_64.json" ]; then
      TT_RASTER_MESA_SRC="$MESA_SRC_DIR" \
      TT_RASTER_MESA_BUILD="$MESA_BUILD_DIR" \
      TT_RASTER_MESA_PREFIX="$MESA_PREFIX_DIR" \
      "$TT_RASTER_DIR/scripts/build_mesa.sh" --llvm
    else
      log "Mesa 26.3.0 already installed ($MESA_PREFIX_DIR)"
    fi
  fi
}

# --------------------------------------------------------------------------- Stage 7: carla-bin (Phase 2 prebuilt)
stage_carla_bin() {
  log "=== STAGE: carla-bin (Official CARLA 1.0 + AdditionalMaps + Python wheels) ==="
  local dl_dir="$CARLA_BIN_DIR/downloads"
  local srv_dir="$CARLA_BIN_DIR/server"
  run_cmd mkdir -p "$dl_dir" "$srv_dir"

  if [ ! -f "$dl_dir/CARLA_1.0.tar.gz" ]; then
    log "downloading CARLA_1.0.tar.gz (~14 GB)"
    run_cmd curl -fL -C - -o "$dl_dir/CARLA_1.0.tar.gz.part" "$CARLA_BIN_URL"
    run_cmd mv -f "$dl_dir/CARLA_1.0.tar.gz.part" "$dl_dir/CARLA_1.0.tar.gz"
  else
    log "CARLA_1.0.tar.gz already downloaded"
  fi
  if [ ! -f "$dl_dir/AdditionalMaps_1.0.tar.gz" ]; then
    log "downloading AdditionalMaps_1.0.tar.gz (~6.4 GB)"
    run_cmd curl -fL -C - -o "$dl_dir/AdditionalMaps_1.0.tar.gz.part" "$CARLA_MAPS_URL"
    run_cmd mv -f "$dl_dir/AdditionalMaps_1.0.tar.gz.part" "$dl_dir/AdditionalMaps_1.0.tar.gz"
  else
    log "AdditionalMaps_1.0.tar.gz already downloaded"
  fi

  if [ ! -x "$srv_dir/CarlaUnreal.sh" ]; then
    log "extracting CARLA_1.0.tar.gz -> $srv_dir"
    run_cmd tar -xzf "$dl_dir/CARLA_1.0.tar.gz" -C "$srv_dir"
  fi
  if [ ! -f "$srv_dir/CarlaUnreal/Packs/AdditionalMaps/Content/Maps/OpenDrive/Town04_Opt.xodr" ]; then
    log "extracting AdditionalMaps_1.0.tar.gz -> $srv_dir"
    run_cmd tar -xzf "$dl_dir/AdditionalMaps_1.0.tar.gz" -C "$srv_dir"
  fi

  # Install host Python 3.12 CARLA wheel into venv/carla10
  local whl312="$srv_dir/PythonAPI/carla/dist/carla-1.0-cp312-cp312-linux_x86_64.whl"
  if [ "$DRY" = 1 ]; then
    echo "  [dry-run] uv pip install --python $VENV_CARLA/bin/python $whl312"
  elif [ -f "$whl312" ] && [ -x "$VENV_CARLA/bin/python" ]; then
    uv pip install --python "$VENV_CARLA/bin/python" "$whl312"
  fi
}

# --------------------------------------------------------------------------- Stage 8: carla-fwd (Phase 2 Forward-Shading Shipping)
stage_carla_fwd() {
  log "=== STAGE: carla-fwd (CARLA 1.0 Forward-Shading Shipping: Town04_Opt + Town05_Opt, 5+ FPS) ==="
  local p_carla="$PATCH_DIR/carla-1.0-forward-shading-ttraster.patch"
  [ -s "$p_carla" ] || die "missing patch: $p_carla"
  local ue_dir="$CARLA_SRC_ROOT/UnrealEngine5_carla"
  local carla_dir="$CARLA_SRC_ROOT/carla"
  local content_dir="$carla_dir/Unreal/CarlaUnreal/Content/Carla"
  run_cmd mkdir -p "$CARLA_SRC_ROOT"

  if [ "$DRY" = 1 ]; then
    echo "  [dry-run] git clone --depth 1 -b $CARLA_UE5_BRANCH $CARLA_UE5_REPO_URL $ue_dir  (needs Epic-linked GitHub auth)"
    echo "  [dry-run] (cd $ue_dir && ./Setup.sh && ./GenerateProjectFiles.sh && make -j $JOBS)"
    echo "  [dry-run] git clone --depth 1 -b $CARLA_SRC_TAG $CARLA_SRC_REPO_URL $carla_dir"
    echo "  [dry-run] git clone --depth 1 -b $CARLA_CONTENT_BRANCH $CARLA_CONTENT_REPO_URL $content_dir (git-lfs pull Town04_Opt + Town05_Opt + fast UE4 vehicles)"
    echo "  [dry-run] git -C $carla_dir apply $p_carla"
    echo "  [dry-run] cmake -S $carla_dir -B $carla_dir/Build -G Ninja -DCARLA_UNREAL_ENGINE_PATH=$ue_dir -DBUILD_PYTHON_API=OFF -DENABLE_ROS2=OFF -DCARLA_MAPS_TO_COOK='$CARLA_COOK_MAPS'"
    echo "  [dry-run] cmake --build $carla_dir/Build --target carla-unreal-package-shipping -j $JOBS"
    echo "  [dry-run] copy PythonAPI/carla/dist/*.whl + Town04_Opt.xodr + Town05_Opt.xodr into $CARLA_FWD_PKG"
    return 0
  fi

  # 1) UnrealEngine 5.8 CARLA fork
  if [ ! -d "$ue_dir/.git" ]; then
    log "cloning $CARLA_UE5_REPO_URL ($CARLA_UE5_BRANCH) -> $ue_dir"
    git clone --depth 1 -b "$CARLA_UE5_BRANCH" "$CARLA_UE5_REPO_URL" "$ue_dir" \
      || die "Failed to clone CarlaUnreal/UnrealEngine. Link your GitHub account to Epic Games (https://www.unrealengine.com/en-US/ue-on-github)."
  fi
  if [ ! -x "$ue_dir/Engine/Binaries/Linux/UnrealEditor" ]; then
    log "building UnrealEngine 5.8 (-j $JOBS; ~60-90 min cold)"
    (cd "$ue_dir" && ./Setup.sh && ./GenerateProjectFiles.sh && make -j "$JOBS")
  else
    log "UnrealEngine 5.8 already built ($ue_dir)"
  fi

  # 2) CARLA 1.0 source + content + Forward-Shading patch
  if [ ! -d "$carla_dir/.git" ]; then
    git clone --depth 1 -b "$CARLA_SRC_TAG" "$CARLA_SRC_REPO_URL" "$carla_dir"
  fi
  if [ ! -d "$content_dir/.git" ]; then
    GIT_LFS_SKIP_SMUDGE=1 git clone --depth 1 -b "$CARLA_CONTENT_BRANCH" "$CARLA_CONTENT_REPO_URL" "$content_dir"
    git -C "$content_dir" lfs pull --include="Maps/Town04_Opt*,Maps/Town05_Opt*,Maps/OpenDrive/Town04_Opt.xodr,Maps/OpenDrive/Town05_Opt.xodr,Blueprints/**,Static/**,Vehicles/**,Materials/**,Textures/**"
  fi
  if git -C "$carla_dir" apply --reverse --check "$p_carla" 2>/dev/null; then
    log "CARLA 1.0 Forward-Shading patch already applied"
  else
    git -C "$carla_dir" apply "$p_carla"
    log "applied $p_carla"
  fi

  # 3) Configure & cook Shipping package with Town04_Opt + Town05_Opt
  if [ ! -x "$CARLA_FWD_PKG/CarlaUnreal.sh" ]; then
    local ue_cc="$ue_dir/Engine/Extras/ThirdPartyNotUE/SDKs/HostLinux/Linux_x64/v26_clang-20.1.8-rockylinux8/x86_64-unknown-linux-gnu/bin/clang"
    local ue_cxx="${ue_cc}++"
    cmake -S "$carla_dir" -B "$carla_dir/Build" -G Ninja \
      -DCMAKE_BUILD_TYPE=RelWithDebInfo \
      -DCMAKE_C_COMPILER="$ue_cc" \
      -DCMAKE_CXX_COMPILER="$ue_cxx" \
      -DCARLA_UNREAL_ENGINE_PATH="$ue_dir" \
      -DBUILD_CARLA_UNREAL=ON \
      -DBUILD_PYTHON_API=OFF \
      -DENABLE_ROS2=OFF \
      -DCARLA_MAPS_TO_COOK="$CARLA_COOK_MAPS"
    cmake --build "$carla_dir/Build" --target carla-unreal-package-shipping -j "$JOBS"
  else
    log "Forward-Shading Shipping package already exists: $CARLA_FWD_PKG"
  fi

  # 4) Ensure PythonAPI wheels + OpenDRIVE .xodr maps are placed inside Shipping package
  mkdir -p "$CARLA_FWD_PKG/PythonAPI/carla/dist" "$CARLA_FWD_PKG/CarlaUnreal/Content/Carla/Maps/OpenDrive"
  if [ -d "$CARLA_BIN_DIR/server/PythonAPI/carla/dist" ]; then
    cp -n "$CARLA_BIN_DIR/server/PythonAPI/carla/dist/"carla-1.0-*.whl "$CARLA_FWD_PKG/PythonAPI/carla/dist/" 2>/dev/null || true
  fi
  for xmap in Town04_Opt Town05_Opt; do
    for src_x in \
      "$content_dir/Maps/OpenDrive/${xmap}.xodr" \
      "$CARLA_BIN_DIR/server/CarlaUnreal/Packs/AdditionalMaps/Content/Maps/OpenDrive/${xmap}.xodr"; do
      if [ -f "$src_x" ] && [ ! -f "$CARLA_FWD_PKG/CarlaUnreal/Content/Carla/Maps/OpenDrive/${xmap}.xodr" ]; then
        cp "$src_x" "$CARLA_FWD_PKG/CarlaUnreal/Content/Carla/Maps/OpenDrive/${xmap}.xodr"
      fi
    done
  done
}

# --------------------------------------------------------------------------- Stage 9: verify
stage_verify() {
  log "=== STAGE: verify (chip-free config, unit tests, and launcher dry-runs) ==="
  local py="${VENV_KS}/bin/python"
  [ -x "$py" ] || py="python3"
  run_cmd python3 -B "$CONFIG_PY" check --config "$CONFIG_FILE"
  run_cmd "$py" -B "$CES_ROOT/tests/test_ces_demo.py"
  run_cmd "$py" -B "$CES_ROOT/tests/test_phase2_carla.py"
  run_cmd bash "$SCRIPT_DIR/ces_serve.sh" start all --dry-run
  run_cmd bash "$SCRIPT_DIR/run_ces_demo.sh" --booth --dry-run
  run_cmd bash "$SCRIPT_DIR/run_ces_phase2.sh" --booth --dry-run
  if [ "$DRY" = 0 ]; then
    cmd_check
  fi
}

# --------------------------------------------------------------------------- Execute selected stages
log "Starting QuietBox2 CES Demo setup (stages: ${STAGES[*]}, dry_run=$DRY, jobs=$JOBS)"
for s in "${STAGES[@]}"; do
  case "$s" in
    host)      stage_host ;;
    python)    stage_python ;;
    images)    stage_images ;;
    weights)   stage_weights ;;
    kitscenes) stage_kitscenes ;;
    ttraster)  stage_ttraster ;;
    carla-bin) stage_carla_bin ;;
    carla-fwd) stage_carla_fwd ;;
    verify)    stage_verify ;;
  esac
done
log "Done! Next steps on QuietBox2 (with chips idle):"
log "  1) Start Chip 0 & Chip 1 servers:  ces-demo/demo-1/scripts/ces_serve.sh start all --wait 1500"
log "  2) Phase 1 (KITScenes):            DISPLAY=:0 ces-demo/demo-1/scripts/run_ces_demo.sh --booth --size 2560x1440"
log "  3) Phase 2 (CARLA 1.0 4-Chip):     DISPLAY=:0 ces-demo/demo-1/scripts/run_ces_phase2.sh --booth --driver dual-ego --map Town05_Opt --traffic 60 --postprocess --unload-foliage --cam-preset fast --quality-level Low --size 2560x1440"
