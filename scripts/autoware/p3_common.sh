#!/usr/bin/env bash
# p3_common.sh - helpers shared by the Phase 3 scripts (replay_cp.sh, run_logging_p3.sh, record_sample_cloud.sh). Source it AFTER sim_common.sh (source it, do not run it).
# They all use the sim_common.sh conventions: SIM_NAME (container), SIM_WS (workspace), SIM_RUN_DIR (host output dir) and SIM_RUN_CDIR (the same directory in the container),
# sim_exec, SIM_GPU. Nothing here starts or stops a container.
# shellcheck shell=bash

P3_GPUS_PID=""

# p3_tt_health URL PROFILE   GET /health and /info of the TT server FROM INSIDE the container (the server name resolves on the docker network ttaw only there).
#   Writes $SIM_RUN_DIR/tt_health.txt and tt_info.json. Returns 0 only when /health says status ok and model centerpoint-p150 and /info says variant = PROFILE.
p3_tt_health() {
  sim_exec python3 -c 'import json, sys, urllib.request
base = sys.argv[1].rstrip("/"); profile = sys.argv[2]; out = sys.argv[3]
op = urllib.request.build_opener(urllib.request.ProxyHandler({}))
ok = True
try:
    h = json.loads(op.open(base + "/health", timeout=5).read().decode())
    print("GET /health -> %s" % json.dumps(h)[:300])
    ok = ok and h.get("status") == "ok" and h.get("model") == "centerpoint-p150"
    i = json.loads(op.open(base + "/info", timeout=5).read().decode())
    print("GET /info -> variant %r (wanted %r), keys %s" % (i.get("variant"), profile, sorted(i)[:12]))
    ok = ok and i.get("variant") == profile
    json.dump(i, open(out + "/tt_info.json", "w"), indent=1)
except Exception as exc:
    print("%s: %s" % (type(exc).__name__, exc)); ok = False
sys.exit(0 if ok else 1)' "$1" "$2" "$SIM_RUN_CDIR" </dev/null >"$SIM_RUN_DIR/tt_health.txt" 2>&1
}

# p3_gpu_sampler_start   every 3 s: the compute apps the HOST sees and the host pids of the container, to $SIM_RUN_DIR/gpu_apps_host.txt (the GPU-hidden evidence
#   from the host side: no compute pid of the container may ever appear). Sets P3_GPUS_PID; stop it with p3_gpu_sampler_stop.
p3_gpu_sampler_start() {
  ( while :; do
      apps="$(nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader 2>&1 | tr '\n' ';')"
      pids="$(docker top "$SIM_NAME" -eo pid 2>/dev/null | tail -n +2 | tr -d ' ' | tr '\n' ' ')"
      echo "$(date +%s) apps: ${apps:-none} | container_pids: ${pids:-none}"
      sleep 3
    done ) >"$SIM_RUN_DIR/gpu_apps_host.txt" 2>&1 &
  P3_GPUS_PID=$!
}
p3_gpu_sampler_stop() {
  if [ -n "$P3_GPUS_PID" ]; then kill "$P3_GPUS_PID" 2>/dev/null; wait "$P3_GPUS_PID" 2>/dev/null; P3_GPUS_PID=""; fi
  return 0
}

# p3_cp_provenance   the CenterPoint block of provenance.txt (to stdout): the state of the package in the workspace (a patched worktree is the TT variant), the
#   overlay fingerprint row, the patch checksums and the sha256 of the installed node and libraries, i.e. what actually runs. Read-only git, no index lock.
p3_cp_provenance() {
  echo "CenterPoint package in the workspace (a patched worktree is the TT variant; read-only git, no index lock):"
  local cpd="$SIM_WS/src/universe/autoware_universe/perception/autoware_lidar_centerpoint" gl
  if [ -d "$cpd" ] && git -C "$cpd" rev-parse --show-toplevel >/dev/null 2>&1; then
    gl="$(git -C "$cpd" rev-parse --show-toplevel)"
    echo "  universe HEAD: $(GIT_OPTIONAL_LOCKS=0 git -C "$gl" rev-parse HEAD 2>&1)"
    echo "  files changed or new below perception/autoware_lidar_centerpoint: $(GIT_OPTIONAL_LOCKS=0 git -C "$gl" status --porcelain -- perception/autoware_lidar_centerpoint 2>/dev/null | wc -l)"
    GIT_OPTIONAL_LOCKS=0 git -C "$gl" status --porcelain -- perception/autoware_lidar_centerpoint 2>/dev/null | sed 's/^/    /'
    echo "  sha256 of 'git diff HEAD' for the package: $(GIT_OPTIONAL_LOCKS=0 git -C "$gl" diff HEAD -- perception/autoware_lidar_centerpoint 2>/dev/null | sha256sum | cut -d' ' -f1)"
  else echo "  (no git checkout of the package under $SIM_WS/src; install prefix below)"; fi
  [ ! -f "$SIM_WS/overlay_fingerprint.txt" ] || { echo "  overlay_fingerprint row:"; grep -E $'^pkg\tautoware_lidar_centerpoint\t' "$SIM_WS/overlay_fingerprint.txt" | sed 's/^/    /'; }
  [ ! -f "$SIM_WS/overlay_patch.sha256" ] || { echo "  overlay_patch_sha256:"; sed 's/^/    /' "$SIM_WS/overlay_patch.sha256"; }
  echo "  installed node and library sha256 (what actually runs):"
  sim_exec bash -c 'cd "$(ros2 pkg prefix autoware_lidar_centerpoint)" && sha256sum lib/autoware_lidar_centerpoint/autoware_lidar_centerpoint_node lib/libautoware_lidar_centerpoint*.so lib/*/libautoware_lidar_centerpoint*.so 2>/dev/null | sed "s/^/    /"' </dev/null 2>&1
}

# p3_scripts_provenance FILES...   sha256 of the named files of this scripts dir, the tree sha256 and the git state (a frozen copy is not inside a checkout)
p3_scripts_provenance() {
  echo "scripts dir: $SIM_SCRIPT_DIR"
  echo "scripts sha256 of the files this run uses:"
  (cd "$SIM_SCRIPT_DIR" && sha256sum "$@" run.sh sim_common.sh p3_common.sh cyclonedds_ttaw_unicast.xml ../env.sh 2>&1 | sed 's/^/  /')
  echo "scripts tree sha256 (sorted sha256 list of every file below the scripts dir): $(cd "$SIM_SCRIPT_DIR" && find . -type f -not -path '*/__pycache__/*' -print0 | sort -z | xargs -0 sha256sum | sha256sum | cut -d' ' -f1)"
  if git -C "$SIM_SCRIPT_DIR" rev-parse --show-toplevel >/dev/null 2>&1; then
    echo "git: HEAD $(git -C "$SIM_SCRIPT_DIR" rev-parse HEAD 2>&1), uncommitted changes below the scripts dir: $(git -C "$SIM_SCRIPT_DIR" status --porcelain -- . 2>/dev/null | wc -l) file(s) (a live checkout, not a frozen copy)"
  else echo "git: the scripts dir is not inside a git checkout (a frozen copy)"; fi
}

# p3_stock_param_path   (inside the container) the stock autoware_perception_config centerpoint_common.param.yaml
p3_stock_param_cmd='echo "$(ros2 pkg prefix --share autoware_perception_config 2>/dev/null | tail -1)/config/object_recognition/detection/lidar_model/centerpoint_common.param.yaml"'
