#!/usr/bin/env bash
# install_tt_tooling.sh - Phase 0 / T1: install the Tenstorrent serving tooling and pull the TT model images.
#
# What it does (idempotent; every step is a no-op when already satisfied; it never opens the chip):
#   1. Clone tenstorrent/tt-model-manager (anonymous https) and check out the pinned commit.
#   2. Create an isolated venv with uv and install tt-model editable from the repo's uv.lock (--frozen).
#   3. Create a SECOND isolated venv with the `tt` CLI (PyPI package "tenstorrent"). Only --version and --help
#      are run; `tt update` (sudo, flashes firmware/KMD) is never run.
#   4. `tt-model pull` the container packages (default: diffusion-planner-p150, centerpoint-p150). This loads
#      the prebuilt OCI image into the local Docker daemon. Weights are NOT fetched here (`tt-model serve`
#      prefetches them from the AutowareFoundation HF repos into the HF cache on first serve).
#   5. Verify: docker image tags/ids vs the package manifest and vs build_info.json, then record the result.
#
# Prerequisites (not installed by this script): Docker >= 25 reachable without sudo (rootless is fine), uv,
# git, curl, network. The `docker` that tt-model finds on PATH must be the real Docker, not a podman shim:
# put it first on PATH / set DOCKER_HOST in ${TTAW_HOME}/env.local.sh (sourced by scripts/env.sh).
#
# Usage:
#   scripts/tt/install_tt_tooling.sh [options]
#     --models "a/b c/d"   container packages to pull (default: changh95/diffusion-planner-p150
#                          changh95/centerpoint-p150; also available: changh95/bevformer-p150,
#                          changh95/meteor-p150, changh95/METEOR-2-p150, changh95/auto_steer-p150,
#                          changh95/auto_speed-p150, changh95/auto_drive-p150)
#     --skip-cli           do not install the `tt` CLI venv
#     --skip-pull          install tooling only, do not pull images
#     --force-pull         re-pull even if the image is already loaded and matches the manifest
#     --print-argv         also save `tt-model serve --print` docker argv for every model/profile
#     -h | --help          this text
#
# Environment overrides (defaults in parentheses):
#   TTAW_HOME            work root (~/ttaw-phase0); venvs in $TTAW_HOME/venv, sources in $TTAW_HOME/src,
#                        logs in $TTAW_HOME/logs, state in $TTAW_HOME/run
#   TTM_COMMIT           tt-model-manager commit (0ca9e4001e81e14504a12a4f398ad1858b92d137, the commit tt-cli's
#                        supplement.toml pins as golden_version)
#   TTM_REPO_URL         (https://github.com/tenstorrent/tt-model-manager)
#   TT_CLI_VERSION       PyPI "tenstorrent" version (1.2.2)
#   TTAW_PY              Python for both venvs (3.12; uv fetches it if absent)
#   TTAW_MODEL_REVISIONS space-separated repo@sha pins; a model listed here is pulled at that HF revision
#                        (default: the verified revisions, changh95/diffusion-planner-p150@356a2f08dba8ad0dce820ddcb7057e0fda1c6d7b
#                        changh95/centerpoint-p150@5995f578411912bc0da0acef95875101d3f0b7f6 and changh95/bevdet-p150@f9463c446e1544a81887156e2df784561d34e84e; set it to "" to follow
#                        the Hub main instead. The verify step prints the revision that was actually pulled and warns
#                        when it is not the pin. A package already pulled at its pin and verified is NOT pulled again.)
#
# Where things land (none of it inside the repo):
#   $TTAW_HOME/{src,venv,logs,run}   clone, venvs, pull logs, $TTAW_HOME/run/t1_tt_tooling.json (result record)
#   ~/.cache/tt-model                tt-model's own state: pulled manifests, installed.json, per-model JIT/weight
#                                    caches (<model>/cache, /weights, /tensors); tt-model offers no override
#   ~/.cache/huggingface             HF cache (HF_HOME); weights go here on first `tt-model serve`
#   Docker data root                 the loaded images tt-model/<name>:<12 hex of the OCI index digest>
# Re-running costs ~5 s once everything is in place; a real (re-)pull downloads ~1 GB of OCI layers per model
# (tt-model pull always fetches the whole snapshot before deciding anything) and docker-loads it (~30 s).
#
# After this, serve stages use:
#   source scripts/env.sh                      # real Docker first on PATH + DOCKER_HOST
#   $TTAW_HOME/venv/tt-model/bin/tt-model serve <repo> ...
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1091
source "$SCRIPT_DIR/../env.sh"

TTM_COMMIT="${TTM_COMMIT:-0ca9e4001e81e14504a12a4f398ad1858b92d137}"
TTM_REPO_URL="${TTM_REPO_URL:-https://github.com/tenstorrent/tt-model-manager}"
TT_CLI_VERSION="${TT_CLI_VERSION:-1.2.2}"
TTAW_PY="${TTAW_PY:-3.12}"
# `-` not `:-`: an explicitly empty TTAW_MODEL_REVISIONS means "no pins" (Hub main)
TTAW_MODEL_REVISIONS="${TTAW_MODEL_REVISIONS-changh95/diffusion-planner-p150@356a2f08dba8ad0dce820ddcb7057e0fda1c6d7b changh95/centerpoint-p150@5995f578411912bc0da0acef95875101d3f0b7f6 changh95/bevdet-p150@f9463c446e1544a81887156e2df784561d34e84e}"

SRC_DIR="$TTAW_HOME/src/tt-model-manager"
VENV_TTM="$TTAW_HOME/venv/tt-model"
VENV_CLI="$TTAW_HOME/venv/tt-cli"
LOG_DIR="$TTAW_HOME/logs"
RUN_DIR="$TTAW_HOME/run"
STATE_JSON="$RUN_DIR/t1_tt_tooling.json"
TTM_BIN="$VENV_TTM/bin/tt-model"
TT_BIN="$VENV_CLI/bin/tt"

MODELS=(changh95/diffusion-planner-p150 changh95/centerpoint-p150)
DO_CLI=1 DO_PULL=1 FORCE_PULL=0 PRINT_ARGV=0

while [ $# -gt 0 ]; do
  case "$1" in
    --models) read -r -a MODELS <<<"${2:?--models needs a value}"; shift 2 ;;
    --skip-cli) DO_CLI=0; shift ;;
    --skip-pull) DO_PULL=0; shift ;;
    --force-pull) FORCE_PULL=1; shift ;;
    --print-argv) PRINT_ARGV=1; shift ;;
    -h|--help) sed -n '2,/^set -euo/p' "${BASH_SOURCE[0]}" | sed '$d' | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) echo "unknown option: $1 (see --help)" >&2; exit 2 ;;
  esac
done

log() { printf '[install_tt_tooling %s] %s\n' "$(date +%H:%M:%S)" "$*"; }
die() { printf '[install_tt_tooling] ERROR: %s\n' "$*" >&2; exit 1; }

mkdir -p "$TTAW_HOME"/{src,venv,logs,run,tmp}

# ---------------------------------------------------------------- 0. prerequisites
for c in git curl uv docker; do
  command -v "$c" >/dev/null 2>&1 || die "$c not found on PATH (uv: curl -LsSf https://astral.sh/uv/install.sh | sh)"
done
DOCKER_SERVER_VERSION="$(docker version --format '{{.Server.Version}}' 2>/dev/null)" \
  || die "cannot reach the Docker daemon (DOCKER_HOST=${DOCKER_HOST:-unset}); check ${TTAW_HOME}/env.local.sh"
DOCKER_MAJOR="${DOCKER_SERVER_VERSION%%.*}"
[ "${DOCKER_MAJOR:-0}" -ge 25 ] 2>/dev/null || die "Docker >= 25 required (daemon reports $DOCKER_SERVER_VERSION); the podman shim and old Docker cannot load OCI layouts"
DOCKER_SECOPTS="$(docker info --format '{{range .SecurityOptions}}{{.}} {{end}}' 2>/dev/null || true)"   # no `| grep -q` under pipefail
case "$DOCKER_SECOPTS" in *rootless*) DOCKER_ROOTLESS=true ;; *) DOCKER_ROOTLESS=false ;; esac
log "docker $DOCKER_SERVER_VERSION rootless=$DOCKER_ROOTLESS DOCKER_HOST=${DOCKER_HOST:-default}"

# ---------------------------------------------------------------- 1. tt-model-manager source @ pin
if [ ! -d "$SRC_DIR/.git" ]; then
  log "clone $TTM_REPO_URL -> $SRC_DIR"
  git clone --quiet "$TTM_REPO_URL" "$SRC_DIR"
fi
if [ "$(git -C "$SRC_DIR" rev-parse HEAD)" != "$TTM_COMMIT" ]; then
  [ -z "$(git -C "$SRC_DIR" status --porcelain)" ] || die "$SRC_DIR has local changes; refusing to switch commits"
  git -C "$SRC_DIR" cat-file -e "${TTM_COMMIT}^{commit}" 2>/dev/null || git -C "$SRC_DIR" fetch --quiet origin
  git -C "$SRC_DIR" cat-file -e "${TTM_COMMIT}^{commit}" || die "commit $TTM_COMMIT not found in $TTM_REPO_URL"
  git -C "$SRC_DIR" checkout --quiet --detach "$TTM_COMMIT"
fi
[ "$(git -C "$SRC_DIR" rev-parse HEAD)" = "$TTM_COMMIT" ] || die "tt-model-manager is not at $TTM_COMMIT"
log "tt-model-manager @ $(git -C "$SRC_DIR" log -1 --format='%h %ci %s')"

# ---------------------------------------------------------------- 2. tt-model venv (editable, from uv.lock)
log "uv sync --frozen -> $VENV_TTM (python $TTAW_PY)"
UV_PROJECT_ENVIRONMENT="$VENV_TTM" uv sync --frozen --quiet --python "$TTAW_PY" --project "$SRC_DIR"
TTM_VERSION="$("$TTM_BIN" --version)"
log "tt-model $TTM_VERSION ($TTM_BIN)"

# ---------------------------------------------------------------- 3. tt CLI venv (isolated; no tt update)
TT_VERSION=""
if [ "$DO_CLI" = 1 ]; then
  # telemetry is opt-in and stays off; the update check would only touch the network
  export TT_TELEMETRY_DISABLED=1 DO_NOT_TRACK=1 TT_NO_UPDATE_CHECK=1
  [ -x "$VENV_CLI/bin/python" ] || uv venv --quiet --python "$TTAW_PY" "$VENV_CLI"
  uv pip install --quiet --python "$VENV_CLI/bin/python" "tenstorrent==$TT_CLI_VERSION"
  TT_VERSION="$("$TT_BIN" --version)"
  "$TT_BIN" --help >/dev/null || die "tt --help failed"
  log "$TT_VERSION ($TT_BIN); only --version/--help were run, never 'tt update'"
fi

# ---------------------------------------------------------------- helpers over the pulled package
# Everything below runs in the tt-model venv so it can use tt-model's own notion of where its state lives
# (pull_dir / localdb) instead of hard-coding ~/.cache/tt-model.
ttm_py() { "$VENV_TTM/bin/python" -I -c "$1" "${@:2}"; }

revision_pin() { # <repo> -> "@sha" if pinned in TTAW_MODEL_REVISIONS
  local p
  for p in $TTAW_MODEL_REVISIONS; do [ "${p%@*}" = "$1" ] && { echo "@${p#*@}"; return; }; done
  echo ""
}

# at_pin <repo> <verify json line>: 0 when the repo is not pinned, or the line's recorded hf_revision is the pin
at_pin() {
  local pin; pin="$(revision_pin "$1")"; pin="${pin#@}"
  [ -z "$pin" ] || [[ "$2" == *"\"hf_revision\": \"$pin\""* ]]
}

# verify_image <repo>: prints one JSON line {repo,hf_revision,tag,manifest_digest,docker_id,size_bytes,checks,verdict}.
# Exit 0 only if the package is pulled and every check passes:
#   tag_suffix     image tag == tt-model/<name>:<first 12 hex of the manifest's image digest>
#   docker_present docker holds the tag
#   build_info     build_info.json (HF repo, same revision) records the same tag and image digest
#   oci_config     the image's config digest, found by walking the OCI layout published in the HF repo
#                  (image/blobs/sha256/<image digest> -> linux/amd64 manifest -> config), equals docker's image ID
#   recorded_id    tt-model's own record (image_loaded_id) equals docker's image ID (this is what `tt-model pull`
#                  and `serve` use to decide "already loaded")
# NB: the manifest/build_info "digest" is the OCI INDEX digest when the package was built with a containerd image
# store (the packages built elsewhere); a classic-store Docker (e.g. rootless 28.x here) names the loaded image by
# its CONFIG digest, so the two legitimately differ. A package BUILT on a classic-store Docker (changh95/METEOR-2-p150)
# records the config digest itself: the blob is then the image config, and the manifest that names it is found from
# image/index.json instead.
VERIFY_PY='
import json, subprocess, sys, urllib.request
from tt_kernel import container_cli as c, localdb
repo = sys.argv[1]
out = {"repo": repo, "checks": {}}
def get(url):
    with urllib.request.urlopen(url, timeout=60) as r:
        return json.load(r)
mp = c.pull_dir(repo) / "tt_kernel_manifest.json"
if not mp.is_file():
    out["verdict"] = "NOT_PULLED"; print(json.dumps(out)); sys.exit(1)
img = json.load(open(mp))["container"]["image"]
tag, want = img["tag"], img["digest"]
rec = localdb.get(repo) or {}
rev = rec.get("revision") or "main"
out.update(hf_revision=rev, tag=tag, manifest_digest=want, manifest_path=str(mp))
ck = out["checks"]
ck["tag_suffix"] = tag.rsplit(":", 1)[-1] == want.split(":", 1)[1][:12]
p = subprocess.run(["docker", "image", "inspect", "--format", "{{.Id}} {{.Size}}", tag], capture_output=True, text=True)
have = p.stdout.split() if p.returncode == 0 else []
ck["docker_present"] = bool(have)
out["docker_id"] = have[0] if have else None
out["size_bytes"] = int(have[1]) if have else 0
ck["recorded_id"] = bool(have) and rec.get("image_loaded_id") == have[0] and rec.get("image_digest") == want
base = "https://huggingface.co/%s/resolve/%s/" % (repo, rev)
try:
    bi = get(base + "build_info.json")["image"]
    ck["build_info"] = bi["tag"] == tag and bi["digest"] == want
    out["build_info_size_bytes"] = bi.get("size_bytes")
except Exception as e:
    ck["build_info"] = "ERR %s" % type(e).__name__
try:
    blob = lambda d: get(base + "image/blobs/sha256/" + d.split(":", 1)[1])
    def to_manifest(b):
        # OCI index -> its linux/amd64 image manifest (or the only entry of a one-image index), nested indexes too
        while "manifests" in b:
            ms = b["manifests"]
            amd = [m for m in ms if (m.get("platform") or {}).get("architecture") == "amd64"]
            b = blob((amd or (ms if len(ms) == 1 else []))[0]["digest"])
        return b
    top = blob(want)
    if "rootfs" in top:
        # the digest is the image config itself (built on a classic-store Docker): it must be the config of the
        # manifest that image/index.json names
        man = to_manifest(get(base + "image/index.json"))
        ck["config_is_digest"] = man["config"]["digest"] == want
    else:
        man = to_manifest(top)
    out["oci_config_digest"] = man["config"]["digest"]
    out["compressed_layer_bytes"] = sum(l["size"] for l in man["layers"])
    ck["oci_config"] = bool(have) and man["config"]["digest"] == have[0]
except Exception as e:
    ck["oci_config"] = "ERR %s" % type(e).__name__
ok = all(v is True for v in ck.values())
out["verdict"] = "OK" if ok else "FAIL"
print(json.dumps(out))
sys.exit(0 if ok else 1)
'

# ---------------------------------------------------------------- 4. pull images
if [ "$DO_PULL" = 1 ]; then
  for repo in "${MODELS[@]}"; do
    name="${repo#*/}"
    # skip when already pulled, verified and (if pinned) recorded at the pinned revision: the default pins must not
    # make every re-run download ~1 GB again
    if [ "$FORCE_PULL" = 0 ] && line="$(ttm_py "$VERIFY_PY" "$repo" 2>/dev/null)" && at_pin "$repo" "$line"; then
      log "pull $repo: image already loaded and verified$(revision_pin "$repo" | sed 's/^@\(.\{12\}\).*/ at the pinned revision \1.../'), skipping (use --force-pull to redo)"
      continue
    fi
    # NOTE: tt-model pull downloads the whole HF snapshot (~1 GB of OCI layers) before it decides anything,
    # so a plain re-run is not free; the verified-skip above is what makes this script cheap to re-run.
    log "pull $repo$(revision_pin "$repo") (log: $LOG_DIR/t1_pull_$name.log)"
    start=$(date +%s)
    "$TTM_BIN" -v pull "$repo$(revision_pin "$repo")" >"$LOG_DIR/t1_pull_$name.log" 2>&1 \
      || { tail -n 25 "$LOG_DIR/t1_pull_$name.log" >&2; die "tt-model pull $repo failed"; }
    log "pull $repo done in $(( $(date +%s) - start )) s"
  done
fi

# ---------------------------------------------------------------- 5. verify + record
log "verify"
fail=0
IMAGES_JSON="[]"
for repo in "${MODELS[@]}"; do
  if line="$(ttm_py "$VERIFY_PY" "$repo")"; then :; else fail=1; fi
  log "  $line"
  at_pin "$repo" "$line" || log "  WARNING: $repo is not at the pinned revision $(revision_pin "$repo") (re-run with --force-pull to fetch the pin)"
  IMAGES_JSON="$(printf '%s\n%s\n' "$IMAGES_JSON" "$line" | "$VENV_TTM/bin/python" -I -c 'import json,sys; l=sys.stdin.read().split("\n"); a=json.loads(l[0]); a.append(json.loads(l[1])); print(json.dumps(a))')"
done

if [ "$PRINT_ARGV" = 1 ] && [ "$DO_PULL" = 1 ]; then
  # `serve --print` composes the docker run argv without touching docker, the chip or the weights. The package
  # must be pulled already: otherwise serve would auto-pull and prefetch the weights even under --print.
  for repo in "${MODELS[@]}"; do
    name="${repo#*/}"
    mp="$(ttm_py 'import sys; from tt_kernel import container_cli as c; print(c.pull_dir(sys.argv[1]) / "tt_kernel_manifest.json")' "$repo")"
    [ -f "$mp" ] || continue
    for prof in $(ttm_py 'import json,sys
d=json.load(open(sys.argv[1])); print(" ".join(p["name"] for p in d["container"]["serve_profiles"]))' "$mp"); do
      out="$RUN_DIR/t1_serve_print_${name}_${prof}.txt"
      "$TTM_BIN" serve --print --device-id 0 --profile "$prof" "$repo" >"$out" 2>&1 \
        || { cat "$out" >&2; die "serve --print $repo --profile $prof failed"; }
      log "  serve --print $repo --profile $prof -> $out"
    done
  done
fi

STATE_JSON="$STATE_JSON" IMAGES_JSON="$IMAGES_JSON" ttm_py 'import json,os,sys
a=sys.argv[1:]
state={"tt_model_manager":{"commit":a[0],"version":a[1],"venv":a[2],"bin":a[3]},
       "tt_cli":{"version":a[4],"bin":a[5]},
       "docker":{"server":a[6],"rootless":a[7]},
       "images":json.loads(os.environ["IMAGES_JSON"])}
json.dump(state,open(os.environ["STATE_JSON"],"w"),indent=1)' \
  "$TTM_COMMIT" "$TTM_VERSION" "$VENV_TTM" "$TTM_BIN" "${TT_VERSION:-}" "$TT_BIN" "$DOCKER_SERVER_VERSION" "$DOCKER_ROOTLESS"
log "state recorded in $STATE_JSON"
[ "$fail" = 0 ] || die "verification failed (see above)"
log "OK"
