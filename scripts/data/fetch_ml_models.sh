#!/usr/bin/env bash
# fetch_ml_models.sh - download the Autoware ML model bundles needed for the TensorRT baseline from
# Hugging Face (AutowareFoundation/*), into the exact layout Autoware's default launch args expect:
#
#   data_path = $AUTOWARE_DATA/ml_models      (Autoware default: $HOME/autoware_data/ml_models)
#
#   <data_path>/diffusion_planner/v5.0/    <- AutowareFoundation/diffusion_planner @ v5.0   (one dir PER TAG)
#   <data_path>/lidar_centerpoint/         <- AutowareFoundation/lidar_centerpoint @ v4.1   (has base/ tiny/ sigma/ short_range/)
#   <data_path>/tensorrt_yolox/            <- AutowareFoundation/tensorrt_yolox @ v1.0
#   <data_path>/traffic_light_fine_detector/ <- AutowareFoundation/traffic_light_fine_detector @ v3.0   (optional)
#   <data_path>/traffic_light_classifier/  <- AutowareFoundation/traffic_light_classifier @ v4.0        (optional)
#
# This is what the upstream ansible role `artifacts` (autowarefoundation/autoware @ 2.0.0,
# ansible/roles/artifacts/tasks/main.yaml) does: `hf download AutowareFoundation/<repo> --revision <tag>
# --local-dir <data_dir>/<dest>` with dest defaulting to the repo name, except diffusion_planner which
# gets dest diffusion_planner/<tag> because every tag holds the same filenames at the repo root.
# The layout was cross-checked against the launch/param files of autoware_universe 9ceaccf and
# autoware_launch f8385426 (see scripts/data/check_ml_model_paths.py).
#
# Usage:
#   scripts/data/fetch_ml_models.sh              # download (idempotent) + verify all five bundles (~0.6 GB)
#   SKIP_TRAFFIC_LIGHT=1 scripts/data/fetch_ml_models.sh   # only DP + CenterPoint + YOLOX (~0.43 GB)
#   scripts/data/fetch_ml_models.sh --verify-only   # read-only: no download, no repair, no chmod; re-verify against the Hub
#
# Environment:
#   AUTOWARE_DATA        data root (scripts/env.sh); models land in $AUTOWARE_DATA/ml_models
#   HF_BIN               the `hf` CLI (huggingface_hub >= 1.0). Default: `hf` on PATH, else
#                        `uvx --from huggingface_hub hf` (set HF_BIN in $TTAW_HOME/env.local.sh to pin one)
#   SKIP_TRAFFIC_LIGHT=1 skip traffic_light_fine_detector and traffic_light_classifier
#   ONLY="a b"           restrict to these repo names (space separated), e.g. ONLY="lidar_centerpoint"
#   VERIFY=0             skip the post-download verification against the Hub tree API
#   HF_TOKEN             optional; none of these repos is gated
#
# Idempotent: `hf download --local-dir` skips files that are already up to date (it keeps metadata in
# <local-dir>/.cache/huggingface), and the verification pass compares every local file with the Hub:
# size + sha256 for LFS files (the LFS oid IS the sha256), git blob sha1 for small non-LFS files.
#
# Repair: a plain re-download does NOT fix a corrupted file of the right size (`hf download --local-dir` trusts
# its metadata and skips it). So when the verification of a bundle fails, the script re-downloads ONLY the failing
# files with `--force-download --include <file>` and verifies the bundle once more (one repair pass). If that still
# fails it exits 1 and prints the exact command to run by hand. --verify-only never downloads or repairs: it prints
# that command and exits 1.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1091
. "$SCRIPT_DIR/../env.sh"

AW="${AUTOWARE_DATA:?AUTOWARE_DATA is not set (source scripts/env.sh)}"
DATA_PATH="$AW/ml_models"
ORG="AutowareFoundation"

# repo|revision|dest (relative to DATA_PATH)|needed-for
MODELS=(
  "diffusion_planner|v5.0|diffusion_planner/v5.0|phase0-core"
  "lidar_centerpoint|v4.1|lidar_centerpoint|phase0-core"
  "tensorrt_yolox|v1.0|tensorrt_yolox|phase0-core"
  "traffic_light_fine_detector|v3.0|traffic_light_fine_detector|optional"
  "traffic_light_classifier|v4.0|traffic_light_classifier|optional"
)

log() { printf '[fetch_ml_models] %s\n' "$*"; }
die() { printf '[fetch_ml_models] ERROR: %s\n' "$*" >&2; exit 1; }

VERIFY_ONLY=0
case "${1:-}" in
  --verify-only) VERIFY_ONLY=1 ;;
  -h|--help) sed -n '2,/^set -euo/p' "${BASH_SOURCE[0]}" | sed '$d' | sed 's/^# \{0,1\}//'; exit 0 ;;
  "") ;;
  *) die "unknown argument: $1 (try --help)" ;;
esac

command -v python3 >/dev/null 2>&1 || die "python3 is required for the verification step"

# --- locate the hf CLI -----------------------------------------------------------------------------
HF=()
if [ -n "${HF_BIN:-}" ]; then
  [ -x "$HF_BIN" ] || die "HF_BIN=$HF_BIN is not executable"
  HF=("$HF_BIN")
elif command -v hf >/dev/null 2>&1; then
  HF=(hf)
elif command -v uvx >/dev/null 2>&1; then
  HF=(uvx --from huggingface_hub hf)
else
  die "no hf CLI found: set HF_BIN to a huggingface_hub>=1.0 'hf' binary, or install uv (uvx) / huggingface_hub"
fi
if [ "$VERIFY_ONLY" != 1 ]; then
  log "hf CLI: ${HF[*]} ($("${HF[@]}" version 2>&1 | tail -n1))"
fi

# Keep hf-xet from filling ~/.cache/huggingface/xet with a second copy of every chunk (disk is shared
# with other experiments); the files themselves land in --local-dir.
export HF_XET_CHUNK_CACHE_SIZE_BYTES="${HF_XET_CHUNK_CACHE_SIZE_BYTES:-0}"
export HF_HUB_DISABLE_TELEMETRY=1

[ "$VERIFY_ONLY" = 1 ] || mkdir -p "$DATA_PATH"

selected=()
for entry in "${MODELS[@]}"; do
  IFS='|' read -r repo rev dest need <<<"$entry"
  if [ -n "${ONLY:-}" ] && [[ " $ONLY " != *" $repo "* ]]; then
    continue
  fi
  if [ "${SKIP_TRAFFIC_LIGHT:-0}" = 1 ] && [ "$need" = optional ]; then
    log "SKIP_TRAFFIC_LIGHT=1: skipping $repo@$rev"
    continue
  fi
  selected+=("$entry")
done

# --- download --------------------------------------------------------------------------------------
if [ "$VERIFY_ONLY" != 1 ]; then
  for entry in "${selected[@]}"; do
    IFS='|' read -r repo rev dest need <<<"$entry"
    log "hf download $ORG/$repo --revision $rev -> $DATA_PATH/$dest   [$need]"
    "${HF[@]}" download "$ORG/$repo" --revision "$rev" --local-dir "$DATA_PATH/$dest" --quiet >/dev/null
  done
fi

# --- verify against the Hub ------------------------------------------------------------------------
# verify_bundle <org/repo> <rev> <local dir> <bad-list file>: exit 0 when every file of the revision is on disk
# with the right size and hash; otherwise exit 1 and write the failing paths (relative to the bundle, one per line)
# to <bad-list file>. An empty list with exit != 0 means the check itself broke (network, Hub API).
verify_bundle() {
  python3 -I - "$@" <<'PY'
import hashlib, json, os, sys, urllib.request

repo, rev, root, bad_list = sys.argv[1:5]
hdr = {"User-Agent": "tt-autoware-fetch-ml-models"}
tok = os.environ.get("HF_TOKEN")
if tok:
    hdr["Authorization"] = "Bearer " + tok

def api(path):
    req = urllib.request.Request("https://huggingface.co/api/models/" + repo + path, headers=hdr)
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.load(r)

commit = api("/revision/" + rev)["sha"]
tree = [e for e in api("/tree/" + rev + "?recursive=true") if e["type"] == "file"]
bad, bad_paths, nbytes = [], [], 0
for e in tree:
    p = os.path.join(root, e["path"])
    lfs = e.get("lfs")
    want_size = lfs["size"] if lfs else e["size"]
    if not os.path.isfile(p):
        bad.append("missing " + e["path"]); bad_paths.append(e["path"]); continue
    if os.path.getsize(p) != want_size:
        bad.append("size %d != %d  %s" % (os.path.getsize(p), want_size, e["path"])); bad_paths.append(e["path"]); continue
    data = open(p, "rb")
    if lfs:
        h = hashlib.sha256()
        for chunk in iter(lambda: data.read(1 << 20), b""):
            h.update(chunk)
        ok = h.hexdigest() == lfs["oid"]
    else:  # git blob sha1
        body = data.read()
        ok = hashlib.sha1(b"blob %d\0" % len(body) + body).hexdigest() == e["oid"]
    data.close()
    if not ok:
        bad.append("hash mismatch " + e["path"]); bad_paths.append(e["path"])
    nbytes += want_size
print("[fetch_ml_models] verify %-38s %-6s commit %s : %d files, %.1f MB %s"
      % (repo, rev, commit[:12], len(tree), nbytes / 1e6, "OK" if not bad else "FAILED"))
if bad:
    for b in bad:
        print("[fetch_ml_models]   " + b, file=sys.stderr)
    with open(bad_list, "w") as f:
        f.write("".join(x + "\n" for x in bad_paths))
    sys.exit(1)
PY
}

if [ "${VERIFY:-1}" != 0 ]; then
  BAD_LIST="$(mktemp)"
  trap 'rm -f "$BAD_LIST"' EXIT
  for entry in "${selected[@]}"; do
    IFS='|' read -r repo rev dest need <<<"$entry"
    : > "$BAD_LIST"
    verify_bundle "$ORG/$repo" "$rev" "$DATA_PATH/$dest" "$BAD_LIST" && continue
    [ -s "$BAD_LIST" ] || die "could not verify $repo@$rev (no per-file result: network or Hub API problem?)"
    mapfile -t bad_files <"$BAD_LIST"
    # `hf download --local-dir` skips a file whose size matches, so a corrupted file is only replaced by --force-download
    repair=("${HF[@]}" download "$ORG/$repo" --revision "$rev" --local-dir "$DATA_PATH/$dest" --force-download)
    for f in "${bad_files[@]}"; do repair+=(--include "$f"); done
    if [ "$VERIFY_ONLY" = 1 ]; then
      die "$repo@$rev failed verification (${#bad_files[@]} file(s)); --verify-only does not repair. Repair with: $(printf '%q ' "${repair[@]}")"
    fi
    log "repair: re-downloading ${#bad_files[@]} failing file(s) of $repo@$rev with --force-download"
    "${repair[@]}" --quiet >/dev/null || die "repair download failed. Run by hand: $(printf '%q ' "${repair[@]}")"
    : > "$BAD_LIST"
    verify_bundle "$ORG/$repo" "$rev" "$DATA_PATH/$dest" "$BAD_LIST" ||
      die "$repo@$rev still fails verification after the repair pass. Run by hand: $(printf '%q ' "${repair[@]}")"
    log "repair: $repo@$rev verified OK"
  done
else
  log "VERIFY=0: skipping verification against the Hub"
fi

# hf writes some metadata files (<local-dir>/.cache/huggingface/...) as 0600; keep the tree readable for
# containers that run under a different uid
if [ "$VERIFY_ONLY" != 1 ]; then
  chmod -R u+rwX,a+rX "$DATA_PATH"
fi

log "done. data_path = $DATA_PATH"
for entry in "${selected[@]}"; do
  IFS='|' read -r repo rev dest need <<<"$entry"
  printf '  %8s  %s  (%s@%s, %s)\n' "$(du -sh "$DATA_PATH/$dest" | cut -f1)" "$dest" "$repo" "$rev" "$need"
done
