#!/usr/bin/env bash
# fetch_autoware_samples.sh - download + sha256-verify + extract the Autoware demo assets
# (sample maps and sample rosbag) WITHOUT ansible / sudo.
#
# This reproduces what the upstream ansible role `demo_artifacts`
# (autowarefoundation/autoware @ 2.0.0, ansible/roles/demo_artifacts/tasks/main.yaml) does, with the
# same URLs and the same pinned sha256 values, and produces the layout that docs.autoware.org
# (planning simulation, rosbag replay simulation) uses unchanged:
#
#   $AUTOWARE_DATA/maps/sample-map-planning/{lanelet2_map.osm,pointcloud_map.pcd,map_projector_info.yaml,map_config.yaml}
#   $AUTOWARE_DATA/maps/sample-map-rosbag/{lanelet2_map.osm,pointcloud_map.pcd,map_projector_info.yaml}
#   $AUTOWARE_DATA/recordings/bags/sample-rosbag/{metadata.yaml,sample-rosbag_0.db3}
#
# Usage:
#   scripts/data/fetch_autoware_samples.sh            # maps + rosbag (~222 MB of downloads)
#   SKIP_BAG=1 scripts/data/fetch_autoware_samples.sh # maps only (~19 MB)
#
# Environment (AUTOWARE_DATA comes from scripts/env.sh, default $HOME/autoware_data):
#   AUTOWARE_DATA  data root; Autoware's own default, so `map_path:=$HOME/autoware_data/maps/...` works
#   SKIP_BAG=1     do not fetch the 202 MB sample rosbag
#   KEEP_ZIPS=1    keep the verified zips in $AUTOWARE_DATA/.ttaw-dl/ (default: delete after extraction)
#   FORCE=1        re-download/re-extract even if the stamp says the asset is already installed
#                  (extraction overlays the existing directory; nothing is deleted)
#
# Idempotent: every installed asset gets a stamp in $AUTOWARE_DATA/.ttaw-stamps/<name>.sha256 holding
# the sha256 of the zip it was extracted from; a re-run with matching stamp + required files present is
# a no-op (no network). The zip is always sha256-verified BEFORE it is extracted.
# Files that are mode 0600 inside the upstream zips (sample-map-rosbag/pointcloud_map.pcd) are made
# world-readable (chmod -R a+rX) so they can be bind-mounted into containers running as another uid.
set -euo pipefail
case "${1:-}" in
  "") ;;
  -h|--help) sed -n '2,/^set -euo/p' "${BASH_SOURCE[0]}" | sed '$d' | sed 's/^# \{0,1\}//'; exit 0 ;;
  *) echo "unknown argument: $1 (see --help)" >&2; exit 2 ;;
esac

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1091
. "$SCRIPT_DIR/../env.sh"

AW="${AUTOWARE_DATA:?AUTOWARE_DATA is not set (source scripts/env.sh)}"
S3="https://autoware-files.s3.us-west-2.amazonaws.com"
DL="$AW/.ttaw-dl"
STAMPS="$AW/.ttaw-stamps"
STAGE="$AW/.ttaw-stage"

log() { printf '[fetch_autoware_samples] %s\n' "$*"; }
die() { printf '[fetch_autoware_samples] ERROR: %s\n' "$*" >&2; exit 1; }

for tool in curl unzip sha256sum; do
  command -v "$tool" >/dev/null 2>&1 || die "missing required tool: $tool"
done

# download_verified <url> <sha256> <dest_zip>
download_verified() {
  local url="$1" sum="$2" dst="$3"
  if [ -f "$dst" ] && echo "$sum  $dst" | sha256sum -c --status; then
    log "zip cached and verified: $dst"
    return 0
  fi
  rm -f "$dst"
  local attempt
  for attempt in 1 2; do
    log "downloading $url (attempt $attempt)"
    # -C - resumes a previous partial download; --retry covers transient network errors
    curl -fL --retry 3 --retry-delay 2 -C - -o "$dst.part" "$url"
    if echo "$sum  $dst.part" | sha256sum -c --status; then
      mv "$dst.part" "$dst"
      log "sha256 ok: $dst"
      return 0
    fi
    log "sha256 mismatch for $dst.part (a resumed partial may have been corrupt); discarding"
    rm -f "$dst.part"
  done
  die "sha256 mismatch for $url (expected $sum)"
}

# check_listing <zip> <name> <listing>   (listing = `unzip -Z1 <zip>`, one member name per line)
#   dies on absolute or '..' member names and on anything outside the single top-level directory <name>/.
#   No `printf | grep -q`: under pipefail grep quits at its first match, the writer gets SIGPIPE on a big listing and
#   the pipeline then reads as "no match" (a 200,001-line listing starting with ../evil slipped through). grep reads a
#   here-string instead and its status is checked explicitly: 0 = match, 1 = no match, anything else = refuse.
check_listing() {
  local zip="$1" name="$2" listing="$3" rc=0
  grep -Eq '(^/|(^|/)\.\.(/|$))' <<<"$listing" || rc=$?
  case $rc in
    1) ;;
    0) die "$zip contains absolute or parent-relative paths; refusing to extract" ;;
    *) die "cannot check the member names of $zip (grep status $rc); refusing to extract" ;;
  esac
  rc=0
  grep -Evq "^$name(/|$)" <<<"$listing" || rc=$?
  case $rc in
    1) ;;
    0) die "$zip does not have the single top-level directory '$name/' (got: $(cut -d/ -f1 <<<"$listing" | sort -u | tr '\n' ' '))" ;;
    *) die "cannot check the top-level directory of $zip (grep status $rc); refusing to extract" ;;
  esac
}

# install_asset <name> <url> <sha256> <parent_dir> <required file>...
#   zip must contain exactly one top-level directory called <name>; it is extracted into <parent_dir>/<name>
install_asset() {
  local name="$1" url="$2" sum="$3" parent="$4"
  shift 4
  local target="$parent/$name" stamp="$STAMPS/$name.sha256" f ok=1
  mkdir -p "$parent" "$DL" "$STAMPS"

  for f in "$@"; do [ -s "$target/$f" ] || ok=0; done
  if [ "${FORCE:-0}" != 1 ] && [ "$ok" = 1 ] && [ -f "$stamp" ] && [ "$(cat "$stamp")" = "$sum" ]; then
    log "$name already installed and stamped ($target); nothing to do"
    chmod -R u+rwX,a+rX "$target"
    return 0
  fi
  if [ "${FORCE:-0}" != 1 ] && [ "$ok" = 1 ] && [ ! -f "$stamp" ]; then
    log "$name present at $target but not installed by this script (no stamp); required files exist."
    log "  leaving it as is - re-run with FORCE=1 to overlay a verified extraction"
    chmod -R u+rwX,a+rX "$target"
    return 0
  fi

  local zip="$DL/$name.zip"
  download_verified "$url" "$sum" "$zip"

  # refuse zips with absolute paths or '..' components, and require the single top-level dir <name>/
  local listing; listing="$(unzip -Z1 "$zip")"
  check_listing "$zip" "$name" "$listing"

  # extract into a private staging dir first, then move/overlay into place
  local stage="$STAGE/$name"
  rm -rf "$stage"; mkdir -p "$stage"
  unzip -q "$zip" -d "$stage"
  chmod -R u+rwX,a+rX "$stage"
  if [ -e "$target" ]; then
    log "overlaying extraction onto existing $target"
    cp -a "$stage/$name/." "$target/"
  else
    mv "$stage/$name" "$target"
  fi
  rm -rf "$stage"
  chmod -R u+rwX,a+rX "$target"

  for f in "$@"; do [ -s "$target/$f" ] || die "after extraction $target/$f is missing or empty"; done
  printf '%s\n' "$sum" > "$stamp"
  [ "${KEEP_ZIPS:-0}" = 1 ] || rm -f "$zip"
  log "installed $name -> $target ($(du -sh "$target" | cut -f1))"
}

mkdir -p "$AW"

install_asset sample-map-planning \
  "$S3/maps/demos/sample-map-planning.zip" \
  5536fce7bb8db7688fdf94ec004118b898637ad0d5b6175108b10989dd6e93b9 \
  "$AW/maps" lanelet2_map.osm pointcloud_map.pcd map_projector_info.yaml

install_asset sample-map-rosbag \
  "$S3/maps/demos/sample-map-rosbag.zip" \
  07e2da0b0bf12e2324f7083c2ce5556fb8044c50cef1da6428ab9084c3903bc8 \
  "$AW/maps" lanelet2_map.osm pointcloud_map.pcd map_projector_info.yaml

if [ "${SKIP_BAG:-0}" != 1 ]; then
  install_asset sample-rosbag \
    "$S3/recordings/bags/demos/sample-rosbag.zip" \
    5f9d36353393b3d249212153c19049822b1298db56512aa045b4f7f6fc37cf88 \
    "$AW/recordings/bags" metadata.yaml sample-rosbag_0.db3
else
  log "SKIP_BAG=1: not fetching the sample rosbag"
fi

rmdir "$STAGE" 2>/dev/null || true
[ "${KEEP_ZIPS:-0}" = 1 ] || rmdir "$DL" 2>/dev/null || true

log "done. Layout under $AW:"
( cd "$AW" && { find maps recordings -maxdepth 2 \( -type f -o -type d \) -not -path '*/.*' -print0 2>/dev/null || true; } \
    | sort -z | xargs -0 ls -ldh | awk '{printf "  %s %8s  %s\n", $1, $5, $NF}' )
