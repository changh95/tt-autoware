#!/usr/bin/env bash
# overlay_sync.sh - the Phase 1 staging workspace: seed it, apply the tracked overlay, build it, export the planner patch.
#
# Phase 1 (docs/phase1/design.md 5.2) changes autoware_diffusion_planner (a patch) and adds autoware_tt_client (a new package); Phase 3 adds a second
# patch for autoware_lidar_centerpoint (module "centerpoint", docs/phase3/centerpoint-backend.md), Phase 3b a third for autoware_tensorrt_yolox
# (module "yolox", docs/phase3/yolox-backend.md), Phase 3c a fourth for autoware_tensorrt_bevdet (module "bevdet", docs/phase3/bevdet-backend.md) and Phase 3d a fifth for
# autoware_tensorrt_bevformer (module "bevformer", docs/phase3/bevformer-backend.md). None of them may touch
# the TensorRT baseline workspace $TTAW_HOME/aw_ws (Phase 2 compares against it, and build_overlay.sh --promote-to would refuse to promote into
# it anyway). They live in the staging workspace $TTAW_HOME/aw_ws_tt, which is NEVER promoted. The repository tracks only
#   overlay/src/<package>/        new packages (autoware_tt_client)            -> copied below universe/autoware_universe/ttaw/ in the staging src
#   overlay/patches/0001-diffusion-planner-tt-backend.patch   changes to the planner package, `git apply`-able at the pinned commit
#   overlay/patches/0002-centerpoint-tt-backend.patch         changes to the CenterPoint package (Phase 3), independent of 0001
#   overlay/patches/0003-yolox-tt-backend.patch               changes to the YOLOX package (Phase 3b), independent of 0001 and 0002
#   overlay/patches/0004-bevdet-tt-backend.patch              changes to the BEVDet package (Phase 3c), independent of 0001, 0002 and 0003
#   overlay/patches/0005-bevformer-tt-backend.patch           changes to the BEVFormer package (Phase 3d), independent of 0001 to 0004
#
# USAGE
#   scripts/autoware/overlay_sync.sh [--ws DIR] [--baseline-ws DIR] [--overlay DIR] COMMAND [args]
#     init      copy <baseline-ws>/src to <ws>/src (cp -a, keeps .git and refs/ttaw/underlay, no network) and check: planner worktree clean,
#               repo at the pin. Refuses without enough free disk (2 x the baseline's src+build+install+log, measured). Creates the marker
#               <ws>/.ttaw-no-promote. Does nothing when <ws>/src already exists. Only READS the baseline workspace (no git command runs there).
#     apply     git apply every tracked patch inside <ws>/src/universe/autoware_universe (a patch that is already applied is detected and left
#               alone; one that does not apply cleanly stops the script) and sync every overlay/src/<package> to .../ttaw/<package> (rsync
#               --delete: overlay/src is the source of truth for new packages). Writes <ws>/overlay_patch.sha256 (provenance, see below).
#     build [args]   build_overlay.sh --ws <ws> --pin autoware_diffusion_planner --pin autoware_lidar_centerpoint [--pin autoware_tt_client when
#               the package is in the staging src] [args]; all three pins are needed once the client exists: build_overlay.sh replaces its default
#               pin list as a whole and selects the client only when pinned. Typical args: --tests autoware_diffusion_planner, --workers N --jobs N,
#               --no-rosdep. --ws and --promote-to are refused. Refreshes overlay_patch.sha256 first. Heavy: nice -n 10 inside build_overlay.sh.
#     export [--module planner|centerpoint|yolox|bevdet|bevformer] [--out FILE]   write the tracked patch of one module from its worktree (default module planner:
#               overlay/patches/0001-diffusion-planner-tt-backend.patch; centerpoint: overlay/patches/0002-centerpoint-tt-backend.patch; yolox:
#               overlay/patches/0003-yolox-tt-backend.patch; bevdet: overlay/patches/0004-bevdet-tt-backend.patch; bevformer:
#               overlay/patches/0005-bevformer-tt-backend.patch).
#               Allowed paths: planning/autoware_diffusion_planner/{src,include,test,schema/*.json,CMakeLists.txt,package.xml,README.md},
#               perception/autoware_lidar_centerpoint/{src,include,lib,test,schema/*.json,CMakeLists.txt,package.xml,README.md},
#               perception/autoware_tensorrt_yolox/{src,include,test,schema/*.json,CMakeLists.txt,package.xml,README.md} and
#               perception/autoware_tensorrt_bevdet/{src,include,test,CMakeLists.txt,package.xml,README.md} and
#               perception/autoware_tensorrt_bevformer/{src,test,CMakeLists.txt,package.xml,README.md} (production
#               code, tests, docs); it FAILS when anything else is modified in the repo (other than the synced packages below ttaw/) or when
#               a synced package differs from overlay/src. Two routes must agree, else it fails: git diff --numstat against the pin (new files
#               made visible with git add -N in a throwaway index) and git apply --numstat of the written patch; the -w (ignore whitespace)
#               numbers are printed next to the raw ones. Also checks that the patch applies to the pristine pinned tree and reverts cleanly.
#     revert    undo `apply`: reverse-apply the tracked patches, remove the synced packages (sources AND their install/ and build/ directories,
#               which would otherwise be reported as stale packages) and overlay_patch.sha256. Never discards other edits (fails when the
#               worktree is not exactly "pin + tracked patch"). Run `export` first to keep planner edits. Not while a build or simulator uses the ws.
#     status    print what is applied (read-only).
#   --ws DIR           staging workspace (default $TTAW_HOME/aw_ws_tt); the baseline workspace itself is refused for every command
#   --baseline-ws DIR  workspace that init copies (default $TTAW_HOME/aw_ws)
#   --overlay DIR      overlay directory (default overlay/ in this repository)
#
# PROVENANCE  <ws>/overlay_patch.sha256 lists "<sha256>  <file>" for the tracked patch and for the tree of every synced package, plus a
#   comment line saying whether the planner worktree equals the tracked patch. sim_common.sh copies it into provenance.txt; with the planner
#   row of overlay_fingerprint.txt saying "dirty" the verdict is "BASELINE: NO (planner patched ...)".
#
# PLAIN-COMMAND EQUIVALENTS (docs/phase1/README.md has the same table)
#   init    cp -a $TTAW_HOME/aw_ws/src $TTAW_HOME/aw_ws_tt/src
#   apply   cd $TTAW_HOME/aw_ws_tt/src/universe/autoware_universe && git apply <repo>/overlay/patches/0001-diffusion-planner-tt-backend.patch
#           rsync -a --delete <repo>/overlay/src/autoware_tt_client/ .../autoware_universe/ttaw/autoware_tt_client/
#   build   scripts/autoware/build_overlay.sh --ws $TTAW_HOME/aw_ws_tt --pin autoware_diffusion_planner --pin autoware_lidar_centerpoint --pin autoware_tt_client
#   export  cd .../autoware_universe && git diff HEAD -- planning/autoware_diffusion_planner > <repo>/overlay/patches/0001-....patch
#           (new files first made visible with git add -N); the same with perception/autoware_lidar_centerpoint and 0002-... for --module centerpoint,
#           perception/autoware_tensorrt_yolox and 0003-... for --module yolox, perception/autoware_tensorrt_bevdet and 0004-... for --module bevdet,
#           perception/autoware_tensorrt_bevformer and 0005-... for --module bevformer
#   revert  git apply -R <patch>; rm -rf .../autoware_universe/ttaw $TTAW_HOME/aw_ws_tt/{install,build}/autoware_tt_client
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=../env.sh
source "$SCRIPT_DIR/../env.sh"

BASE_WS="$TTAW_HOME/aw_ws"
WS="$TTAW_HOME/aw_ws_tt"
OVERLAY="$TTAW_REPO/overlay"
UNI_REL=universe/autoware_universe
SYNC_REL=ttaw                                   # below the universe checkout: keeps OC repo_of() working (design 5.2 item 2)
# The patched packages. PKG_REL / PATCH_NAME / PATCH always name the SELECTED module (select_module, default planner); the commands that
# act on every module loop over MODULES (planner first: sim_common.sh reads the first patch line of the stamp).
MODULES="planner centerpoint yolox bevdet bevformer"
module_pkg()     { case "$1" in planner) echo planning/autoware_diffusion_planner ;; centerpoint) echo perception/autoware_lidar_centerpoint ;; yolox) echo perception/autoware_tensorrt_yolox ;; bevdet) echo perception/autoware_tensorrt_bevdet ;; bevformer) echo perception/autoware_tensorrt_bevformer ;; *) return 1 ;; esac; }
module_patch()   { case "$1" in planner) echo 0001-diffusion-planner-tt-backend.patch ;; centerpoint) echo 0002-centerpoint-tt-backend.patch ;; yolox) echo 0003-yolox-tt-backend.patch ;; bevdet) echo 0004-bevdet-tt-backend.patch ;; bevformer) echo 0005-bevformer-tt-backend.patch ;; *) return 1 ;; esac; }
module_allowed() {   # the paths `export` accepts below a module's package (production code, tests, docs); lib/ holds the CenterPoint sources
  local pkg; pkg="$(module_pkg "$1")" || return 1
  case "$1" in
    planner)     echo "^$pkg/(src/|include/|test/|schema/[^/]+[.]json\$|CMakeLists[.]txt\$|package[.]xml\$|README[.]md\$)" ;;
    centerpoint) echo "^$pkg/(src/|include/|lib/|test/|schema/[^/]+[.]json\$|CMakeLists[.]txt\$|package[.]xml\$|README[.]md\$)" ;;
    yolox)       echo "^$pkg/(src/|include/|test/|schema/[^/]+[.]json\$|CMakeLists[.]txt\$|package[.]xml\$|README[.]md\$)" ;;
    bevdet)      echo "^$pkg/(src/|include/|test/|CMakeLists[.]txt\$|package[.]xml\$|README[.]md\$)" ;;   # the package has no schema/ and ships no parameter file of its own
    bevformer)   echo "^$pkg/(src/|test/|CMakeLists[.]txt\$|package[.]xml\$|README[.]md\$)" ;;   # sources and headers are both in src/; the shipped config/launch stay as they are
  esac
}

die() { echo "overlay_sync.sh: $*" >&2; exit 1; }
log() { echo "[overlay_sync] $*"; }
usage() { sed -n '2,/^set -euo/p' "${BASH_SOURCE[0]}" | sed '$d' | sed 's/^# \{0,1\}//'; }

while [ $# -gt 0 ]; do
  case "$1" in
    --ws)          [ $# -ge 2 ] || die "--ws needs a value"; WS="$2"; shift 2 ;;
    --baseline-ws) [ $# -ge 2 ] || die "--baseline-ws needs a value"; BASE_WS="$2"; shift 2 ;;
    --overlay)     [ $# -ge 2 ] || die "--overlay needs a value"; OVERLAY="$2"; shift 2 ;;
    -h|--help)     usage; exit 0 ;;
    -*)            die "unknown option '$1' (see --help)" ;;
    *)             break ;;
  esac
done
[ $# -ge 1 ] || { usage >&2; exit 1; }
CMD="$1"; shift

abspath() { realpath -m -- "$1"; }       # resolves symlinks and .. even when the path does not exist yet
WS="$(abspath "$WS")"; BASE_WS="$(abspath "$BASE_WS")"; OVERLAY="$(abspath "$OVERLAY")"
# The staging workspace must never be the baseline workspace (Phase 2 compares against it) or the real baseline path.
[ "$WS" != "$BASE_WS" ] || die "--ws is the baseline workspace $BASE_WS: refusing (the staging workspace must be a different directory)"
[ "$WS" != "$(abspath "$TTAW_HOME/aw_ws")" ] || die "--ws is $TTAW_HOME/aw_ws, the TensorRT baseline workspace: refusing"
UNI="$WS/src/$UNI_REL"
select_module() { MOD="$1"; PKG_REL="$(module_pkg "$1")" || die "unknown module '$1' (planner, centerpoint, yolox, bevdet, bevformer)"; PATCH_NAME="$(module_patch "$1")"; PATCH="$OVERLAY/patches/$PATCH_NAME"; }
select_module planner
ALLOWED_RE="$(for m in $MODULES; do module_allowed "$m"; done | paste -sd'|' -)"
STAMP="$WS/overlay_patch.sha256"

need_ws() { [ -d "$UNI/.git" ] || die "$UNI is not a git checkout: run '$0 init' first"; [ -d "$UNI/$PKG_REL" ] || die "$UNI/$PKG_REL missing"; }
g() { git -C "$UNI" "$@"; }
overlay_pkgs() { local d; for d in "$OVERLAY"/src/*/; do [ -f "${d}package.xml" ] && basename "$d"; done; true; }
tree_sha() { (cd "$1" && find . -type f -print0 | LC_ALL=C sort -z | xargs -0 -r sha256sum | sha256sum | cut -d' ' -f1); }

# the planner worktree as a patch (tracked files and new files, within PKG_REL only); a throwaway index keeps the real one untouched
make_diff() {   # $1 = output file; no further argument = the patch; further arguments (--numstat, -w) replace the patch format
  local out="$1"; shift
  local idx fmt=(--full-index --binary); idx="$(mktemp -u "${TMPDIR:-/tmp}/overlay_sync_idx.XXXXXX")"
  [ $# -eq 0 ] || fmt=("$@")             # --binary implies --patch, which would print the patch after the numstat
  GIT_INDEX_FILE="$idx" git -C "$UNI" read-tree HEAD
  GIT_INDEX_FILE="$idx" git -C "$UNI" add -N -- "$PKG_REL"
  GIT_INDEX_FILE="$idx" git -C "$UNI" diff HEAD --no-color --no-ext-diff "${fmt[@]}" -- "$PKG_REL" >"$out"
  rm -f "$idx"
}

# files modified or untracked in the repo, other than the allowed planner paths and the synced packages
outside_changes() {
  g status --porcelain -uall | sed -E 's/^.. //; s/.* -> //' | { grep -vE "$ALLOWED_RE" || true; } | { grep -vE "^$SYNC_REL/" || true; }
}

write_stamp() {
  local tmp="$STAMP.tmp" d m same
  {
    echo "# written by overlay_sync.sh $(date -u +%FT%TZ)"
    for m in $MODULES; do
      select_module "$m"; same="differs from"
      if [ ! -f "$PATCH" ]; then
        echo "# no tracked patch $PATCH_NAME in $OVERLAY/patches"
      elif g apply --check -R "$PATCH" 2>/dev/null; then       # listed only when it is applied
        make_diff "$tmp.diff"; if cmp -s "$tmp.diff" "$PATCH"; then same="equals"; fi; rm -f "$tmp.diff"
        echo "# $m worktree $same the tracked patch"
        (cd "$(dirname "$PATCH")" && sha256sum "$(basename "$PATCH")")
      else
        echo "# the tracked patch $PATCH_NAME is NOT applied to the $m"
      fi
    done
    select_module planner
    for d in $(overlay_pkgs); do
      [ -d "$UNI/$SYNC_REL/$d" ] && echo "$(tree_sha "$UNI/$SYNC_REL/$d")  $d (tree)"
    done
  } >"$tmp"
  mv "$tmp" "$STAMP"
}

show_state() {
  local head pin d n m
  head="$(g rev-parse HEAD)"
  pin="$(awk '/^  universe\/autoware_universe:/{f=1} f&&/version:/{print $2; exit}' "$SCRIPT_DIR/phase0.repos")"
  log "$UNI HEAD $head ($([ "$head" = "$pin" ] && echo "= the pin" || echo "NOT the pin $pin"))"
  for m in $MODULES; do
    select_module "$m"
    n="$(g status --porcelain -uall -- "$PKG_REL" | wc -l)"
    log "$m worktree ($PKG_REL): $([ "$n" = 0 ] && echo clean || echo "$n changed/new path(s)")"
  done
  for d in $(overlay_pkgs); do
    if [ -d "$UNI/$SYNC_REL/$d" ]; then
      log "package $d: $(diff -rq -x __pycache__ "$OVERLAY/src/$d" "$UNI/$SYNC_REL/$d" >/dev/null 2>&1 && echo "synced, equals overlay/src" || echo "present but DIFFERS from overlay/src")"
    else log "package $d: not applied"; fi
  done
  for m in $MODULES; do
    select_module "$m"
    [ -f "$PATCH" ] && log "tracked patch: $PATCH (sha256 $(sha256sum "$PATCH" | cut -c1-12))" || log "tracked patch: none ($PATCH)"
  done
  select_module planner
  [ -f "$STAMP" ] && sed 's/^/[overlay_sync]   stamp: /' "$STAMP" || true
}

# ------------------------------------------------------------------------------------------------------ init
cmd_init() {
  [ $# -eq 0 ] || die "init takes no arguments"
  [ -d "$BASE_WS/src" ] || die "baseline workspace has no src: $BASE_WS/src"
  if [ -e "$WS/src" ]; then log "already initialised: $WS/src exists, nothing copied"; need_ws; show_state; return 0; fi
  local need=0 d b avail
  for d in src build install log; do
    [ -d "$BASE_WS/$d" ] || continue
    b="$(du -sb "$BASE_WS/$d" | cut -f1)"; need=$((need + b))
  done
  need=$((need * 2))
  mkdir -p "$WS"
  avail="$(df --output=avail -B1 "$WS" | tail -1 | tr -d ' ')"
  log "disk: need about $((need / 1048576)) MiB (2 x baseline src+build+install+log), free $((avail / 1048576)) MiB on $(df --output=target "$WS" | tail -1)"
  [ "$avail" -gt "$need" ] || die "not enough free disk space for the staging workspace"
  INIT_TMP="$WS/src.init.$$"
  trap 'rm -rf "$INIT_TMP"' EXIT
  log "cp -a $BASE_WS/src -> $WS/src"
  cp -a "$BASE_WS/src" "$INIT_TMP"
  mv "$INIT_TMP" "$WS/src"; trap - EXIT
  printf '%s\n' "Phase 1 staging workspace (overlay_sync.sh init): build_overlay.sh --promote-to must never move it into $BASE_WS." >"$WS/.ttaw-no-promote"
  need_ws
  g rev-parse -q --verify 'refs/ttaw/underlay^{commit}' >/dev/null || die "the copy lost refs/ttaw/underlay (overlay_plan.py would need the network)"
  show_state
  [ -z "$(g status --porcelain -uall -- "$PKG_REL")" ] || die "the planner worktree in the copy is not clean"
  log "init done"
}

# ------------------------------------------------------------------------------------------------------ apply
cmd_apply() {
  [ $# -eq 0 ] || die "apply takes no arguments"
  need_ws
  local d m
  for m in $MODULES; do
    select_module "$m"
    if [ -f "$PATCH" ]; then
      if g apply --check -R "$PATCH" 2>/dev/null; then
        log "patch already applied: $PATCH"
      elif g apply --check "$PATCH"; then
        g apply "$PATCH"; log "applied $PATCH"
      else
        die "$PATCH does not apply to $UNI (worktree diverged from the pin? 'export' keeps your edits, 'revert' removes the applied patch)"
      fi
    else
      log "no tracked patch yet ($PATCH): nothing to apply to the $m"
    fi
  done
  select_module planner
  mkdir -p "$UNI/$SYNC_REL"
  for d in $(overlay_pkgs); do
    rsync -a --delete "$OVERLAY/src/$d/" "$UNI/$SYNC_REL/$d/"
    log "synced overlay/src/$d -> $UNI/$SYNC_REL/$d"
  done
  write_stamp
  log "wrote $STAMP"
}

# ------------------------------------------------------------------------------------------------------ build
cmd_build() {
  local a pins=(--pin autoware_diffusion_planner --pin autoware_lidar_centerpoint)
  for a in "$@"; do
    case "$a" in --ws|--ws=*|--promote-to|--promote-to=*) die "build refuses $a: it always builds in $WS and never promotes" ;; esac
  done
  need_ws; select_module planner
  if [ -f "$UNI/$SYNC_REL/autoware_tt_client/package.xml" ]; then pins+=(--pin autoware_tt_client)
  elif grep -q 'autoware_tt_client' "$UNI/$PKG_REL/package.xml" 2>/dev/null; then die "the planner depends on autoware_tt_client but the package is not in $UNI/$SYNC_REL: run '$0 apply'"; fi
  write_stamp
  log "build_overlay.sh --ws $WS ${pins[*]} $*"
  "$SCRIPT_DIR/build_overlay.sh" --ws "$WS" "${pins[@]}" "$@"
}

# ------------------------------------------------------------------------------------------------------ export
cmd_export() {
  local out a b wa wb d
  out=""
  while [ $# -gt 0 ]; do
    case "$1" in
      --out)    [ $# -ge 2 ] || die "--out needs a value"; out="$2"; shift 2 ;;
      --module) [ $# -ge 2 ] || die "--module needs a value"; select_module "$2"; shift 2 ;;
      *) die "export: unknown argument '$1'" ;;
    esac
  done
  need_ws
  [ -n "$out" ] || out="$PATCH"
  local bad; bad="$(outside_changes)"
  [ -z "$bad" ] || die "modified or untracked files outside the allowed module paths (and outside $SYNC_REL/):
$bad"
  for d in $(overlay_pkgs); do
    [ -d "$UNI/$SYNC_REL/$d" ] || continue
    diff -rq -x __pycache__ "$OVERLAY/src/$d" "$UNI/$SYNC_REL/$d" >/dev/null || die "$UNI/$SYNC_REL/$d differs from $OVERLAY/src/$d: edit overlay/src (the source of truth) and run apply, or copy your edits back first"
  done
  tmp="$(mktemp "${TMPDIR:-/tmp}/overlay_sync_patch.XXXXXX")"; trap 'rm -f "$tmp" "$tmp".*' EXIT   # tmp is global on purpose: the EXIT trap runs after this function
  make_diff "$tmp"
  [ -s "$tmp" ] || die "the $MOD worktree equals the pin: nothing to export"
  # route A: git diff --numstat against the pin; route B: git apply --numstat of the patch we are about to write
  make_diff "$tmp.a" --numstat; make_diff "$tmp.w" --numstat -w
  g apply --numstat "$tmp" >"$tmp.b"
  diff <(sort "$tmp.a") <(sort "$tmp.b") >/dev/null || { echo "route A (git diff --numstat):"; cat "$tmp.a"; echo "route B (git apply --numstat):"; cat "$tmp.b"; die "the two line counts disagree"; }
  # pristine tree: the patch must apply to HEAD itself, not only to this worktree; and it must reverse cleanly here
  local idx; idx="$(mktemp -u "${TMPDIR:-/tmp}/overlay_sync_idx.XXXXXX")"
  GIT_INDEX_FILE="$idx" git -C "$UNI" read-tree HEAD
  GIT_INDEX_FILE="$idx" git -C "$UNI" apply --cached --check "$tmp" || { rm -f "$idx"; die "the exported patch does not apply to the pristine pinned tree"; }
  rm -f "$idx"
  g apply --check -R "$tmp" || die "the exported patch does not reverse cleanly on this worktree"
  mkdir -p "$(dirname "$out")"
  if [ -f "$out" ] && cmp -s "$tmp" "$out"; then log "patch unchanged: $out"; else install -m 0644 "$tmp" "$out"; log "wrote $out ($(wc -l <"$out") lines, sha256 $(sha256sum "$out" | cut -c1-12))"; fi
  echo "added removed file   (git diff --numstat HEAD, = git apply --numstat of the patch)"
  sort -k3 "$tmp.a" | awk -F'\t' '{ printf "%5s %7s %s\n", $1, $2, $3 }'
  read -r a b < <(awk -F'\t' '{ a += ($1 == "-" ? 0 : $1); b += ($2 == "-" ? 0 : $2) } END { print a + 0, b + 0 }' "$tmp.a")
  read -r wa wb < <(awk -F'\t' '{ a += ($1 == "-" ? 0 : $1); b += ($2 == "-" ? 0 : $2) } END { print a + 0, b + 0 }' "$tmp.w")
  echo "total: +$a -$b = $((a + b)) changed lines; ignoring whitespace (-w): +$wa -$wb = $((wa + wb))$([ "$((a + b))" = "$((wa + wb))" ] || echo "   <- whitespace churn of $((a + b - wa - wb)) lines")"
  if [ "$out" = "$PATCH" ]; then write_stamp; log "refreshed $STAMP"; fi
}

# ------------------------------------------------------------------------------------------------------ revert / status
cmd_revert() {
  [ $# -eq 0 ] || die "revert takes no arguments"
  need_ws
  local d m
  for m in $MODULES; do
    select_module "$m"
    [ -f "$PATCH" ] || continue
    if g apply --check -R "$PATCH" 2>/dev/null; then
      local tmp; tmp="$(mktemp "${TMPDIR:-/tmp}/overlay_sync_rev.XXXXXX")"
      make_diff "$tmp"
      cmp -s "$tmp" "$PATCH" || { rm -f "$tmp"; die "the $m worktree is not exactly pin + tracked patch (extra edits): run '$0 export${m:+ --module $m}' first, or undo them by hand"; }
      rm -f "$tmp"
      g apply -R "$PATCH"; log "reverted $PATCH"
    else
      [ -z "$(g status --porcelain -uall -- "$PKG_REL")" ] || die "the tracked patch is not applied but the $m worktree is not clean: not touching it"
      log "the tracked patch $PATCH_NAME is not applied"
    fi
  done
  select_module planner
  for d in $(overlay_pkgs); do
    if [ -d "$UNI/$SYNC_REL/$d" ]; then
      rm -rf "$UNI/$SYNC_REL/$d"; log "removed $UNI/$SYNC_REL/$d"
      # a package built from the removed sources would shadow the underlay (overlay_check.py verify: "stale package"): drop its build products too
      rm -rf "$WS/install/$d" "$WS/build/$d"; log "removed $WS/install/$d and $WS/build/$d (do not revert while a build or simulator uses $WS)"
    fi
  done
  rmdir "$UNI/$SYNC_REL" 2>/dev/null || true
  rm -f "$STAMP"
}

cmd_status() {
  [ $# -eq 0 ] || die "status takes no arguments"
  need_ws; show_state
  local bad; bad="$(outside_changes)"; [ -z "$bad" ] || log "modified outside the allowed paths: $(echo "$bad" | paste -sd' ' -)"
}

case "$CMD" in
  init) cmd_init "$@" ;;
  apply) cmd_apply "$@" ;;
  build) cmd_build "$@" ;;
  export) cmd_export "$@" ;;
  revert) cmd_revert "$@" ;;
  status) cmd_status "$@" ;;
  *) die "unknown command '$CMD' (init, apply, build, export, revert, status; see --help)" ;;
esac
