#!/usr/bin/env bash
# Common environment for tt-autoware scripts. Source it: `source scripts/env.sh`.
# Machine-specific values (docker path, DOCKER_HOST, data dirs, chip lock) live OUTSIDE the repo in
# ${TTAW_HOME:-$HOME/ttaw-phase0}/env.local.sh so this file stays portable (Machine 1, QB2, ...).
export TTAW_HOME="${TTAW_HOME:-$HOME/ttaw-phase0}"
# env.local.sh only supplies this machine's DEFAULTS: a value the caller set (for example
# `AUTOWARE_DATA=/other scripts/autoware/run.sh`) must win, so remember it across the source.
# Note: that includes values left in the shell by an EARLIER `source env.sh` for another TTAW_HOME. To switch homes in the
# same shell use a subshell: `env TTAW_HOME=/x AUTOWARE_DATA=/x/data bash -c 'source scripts/env.sh; ...'`.
_ttaw_keep_data="${TTAW_DATA-}"; _ttaw_keep_aw="${AUTOWARE_DATA-}"
_ttaw_keep_lock="${TTAW_CHIP_LOCK-}"; _ttaw_keep_hf="${HF_BIN-}"
if [ -f "$TTAW_HOME/env.local.sh" ]; then
  # shellcheck disable=SC1091
  . "$TTAW_HOME/env.local.sh"
fi
[ -n "$_ttaw_keep_data" ] && TTAW_DATA="$_ttaw_keep_data"
[ -n "$_ttaw_keep_aw" ] && AUTOWARE_DATA="$_ttaw_keep_aw"
[ -n "$_ttaw_keep_lock" ] && TTAW_CHIP_LOCK="$_ttaw_keep_lock"
[ -n "$_ttaw_keep_hf" ] && HF_BIN="$_ttaw_keep_hf"
unset _ttaw_keep_data _ttaw_keep_aw _ttaw_keep_lock _ttaw_keep_hf
: "${TTAW_DATA:=$HOME/data/tt-autoware}"
: "${AUTOWARE_DATA:=$HOME/autoware_data}"
: "${TTAW_CHIP_LOCK:=/tmp/ttaw-chip.lock}"
export TTAW_DATA AUTOWARE_DATA TTAW_CHIP_LOCK
[ -z "${HF_BIN-}" ] || export HF_BIN
export TTAW_REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
