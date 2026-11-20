#!/usr/bin/env bash
# rviz_mouse.sh - swap the middle and right mouse buttons while an RViz window has the keyboard focus.
#
# RViz's camera controllers (TopDownOrtho, Orbit, ThirdPersonFollower) use: left drag = rotate, middle drag = pan, right drag or wheel = zoom.
# With the swap: left drag = rotate, MIDDLE drag = ZOOM, RIGHT drag = PAN. RViz has no setting for this, so the buttons are swapped on the X
# input devices (xinput set-button-map on every physical pointer device: Qt5 ignores xmodmap's core pointer map, tested in a nested X
# server with PyQt5 5.15). Only buttons 2 and 3 are swapped; extra buttons keep their numbers. The swap is X11 only (not Wayland).
#
# USAGE  scripts/autoware/rviz_mouse.sh <command>
#   status   print the button map of every physical pointer device
#   on       swap buttons 2 and 3 now (all applications!)
#   off      restore buttons 2 and 3 now
#   watch    foreground: swap only while the focused window is RViz, restore otherwise and on exit (Ctrl-C)
#   start    run 'watch' in the background (pid file $TTAW_RVIZ_MOUSE_PID, log next to it)
#   stop     stop the background watcher and restore the buttons
# The first click that gives RViz the focus is still unswapped (the focus is only known after that click). A device refuses a new map
# while one of its buttons is held; the watcher then simply retries on the next tick.
# Manual revert if anything is left swapped:  xinput list   then   xinput set-button-map <id> 1 2 3 4 5 6 7 8 9 ...
set -euo pipefail

PIDFILE="${TTAW_RVIZ_MOUSE_PID:-${TTAW_HOME:-$HOME/ttaw-phase0}/tmp/rviz_mouse.pid}"
INTERVAL="${TTAW_RVIZ_MOUSE_INTERVAL:-0.25}"
die() { echo "rviz_mouse.sh: $*" >&2; exit 1; }
usage() { sed -n '2,/^set -euo/p' "${BASH_SOURCE[0]}" | sed '$d' | sed 's/^# \{0,1\}//'; }

need() { command -v "$1" >/dev/null 2>&1 || die "$1 not found (apt install x11-utils xinput)"; }
need_x() { need xinput; need xprop; [ -n "${DISPLAY:-}" ] || die "DISPLAY is not set (an X11 session is needed)"; }

# ids of the physical pointer devices (slaves, not the XTEST helper)
pointer_ids() {
  local list; list="$(xinput list)"
  grep -E 'slave +pointer' <<<"$list" | grep -v XTEST | sed -n 's/.*id=\([0-9][0-9]*\).*/\1/p' || true
}

# set_swap on|off : change every device whose map is in the other state; prints the number of devices changed, nonzero rc on a refusal
set_swap() {
  local want="$1" id map new rc=0 changed=0 from to
  if [ "$want" = on ]; then from="2 3"; to="3 2"; else from="3 2"; to="2 3"; fi
  for id in $(pointer_ids); do
    map="$(xinput get-button-map "$id" 2>/dev/null)" || continue
    # shellcheck disable=SC2086
    set -- $map
    [ "$#" -ge 3 ] || continue
    [ "$1 $2 $3" = "1 ${from}" ] || continue            # already in the wanted state, or a map we do not recognise: leave it alone
    new="1 $to ${*:4}"
    # shellcheck disable=SC2086
    if xinput set-button-map "$id" $new 2>/dev/null; then changed=$((changed + 1)); else rc=1; fi
  done
  echo "$changed"
  return $rc
}

status() {
  local id
  for id in $(pointer_ids); do
    printf '%-4s %-42s %s\n' "$id" "$(xinput list --name-only "$id" 2>/dev/null || echo '?')" "$(xinput get-button-map "$id" 2>/dev/null | cut -d' ' -f1-5)"
  done
}

focused_is_rviz() {
  local w cls
  w="$(xprop -root _NET_ACTIVE_WINDOW 2>/dev/null | awk '{print $NF}')" || return 1
  case "$w" in 0x*) ;; *) return 1 ;; esac
  cls="$(xprop -id "$w" WM_CLASS 2>/dev/null || true)"
  case "$cls" in *[Rr][Vv][Ii][Zz]*) return 0 ;; *) return 1 ;; esac
}

watch() {
  local state=off want n
  trap 'set_swap off >/dev/null || true; exit 0' INT TERM
  trap 'set_swap off >/dev/null || true' EXIT
  echo "rviz_mouse.sh: watching (swap while RViz is focused); Ctrl-C or '$0 stop' restores" >&2
  while :; do
    if focused_is_rviz; then want=on; else want=off; fi
    if [ "$want" != "$state" ]; then
      if n="$(set_swap "$want")"; then state="$want"; echo "$(date +%H:%M:%S) buttons ${want} ($n devices)" >&2; fi
    fi
    sleep "$INTERVAL"
  done
}

cmd="${1:-}"
case "$cmd" in
  status) need_x; status ;;
  on)     need_x; n="$(set_swap on)" && echo "swapped on $n device(s): middle = zoom, right = pan (in RViz)"; status ;;
  off)    need_x; n="$(set_swap off)" && echo "restored on $n device(s)"; status ;;
  watch)  need_x; watch ;;
  start)  need_x
          mkdir -p "$(dirname "$PIDFILE")"
          if [ -f "$PIDFILE" ] && kill -0 "$(cat "$PIDFILE")" 2>/dev/null; then echo "already running (pid $(cat "$PIDFILE"))"; exit 0; fi
          nohup "${BASH_SOURCE[0]}" watch >"${PIDFILE%.pid}.log" 2>&1 &
          echo $! >"$PIDFILE"; echo "started watcher pid $! (log ${PIDFILE%.pid}.log); stop with: $0 stop" ;;
  stop)   need_x
          if [ -f "$PIDFILE" ] && kill -0 "$(cat "$PIDFILE")" 2>/dev/null; then kill "$(cat "$PIDFILE")"; sleep 0.5; fi
          rm -f "$PIDFILE"; n="$(set_swap off || true)"; echo "stopped; restored on ${n:-0} device(s)"; status ;;
  -h|--help|help|"") usage ;;
  *) usage >&2; die "unknown command: $cmd" ;;
esac
