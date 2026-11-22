#!/bin/bash
# usage: probe_sync.sh OUTFILE BUSY_MS   (bag mounted at /bag)
source /ws/install/setup.bash
ros2 run sync_probe sync_probe --ros-args -p busy_ms:=$2 > $1 2>&1 &
NP=$!
sleep 3
ros2 bag play /bag --delay 2 --disable-keyboard-controls > $1.play 2>&1
sleep 3
kill -INT $NP; sleep 1; kill -9 $NP 2>/dev/null
grep -c SET $1
