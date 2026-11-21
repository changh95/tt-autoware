#!/usr/bin/env python3
"""patch_rviz_config.py SRC DST - copy autoware.rviz with the changes rviz_assist.py needs (text edits, the file is not re-serialised).

1. The two map displays (PointCloudMap, Lanelet2VectorMap) read /ttaw/map/pointcloud_map and /ttaw/map/vector_map_marker, durability Volatile,
   instead of the latched /map/... topics. RViz's Reset button clears the displays and a latched topic is not sent again, so the map
   vanished; rviz_assist.py republishes both topics every few seconds.
2. A MarkerArray display "TT collision" on /ttaw/collision/markers (the collision report of rviz_assist.py).
Fails (exit 1) when a pattern is not found, so a changed RViz config is noticed instead of silently skipped.
"""
import re
import sys

NEW_DISPLAY = """    - Class: rviz_default_plugins/MarkerArray
      Enabled: true
      Name: TT collision
      Namespaces: {}
      Topic:
        Depth: 5
        Durability Policy: Volatile
        History Policy: Keep Last
        Reliability Policy: Reliable
        Value: /ttaw/collision/markers
      Value: true
"""


def main():
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    src, dst = sys.argv[1:]
    lines = open(src).read().split("\n")
    # 1. map topics: the "Durability Policy" line sits a few lines above the "Value: /map/..." line of the same Topic block
    for topic in ("/map/pointcloud_map", "/map/vector_map_marker"):
        idx = [i for i, l in enumerate(lines) if l.strip() == f"Value: {topic}"]
        if len(idx) != 1:
            sys.exit(f"patch_rviz_config: expected exactly one 'Value: {topic}' in {src}, found {len(idx)}")
        i = idx[0]
        for j in range(i - 1, i - 8, -1):
            if lines[j].strip().startswith("Durability Policy:"):
                lines[j] = re.sub(r"Durability Policy:.*", "Durability Policy: Volatile", lines[j])
                break
        else:
            sys.exit(f"patch_rviz_config: no 'Durability Policy' line above {topic}")
        lines[i] = lines[i].replace(topic, "/ttaw" + topic)
    # 2. collision display: first item of the top-level Displays list
    try:
        vm = lines.index("Visualization Manager:")
        top = next(i for i in range(vm, len(lines)) if lines[i] == "  Displays:")
    except (ValueError, StopIteration):
        sys.exit("patch_rviz_config: 'Visualization Manager:' / '  Displays:' not found")
    lines[top + 1:top + 1] = NEW_DISPLAY.rstrip("\n").split("\n")
    open(dst, "w").write("\n".join(lines))
    print(f"patch_rviz_config: wrote {dst}")


main()
