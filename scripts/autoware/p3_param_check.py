#!/usr/bin/env python3
"""p3_param_check.py - check the EFFECTIVE parameters of a running CenterPoint node (a `ros2 param dump` of it) and compare them with a reference node's dump.
Used by replay_cp_inside.sh and run_logging_p3.sh inside the Autoware container (PyYAML exists there).

    p3_param_check.py --backend tensorrt|tt [--url URL] --eff DUMP.yaml [--ref REFERENCE_DUMP.yaml]
1. the backend really is the requested one: tt needs backend == "tt" and tt.server_url == URL; tensorrt needs backend unset (the pristine node has no such
   parameter) or "tensorrt". Not as requested -> exit 3 (the parameter file did not reach the node: nothing recorded from that node would mean what it says).
2. with --ref: every other key must be EQUAL between the two nodes. Ignored on purpose (they change with the backend or the replay): use_sim_time, backend, tt.*,
   qos_overrides./clock.*. Differences are listed (at most 60), the exit code stays 0 (the report counts them).
The first output line is the backend line, the second the comparison line (replay_cp_inside.sh logs both).
"""
import argparse
import sys

import yaml

IGNORED = ("use_sim_time", "backend", "tt.*", "qos_overrides./clock.*")


def load(path):
    doc = yaml.safe_load(open(path, encoding="utf-8")) or {}
    nodes = [k for k, v in doc.items() if isinstance(v, dict) and isinstance(v.get("ros__parameters"), dict)]
    if len(nodes) != 1:
        sys.exit("cannot read %s (nodes with ros__parameters: %r)" % (path, nodes))
    flat = {}

    def walk(d, pre):
        for k, v in d.items():
            if isinstance(v, dict):
                walk(v, pre + k + ".")
            else:
                flat[pre + k] = v
    walk(doc[nodes[0]]["ros__parameters"], "")
    return flat


def ignored(k):
    return k == "use_sim_time" or k == "backend" or k.startswith("tt.") or k.startswith("qos_overrides./clock.")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--backend", required=True, choices=("tensorrt", "tt"))
    ap.add_argument("--url", default="")
    ap.add_argument("--eff", required=True)
    ap.add_argument("--ref", default="")
    a = ap.parse_args()
    eff = load(a.eff)
    got = eff.get("backend")
    ok = (got == "tt" and eff.get("tt.server_url") == a.url) if a.backend == "tt" else (got in (None, "tensorrt"))
    print("effective node backend: %r, tt.server_url: %r, tt.request_timeout_ms: %r -> %s" % (got, eff.get("tt.server_url"), eff.get("tt.request_timeout_ms"),
          "as requested (%s)" % a.backend if ok else "NOT AS REQUESTED (backend %s%s)" % (a.backend, " " + a.url if a.backend == "tt" else "")))
    if a.ref:
        ref = load(a.ref)
        diffs = []
        for k in sorted(set(ref) | set(eff)):
            if ignored(k):
                continue
            if k not in eff:
                diffs.append("only in the reference: %s = %r" % (k, ref[k]))
            elif k not in ref:
                diffs.append("only in this node: %s = %r" % (k, eff[k]))
            elif ref[k] != eff[k]:
                diffs.append("differs: %s reference %r this node %r" % (k, ref[k], eff[k]))
        print("effective node parameters against the reference node (%s): %d reference keys, %d node keys, %d differences (ignored on purpose: %s)" % (
            a.ref, len(ref), len(eff), len(diffs), ", ".join(IGNORED)))
        for d in diffs[:60]:
            print("  " + d)
    else:
        print("no reference given: this node's parameters are the reference of later runs (%d keys)" % len(eff))
    return 0 if ok else 3


if __name__ == "__main__":
    sys.exit(main())
