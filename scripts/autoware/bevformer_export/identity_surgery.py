"""identity_surgery.py IN.onnx OUT.onnx - replace the no-op `resolve_conj` / `resolve_neg` nodes (domain org.pytorch.aten) by Identity and drop the aten opset import.

torch 1.12.1's ONNX_FALLTHROUGH export leaves these four nodes on the integer `spatial_shapes` tensor that feeds three MultiScaleDeformableAttn nodes. For an integer
tensor both ops are identities. TensorRT 10.8's ONNX parser refuses them ("Plugin not found ... org.pytorch.aten"). Run in the pinned venv (onnx 1.13.1)."""
import sys

import onnx
from onnx import helper

EXPECTED_NODES = 4
m = onnx.load(sys.argv[1])
n_fix = 0
for i, n in enumerate(m.graph.node):
    if n.domain == "org.pytorch.aten" and n.op_type in ("resolve_conj", "resolve_neg"):
        m.graph.node[i].CopyFrom(helper.make_node("Identity", list(n.input), list(n.output), name=n.name.replace("resolve_", "identity_")))
        n_fix += 1
keep = [o for o in m.opset_import if o.domain != "org.pytorch.aten"]
del m.opset_import[:]
m.opset_import.extend(keep)
print("identity_surgery: replaced %d no-op aten nodes by Identity" % n_fix)
if n_fix != EXPECTED_NODES:      # a gate, not a warning: a graph that changed under the export must not produce a file silently (nothing is written)
    print("identity_surgery: ERROR expected %d nodes (the reconnaissance run had %d), found %d: not writing %s" % (EXPECTED_NODES, EXPECTED_NODES, n_fix, sys.argv[2]), file=sys.stderr)
    sys.exit(1)
onnx.save(m, sys.argv[2])
