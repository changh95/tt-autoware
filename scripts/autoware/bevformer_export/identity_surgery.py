"""identity_surgery.py IN.onnx OUT.onnx - replace the no-op `resolve_conj` / `resolve_neg` nodes (domain org.pytorch.aten) by Identity and drop the aten opset import.

torch 1.12.1's ONNX_FALLTHROUGH export leaves these four nodes on the integer `spatial_shapes` tensor that feeds three MultiScaleDeformableAttn nodes. For an integer
tensor both ops are identities. TensorRT 10.8's ONNX parser refuses them ("Plugin not found ... org.pytorch.aten"). Run in the pinned venv (onnx 1.13.1)."""
import sys

import onnx
from onnx import helper

m = onnx.load(sys.argv[1])
n_fix = 0
for i, n in enumerate(m.graph.node):
    if n.domain == "org.pytorch.aten" and n.op_type in ("resolve_conj", "resolve_neg"):
        m.graph.node[i].CopyFrom(helper.make_node("Identity", list(n.input), list(n.output), name=n.name.replace("resolve_", "identity_")))
        n_fix += 1
keep = [o for o in m.opset_import if o.domain != "org.pytorch.aten"]
del m.opset_import[:]
m.opset_import.extend(keep)
onnx.save(m, sys.argv[2])
print("identity_surgery: replaced %d no-op aten nodes by Identity" % n_fix)
if n_fix != 4:
    print("identity_surgery: WARNING expected 4 nodes (the reconnaissance run had 4)", file=sys.stderr)
