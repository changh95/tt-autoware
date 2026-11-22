"""check_onnx.py FILE.onnx [--json OUT] - the input and output contract of autoware_tensorrt_bevformer (src/bevformer_inference_engine.cpp binds engine tensors by NAME)
and the structure of the Route A graph. Exit 0 when everything matches. Run in the pinned venv (onnx)."""
import argparse
import collections
import json
import sys

import onnx

EXPECT_IN = {"image": [1, 6, 3, 736, 1280], "prev_bev": [22500, 1, 256], "use_prev_bev": [1], "can_bus": [18], "lidar2img": [1, 6, 4, 4]}
EXPECT_OUT = ["bev_embed", "outputs_classes", "outputs_coords"]
EXPECT_OPS = {"ModulatedDeformableConv2dTRT": 26, "MultiScaleDeformableAttnTRT": 12, "RotateTRT": 1, "BatchNormalization": 26, "Softmax": 6, "Identity": 4}
EXPECT_NODES = 8243

ap = argparse.ArgumentParser()
ap.add_argument("onnx")
ap.add_argument("--json")
a = ap.parse_args()
m = onnx.load(a.onnx)
g = m.graph
init = {i.name for i in g.initializer}


def dims(v):
    return [d.dim_value if d.dim_value else d.dim_param for d in v.type.tensor_type.shape.dim]


ins = {i.name: dims(i) for i in g.input if i.name not in init}
outs = [o.name for o in g.output]
ops = collections.Counter(n.op_type for n in g.node)
domains = sorted({n.domain for n in g.node})
res = {"file": a.onnx, "ir_version": m.ir_version, "opsets": [(o.domain, o.version) for o in m.opset_import], "producer": "%s %s" % (m.producer_name, m.producer_version),
       "nodes": len(g.node), "inputs": ins, "outputs": outs, "ops_of_interest": {k: ops.get(k, 0) for k in EXPECT_OPS}, "node_domains": domains, "checks": {}}
c = res["checks"]
c["inputs_names_and_shapes"] = ins == EXPECT_IN
c["outputs_names"] = outs == EXPECT_OUT
c["no_aten_domain_nodes"] = all(d in ("", "ai.onnx") for d in domains)
c["plugin_and_structure_counts"] = all(ops.get(k, 0) == v for k, v in EXPECT_OPS.items())
c["node_count_8243"] = len(g.node) == EXPECT_NODES
c["opset_13_only"] = res["opsets"] == [("", 13)]
res["ok"] = all(c.values())
for k, v in c.items():
    print("%-32s %s" % (k, "ok" if v else "MISMATCH"))
print("inputs:", ins)
print("outputs:", outs, " nodes:", len(g.node), " ops:", res["ops_of_interest"])
if a.json:
    json.dump(res, open(a.json, "w"), indent=1)
sys.exit(0 if res["ok"] else 1)
