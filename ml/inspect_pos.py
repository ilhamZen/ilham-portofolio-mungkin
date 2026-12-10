"""Shows where the traced constants (position) hide inside the exported decoder graph."""
import onnx
from onnx import numpy_helper

m = onnx.load("models/pip_v3_decoder.onnx", load_external_data=False)
print("ir", m.ir_version, "opset", m.opset_import)
# find nodes that consume position_ids
consumers = [n for n in m.graph.node if "position_ids" in n.input]
for n in consumers[:6]:
    print("consume", n.op_type, n.name, list(n.input), list(n.output))
for name in ("atol", "position_ids_scaled"):
    pass
init = {i.name: i for i in m.graph.initializer}
for n in consumers[:3]:
    for i in n.input:
        t = init.get(i)
        if t is not None and t.dims and t.dims[0] <= 512 and len(t.dims) <= 2:
            a = numpy_helper.to_array(t)
            print(" init", i, a.shape, a.dtype, a.flatten()[:8])
print("total inits", len(init))
