# Store weights as fp16 but compute in fp32: every float initializer becomes fp16 + a Cast node back to float.
import onnx, numpy as np, sys
from onnx import numpy_helper, helper, TensorProto
m = onnx.load(sys.argv[1]); g = m.graph
new_inits, casts = [], []
for init in g.initializer:
    a = numpy_helper.to_array(init)
    if a.dtype == np.float32 and a.size >= 64:
        h = numpy_helper.from_array(a.astype(np.float16), init.name + '_h')
        new_inits.append(h)
        casts.append(helper.make_node('Cast', [init.name + '_h'], [init.name], to=TensorProto.FLOAT))
    else:
        new_inits.append(init)
del g.initializer[:]; g.initializer.extend(new_inits)
nodes = list(g.node); del g.node[:]; g.node.extend(casts + nodes)
onnx.checker.check_model(m); onnx.save(m, sys.argv[2])
