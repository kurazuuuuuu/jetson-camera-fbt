"""export_head.py <x_head.onnx> <out.bin>: head weights as little-endian f32 for tool/head.hpp"""
import sys
import onnx,numpy as np
from onnx import numpy_helper as N
m=onnx.load(sys.argv[1]);W={i.name:N.to_array(i) for i in m.graph.initializer}
W.update({n.output[0]:N.to_array(n.attribute[0].t) for n in m.graph.node if n.op_type=='Constant'})
L=[]
for n in m.graph.node:
    c=[(W[i].shape,W[i].ravel()[:2].tolist()) for i in n.input if i in W];print(n.op_type,n.name,c)
    for i in n.input:
        if i in W and W[i].dtype==np.float32: L.append(W[i])
if len(sys.argv)>2:
    with open(sys.argv[2],'wb') as f:
        for a in L: f.write(a.tobytes())
    print([a.shape for a in L])
