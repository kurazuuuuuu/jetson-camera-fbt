"""<in.onnx> -> <out>_static.onnx (batch fixed to 1) and <out>_dla.onnx (same maths, HardSigmoid and
large MaxPools rewritten into DLA-friendly ops). Verifies both against the original on CPU."""
import sys
import onnx,numpy as np,onnxruntime as ort
from onnx import helper as H,numpy_helper as N
src,out=sys.argv[1:3]
m=onnx.load(src);g=m.graph
g.input[0].type.tensor_type.shape.dim[0].Clear();g.input[0].type.tensor_type.shape.dim[0].dim_value=1
sh=[d.dim_value for d in g.input[0].type.tensor_type.shape.dim];del g.value_info[:]
r=ort.InferenceSession(src,providers=['CPUExecutionProvider']);np.random.seed(0);x=np.random.randn(*sh).astype(np.float32);ref=r.run(None,{'input':x})
for o,v in zip(g.output,ref):
    t=o.type.tensor_type.shape;del t.dim[:]
    for d in v.shape: t.dim.add().dim_value=d
del r
# fold the dynamic Shape->Slice->Concat->Reshape before the head
init={i.name:i for i in g.initializer};prod={o:n for n in g.node for o in n.output}
use={}
for n in g.node:
    for i in n.input: use.setdefault(i,[]).append(n)
for n in [n for n in g.node if n.op_type=='Reshape']:
    if n.input[1] in init: continue
    K=ref[0].shape[1];g.initializer.append(N.from_array(np.array([1,K,-1],np.int64),n.name+'_s'));n.input[1]=n.name+'_s'
def prune():
    while True:
        used={i for n in g.node for i in n.input}|{o.name for o in g.output}
        dead=[n for n in g.node if not any(o in used for o in n.output)]
        if not dead: break
        for n in dead: g.node.remove(n)
    used={i for n in g.node for i in n.input}
    for i in [i for i in g.initializer if i.name not in used]: g.initializer.remove(i)
def check(p):
    s=ort.InferenceSession(p,providers=['CPUExecutionProvider']);q=s.run(None,{'input':x});d=max(float(abs(a-b).max()) for a,b in zip(ref,q));top=float(max(a.max() for a in ref));print(p.split('/')[-1],'max diff',d,'output max',top);assert d<1e-3*max(top,1),'differs from the original';del s
prune();onnx.checker.check_model(m);onnx.save(m,out+'_static.onnx');check(out+'_static.onnx')
at=lambda n:{a.name:H.get_attribute_value(a) for a in n.attribute}
const={o:N.to_array(at(n)['value']) for n in g.node if n.op_type=='Constant' for o in n.output}
for n in list(g.node):
    k=list(g.node).index(n)
    if n.op_type=='HardSigmoid':
        c=prod[n.input[0]];assert c.op_type=='Conv' and len(use[c.output[0]])==1,(n.name,c.op_type)
        a=at(n);al,be=a.get('alpha',.2),a.get('beta',.5)
        for idx,f in((1,lambda w:w*al),(2,lambda w:w*al+be)):
            w=N.to_array(init[c.input[idx]]).copy();nm=c.input[idx]+'_hs';g.initializer.append(N.from_array(f(w).astype(np.float32),nm));c.input[idx]=nm
        for nm,v in(('_lo',0),('_hi',1)): g.initializer.append(N.from_array(np.float32(v),n.name+nm))
        g.node.insert(k,H.make_node('Clip',[n.input[0],n.name+'_lo',n.name+'_hi'],list(n.output),name=n.name+'_clip'));g.node.remove(n)
    if n.op_type=='MaxPool' and at(n)['kernel_shape'][0]>8:
        a=at(n);ks=a['kernel_shape'][0];assert (ks-1)%4==0 and list(a['strides'])==[1,1] and a['pads'][0]==ks//2;c=(ks-1)//4;cur=n.input[0]
        for j in range(c):
            o=n.output[0] if j==c-1 else f'{n.name}_{j}'
            g.node.insert(k+j,H.make_node('MaxPool',[cur],[o],name=f'{n.name}_p{j}',kernel_shape=[5,5],strides=[1,1],pads=[2,2,2,2]));cur=o
        g.node.remove(n)
prune();onnx.checker.check_model(m);onnx.save(m,out+'_dla.onnx');check(out+'_dla.onnx')
