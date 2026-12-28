"""make_dla.py <x_dla.onnx (static)> <out_prefix>: GlobalAveragePool -> cascaded AveragePool (window<=8), then split
into <out>_bb.onnx (backbone+neck+keypoint conv, for the DLA) and <out>_head.onnx (tokens -> simcc). For rtmdet no split."""
import sys
import onnx,numpy as np,onnxruntime as ort
from onnx import helper as H,shape_inference as SI,utils
src,out=sys.argv[1:3];m=SI.infer_shapes(onnx.load(src));g=m.graph
S={v.name:[d.dim_value for d in v.type.tensor_type.shape.dim] for v in list(g.value_info)+list(g.input)+list(g.output)}
def split(n):
    r=[]
    while n>1:
        f=next((k for k in range(8,1,-1) if n%k==0),None);assert f,n
        r.append(f);n//=f
    return r
for n in [n for n in g.node if n.op_type=='GlobalAveragePool']:
    k=list(g.node).index(n);a,b=(split(v) for v in S[n.input[0]][2:]);L=max(len(a),len(b));a+=[1]*(L-len(a));b+=[1]*(L-len(b));cur=n.input[0]
    print(n.name,S[n.input[0]],list(zip(a,b)))
    for j,(x,y) in enumerate(zip(a,b)):
        o=n.output[0] if j==L-1 else f'{n.name}_{j}'
        g.node.insert(k+j,H.make_node('AveragePool',[cur],[o],name=f'{n.name}_p{j}',kernel_shape=[x,y],strides=[x,y],count_include_pad=1));cur=o
    g.node.remove(n)
# DLA has no broadcasting multiply: blow the 1x1 SE weights up to HxW with nearest Resize (scale<=32 each)
S={**S,**{v.name:[d.dim_value for d in v.type.tensor_type.shape.dim] for v in SI.infer_shapes(m).graph.value_info}}
from onnx import numpy_helper as N
init={i.name for i in g.initializer}|{o for n in g.node if n.op_type=='Constant' for o in n.output};g.initializer.append(N.from_array(np.zeros(0,np.float32),'roi0'))
for n in [n for n in g.node if n.op_type=='Mul' and not set(n.input)&init]:
    a,b=(S.get(i) for i in n.input)
    if not(a and b and len(a)==4 and len(b)==4) or a==b: continue
    j=0 if a[2:]==[1,1] else 1;h,w=(b if j==0 else a)[2:];k=list(g.node).index(n);cur=n.input[j]
    st=[(h,w)] if max(h,w)<=16 or (h%8 and max(h,w)<=32) else [(8,w//(h//8)),(h//8,h//8)]
    assert st[0][0]*(st[1][0] if len(st)>1 else 1)==h and st[0][1]*(st[1][1] if len(st)>1 else 1)==w,(h,w,st)
    for q,(x,y) in enumerate(st):
        c=f'{n.name}_sc{q}';g.initializer.append(N.from_array(np.array([1,1,x,y],np.float32),c));o=f'{n.name}_up{q}'
        g.node.insert(k+q,H.make_node('Resize',[cur,'roi0',c],[o],name=o,mode='nearest',coordinate_transformation_mode='asymmetric',nearest_mode='floor'));cur=o
    n.input[j]=cur;print('expand',n.name,(h,w),st)
del g.value_info[:];p=out+'_full.onnx';onnx.save(SI.infer_shapes(m),p);sh=[d.dim_value for d in g.input[0].type.tensor_type.shape.dim]
x=np.random.default_rng(0).normal(size=sh).astype(np.float32)
R=lambda f,i:ort.InferenceSession(f,providers=['CPUExecutionProvider']).run(None,i)
i0=g.input[0].name;ref=R(src,{i0:x});
def check(what,q):
    d=max(float(abs(a-b).max()) for a,b in zip(ref,q));top=float(max(a.max() for a in ref));print(what,'diff',d,'output max',top);assert d<1e-3*max(top,1),'differs from the original'
check('full',R(p,{i0:x}))
rs=[n for n in g.node if n.op_type=='Reshape']
if rs and len(sys.argv)<4:
    # the 7x7 keypoint conv exceeds the DLA's CBUF in FP16: sum of 7x7 convs over 128 channels each, picked by identity 1x1 convs
    m=onnx.load(p);g=m.graph;rs=[n for n in g.node if n.op_type=='Reshape'];I={i.name:i for i in g.initializer}
    for r in rs:
        c=next(n for n in g.node if n.output[0]==r.input[0]);assert c.op_type=='Conv'
        w=N.to_array(I[c.input[1]]);bi=N.to_array(I[c.input[2]]);K,C=w.shape[:2];G=C//128;assert C%128==0
        q=c.name;k=list(g.node).index(c);new=[];parts=[]
        for j in range(G):
            sel=np.zeros((128,C,1,1),np.float32);sel[range(128),range(j*128,(j+1)*128)]=1
            g.initializer.extend([N.from_array(sel,f'{q}_sel{j}'),N.from_array(w[:,j*128:(j+1)*128].copy(),f'{q}_w{j}'),N.from_array(bi if j==0 else np.zeros_like(bi),f'{q}_b{j}')])
            new+=[H.make_node('Conv',[c.input[0],f'{q}_sel{j}'],[f'{q}_c{j}'],name=f'{q}_pick{j}',kernel_shape=[1,1]),H.make_node('Conv',[f'{q}_c{j}',f'{q}_w{j}',f'{q}_b{j}'],[f'{q}_p{j}'],name=f'{q}_part{j}',kernel_shape=[7,7],pads=[3,3,3,3])]
            parts.append(f'{q}_p{j}')
        cur=parts[0]
        for j in range(1,G): o=c.output[0] if j==G-1 else f'{q}_a{j}';new.append(H.make_node('Add',[cur,parts[j]],[o],name=f'{q}_add{j}'));cur=o
        g.node.remove(c)
        for j,n in enumerate(new): g.node.insert(k+j,n)
    onnx.save(SI.infer_shapes(m),p);cut=[r.input[0] for r in rs];utils.extract_model(p,out+'_bb.onnx',[i0],cut);utils.extract_model(p,out+'_head.onnx',cut,[o.name for o in g.output])
    mid=R(out+'_bb.onnx',{i0:x});q=R(out+'_head.onnx',dict(zip(cut,mid)));print('split at',cut,[t.shape for t in mid]);check('split',q)
