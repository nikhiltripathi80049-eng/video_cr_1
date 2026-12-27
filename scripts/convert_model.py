import torch,numpy as np,openvino as ov
from openvino import opset13 as op
a,b=[torch.load(f'm/realesr-general-{k}x4v3.pth',weights_only=True,map_location='cpu')['params'] for k in('','wdn-')]
for d in(1.0,0.5):
    p={k:(d*a[k]+(1-d)*b[k]).float().numpy() for k in a}
    x=op.parameter([1,3,-1,-1],np.float32);o=x
    for i in range(67):
        w=p[f'body.{i}.weight']
        if w.ndim==4:
            o=op.convolution(o,op.constant(w),[1,1],[1,1],[1,1],[1,1])
            o=op.add(o,op.constant(p[f'body.{i}.bias'].reshape(1,-1,1,1)))
        else: o=op.prelu(o,op.constant(w))
    # nearest x4 skip == add x to each of 16 subpixel channels
    rep=op.gather(x,op.constant(np.repeat(np.arange(3),16)),op.constant(1))
    o=op.depth_to_space(op.add(o,rep),'depth_first',4)
    ov.save_model(ov.Model([o],[x]),f'm/g{int(d*100)}.xml')
