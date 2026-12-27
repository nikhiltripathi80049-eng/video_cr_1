import nncf,openvino as ov,numpy as np,glob,time
from PIL import Image
c=ov.Core();L=lambda f:(np.asarray(Image.open(f).convert('RGB'),np.float32)/255).transpose(2,0,1)[None]
fs=sorted(glob.glob('cal/*.png'))
m=c.read_model('m/g100.xml')
crops=[L(f)[:,:,s:s+192,300:620] for f in fs for s in(100,300)]
q=nncf.quantize(m,nncf.Dataset(crops),preset=nncf.QuantizationPreset.MIXED,subset_size=len(crops),
  ignored_scope=nncf.IgnoredScope(names=[o.get_friendly_name() for o in m.get_ordered_ops() if o.get_type_name()=='Convolution'][-1:]))
ov.save_model(q,'m/q100.xml')
R={}
for k in('g100','q100'):
    n=c.compile_model(f'm/{k}.xml','CPU',{'PERFORMANCE_HINT':'LATENCY'});n(L(fs[0]))
    t=time.time();R[k]=[n(L(fs[i]))[0].clip(0,1) for i in(len(fs)//3,2*len(fs)//3)];print(k,(time.time()-t)/2)
for x,y in zip(*R.values()):print('psnr',-10*np.log10(((x-y)**2).mean()))
