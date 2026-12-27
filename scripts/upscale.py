import sys,subprocess,os,time,numpy as np,openvino as ov
from openvino import opset13 as op
V,A,B,OUT=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]),sys.argv[4]
c=ov.Core();DUP=np.load('dup.npy')
C=lambda v,t=np.float32:op.constant(np.array(v,t))
def rs(x,h,w,mode='cubic',aa=False):
    return op.interpolate(x,C([h,w],np.int64),mode,'sizes',antialias=aa,cube_coeff=-0.5,axes=C([2,3],np.int64),coordinate_transformation_mode='half_pixel')
cur=op.parameter([1,720,1280,3],np.uint8);prv=op.parameter([1,720,1280,3],np.uint8);po=op.parameter([1,2160,3840,3],np.uint8)
f=lambda p:op.divide(op.convert(op.transpose(p,C([0,3,1,2],np.int64)),'f32'),C(255.))
x,xp,o1=f(cur),f(prv),f(po)
small=op.clamp(rs(x,540,960,aa=True),0.,1.)
sr=c.read_model('m/q100.xml');par=sr.get_parameters()[0];src=sr.get_results()[0].input_value(0)
for t in list(par.output(0).get_target_inputs()): t.replace_source_output(small.output(0))
up=rs(x,2160,3840)
y=op.add(op.multiply(src,C(.7)),op.multiply(up,C(.3)))
# mild clarity (large-radius local contrast)
cl=op.subtract(small,rs(rs(small,68,120,'linear_onnx',True),540,960,'linear_onnx'))
y=op.add(y,op.multiply(rs(cl,2160,3840,'linear_onnx'),C(.08)))
# temporal smoothing only where the input is static
d=op.reduce_mean(op.abs(op.subtract(x,xp)),C([1],np.int64),True)
d=rs(op.avg_pool(d,[4,4],[1,1],[0,0],[0,0],[4,4],False) if 0 else rs(d,180,320,'linear_onnx',True),2160,3840,'linear_onnx')
w=op.multiply(op.clamp(op.subtract(C(1.),op.multiply(d,C(255/4.))),0.,1.),C(.5))
y=op.add(y,op.multiply(w,op.subtract(o1,y)))
y=op.convert(op.round(op.multiply(op.clamp(y,0.,1.),C(255.)),'half_to_even'),'u8')
m=ov.Model([op.transpose(y,C([0,2,3,1],np.int64))],[cur,prv,po])
q=c.compile_model(m,'CPU',{'PERFORMANCE_HINT':'LATENCY'}).create_infer_request()
# select by frame number: time-based seeking can start one frame early
dec=subprocess.Popen(['ffmpeg','-v','error','-i',V,'-frames:v',str(B-A),'-vf',f'select=gte(n\\,{A}),scale=in_color_matrix=bt709:flags=accurate_rnd+full_chroma_int,format=rgb24','-fps_mode','passthrough','-f','rawvideo','-'],stdout=subprocess.PIPE)
enc=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','3840x2160','-r','60','-i','-','-vf','scale=out_color_matrix=bt709:out_range=tv,format=yuv420p,noise=c0s=2:c0f=t','-c:v','libx264','-preset','veryfast','-crf','19','-maxrate','45M','-bufsize','90M','-g','120','-colorspace','bt709','-color_primaries','bt709','-color_trc','bt709','-color_range','tv',OUT+'.tmp.mp4'],stdin=subprocess.PIPE)
p=None;o=None;n=k=0;t=time.time()
while len(b:=dec.stdout.read(2764800))==2764800:
    z=np.frombuffer(b,np.uint8).reshape(1,720,1280,3);dup=False
    if p is not None:
        dup=bool(DUP[A+n])
    if dup:k+=1
    else:
        first=p is None
        o=q.infer([z,z^255 if first else p,o if not first else np.zeros((1,2160,3840,3),np.uint8)])[0].copy();p=z.copy()
    enc.stdin.write(o.tobytes());n+=1
enc.stdin.close();r=enc.wait();dec.wait()
print(OUT,A,B,'frames',n,'dups',k,'sec',round(time.time()-t),flush=True)
if r or n!=B-A: sys.exit(1)
os.rename(OUT+'.tmp.mp4',OUT)
