"""Mark repeated frames (30fps footage stored as 60fps) so they are not upscaled twice.
Usage: find_dups.py VIDEO   -> writes dup.npy in the current folder"""
import subprocess,sys,numpy as np
p=subprocess.Popen(['ffmpeg','-v','error','-i',sys.argv[1],'-vf','scale=640:360','-pix_fmt','gray','-f','rawvideo','-'],stdout=subprocess.PIPE)
pr=None;d=[]
while len(buf:=p.stdout.read(640*360))==640*360:
    x=np.frombuffer(buf,np.uint8).reshape(360,640).astype(np.int16)
    if pr is not None:
        e=np.abs(x-pr);d.append((e.mean(),e.reshape(45,8,80,8).mean((1,3)).max()))
    pr=x
m,b=np.array(d).T;D=np.zeros(len(d)+1,bool)
for i in range(1,len(d)-1):
    D[i+1]=(m[i]<.45 and b[i]<9 and m[i]<.8*min(m[i-1],m[i+1])) or (m[i]<.12 and b[i]<3)
np.save('dup.npy',D);print(D.sum(),'dups of',len(D))
