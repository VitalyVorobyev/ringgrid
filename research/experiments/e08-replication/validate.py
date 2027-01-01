from lib import *
import time
cam,V=scene('base',0); W,H=1280,960
R,t=V[3]
# 1 pinhole closed form: centroid of projected circle (conic) difference of two ellipses
C=board(); c0=proj(cam,R,t,C)
def conic(pin,R,t,c,rad):
    K=np.array([[pin[0],0,pin[2]],[0,pin[1],pin[3]],[0,0,1]]); Hm=K@np.stack([R[:,0],R[:,1],t],1)
    Q=np.array([[1,0,-c[0]],[0,1,-c[1]],[-c[0],-c[1],c@c-rad**2]]); Hi=np.linalg.inv(Hm); M=Hi.T@Q@Hi
    A=M[:2,:2]; ctr=-np.linalg.solve(A,M[:2,2]); k=-(M[2,2]+M[:2,2]@ctr)
    return np.pi*k/np.sqrt(np.linalg.det(A)),ctr
def window(im,c,h=45):
    x,y=np.rint(c).astype(int); w=im[y-h:y+h+1,x-h:x+h+1]; yy,xx=np.mgrid[y-h:y+h+1,x-h:x+h+1]
    return w.sum(),np.array([(w*xx).sum(),(w*yy).sum()])/w.sum(),w
pin=cam.copy(); pin[4:]=0
far=[k for k in range(len(C)) if (proj(pin,R,t,C[k:k+1])>60).all() and (proj(pin,R,t,C[k:k+1])<[W-60,H-60]).all()][::37][:8]
print('pinhole: area rel err, centroid err px, centroid-true centre')
for k in far:
    im=ink_image(pin,R,t,W,H,1.,bits=[0],centers=C[k:k+1]); m,c,_=window(im,proj(pin,R,t,C[k]))
    a1,c1=conic(pin,R,t,C[k],5.376); a2,c2=conic(pin,R,t,C[k],2.624)
    e=(a1*c1-a2*c2)/(a1-a2); print(k,f'{m/(a1-a2)-1:.1e} {np.abs(c-e).max():.1e} {np.linalg.norm(e-proj(pin,R,t,C[k])):.3f}')
# 2 with lens and code: brute-force pixel-ray supersampling (inverse lens by Newton)
from scipy.ndimage import gaussian_filter1d
ws=words(); vis=[k for k in range(len(C)) if (c0[k]>60).all() and (c0[k]<[W-60,H-60]).all()]
far=sorted(vis,key=lambda k:-np.linalg.norm(c0[k]-cam[2:4]))[:3]
print('lens+code: brute force 24x supersampled, max pixel diff, centroid diff')
for k in far:
    s=24;h=45; x,y=np.rint(c0[k]).astype(int); n=(2*h+1)*s
    u=x-h-.5+(np.arange(n)+.5)/s; v=y-h-.5+(np.arange(n)+.5)/s
    uu,vv=np.meshgrid(u,v); q=undist(cam,np.stack([uu.ravel(),vv.ravel()],1))
    Hi=np.linalg.inv(np.stack([R[:,0],R[:,1],t],1)); p=np.c_[q,np.ones(len(q))]@Hi.T; p=p[:,:2]/p[:,2:]-C[k]
    r=np.hypot(*p.T); sct=np.floor((np.arctan2(p[:,1],p[:,0])+np.pi)/(np.pi/8)).astype(int)%16
    inkb=(r>E_[0])&(r<E_[3])&~((r>E_[1])&(r<E_[2])&((ws[k]>>sct)&1==1))
    g=inkb.reshape(n,n).astype(float); g=gaussian_filter1d(gaussian_filter1d(g,.8*s,0,truncate=6),.8*s,1,truncate=6).reshape(2*h+1,s,2*h+1,s).mean((1,3))
    im=ink_image(cam,R,t,W,H,1.,bits=[ws[k]],centers=C[k:k+1]); m,c,w=window(im,c0[k]); g[np.abs(g)<1e-12]=0
    yy,xx=np.mgrid[y-h:y+h+1,x-h:x+h+1]; cb=np.array([(g*xx).sum(),(g*yy).sum()])/g.sum()
    im2=ink_image(cam,R,t,W,H,1.,bits=[ws[k]],centers=C[k:k+1],q=2)
    print(k,f'{np.abs(g-w).max()*100:.3f} grey, {np.abs(c-cb).max():.1e} px; doubled nodes {np.abs(im2-im).max()*100:.1e} grey')
t0=time.time(); im=image('base',0,3); print('view s',time.time()-t0)
import ringgrid
T=ringgrid.TargetLayout.coded_rect(PITCH,28,31,4.8,3.2,1.152); cfg=ringgrid.DetectConfig(T); cfg.scale=ringgrid.FixedScale(ringgrid.MarkerScalePrior(22.,64.))
print('self_undistort',cfg.self_undistort)
res=ringgrid.Detector(cfg).detect(im); e=[]; off=[]
for m in res.detected_markers:
    e.append(np.array(m.center)-c0[m.id]); off.append(np.array(m.board_xy_mm)-C[m.id])
e=np.array(e);off=np.array(off); print(len(e),'found of',len(vis),'rms',np.sqrt((e**2).sum(1).mean()),'mean',e.mean(0),'board offset spread',np.ptp(off,0))
