"""Own renderer, projection and board: nothing is shared with the other experiments."""
import os
for v in ("RAYON_NUM_THREADS","OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","VECLIB_MAXIMUM_THREADS"): os.environ[v]="1"
import json, numpy as np
from scipy.special import erf
from scipy.spatial.transform import Rotation as Rot
from pathlib import Path
ROOT=Path(__file__).parents[3]
D=str(ROOT/'tools/out/e08')+'/'
for d in ('img','det'): os.makedirs(D+d,exist_ok=True)
LATT=(31,28); PITCH=14.0
CASES={ # W,H,f,k1,k2,ring scale,noise,prior
 'base':(1280,960,1200.,-.35,.12,1.,1.5,(22,64)),
 'f1600':(1920,1200,1600.,-.35,.12,1.,1.5,(22,64)),
 'half':(1280,960,1200.,-.35,.12,.5,1.5,(11,32)),
 'posk1':(1280,960,1200.,.25,-.05,1.,1.5,(22,64)),
 'clean':(1280,960,1200.,-.35,.12,1.,0.,(22,64)),
}
# edges mm at ring scale 1
E_=(2.624,3.776,4.224,5.376)
def board():
    c,r=LATT; j,i=np.divmod(np.arange(c*r),c)
    return np.stack([(i-(c-1)/2)*PITCH,(j-(r-1)/2)*PITCH],1)
def scene(case,seq):
    W,H,f,k1,k2,rs,noise,prior=CASES[case]
    g=np.random.default_rng([771,seq,sorted(CASES).index(case)])
    cam=np.array([f,f*(1+g.uniform(-.002,.002)),(W-1)/2+g.uniform(-12,12),(H-1)/2+g.uniform(-12,12),k1,k2,*g.uniform(-5e-4,5e-4,2)])
    views=[]
    while len(views)<16:
        n=len(views)
        tilt=np.deg2rad(45)*np.sqrt(g.uniform()) if n else 0.  # own pose law: more tilted views
        az=g.uniform(0,2*np.pi)
        R=(Rot.from_rotvec(tilt*np.array([np.cos(az),np.sin(az),0]))*Rot.from_euler('z',g.uniform(-np.pi,np.pi))).as_matrix()
        dia=g.uniform(33,52)             # px outer diameter at the board centre (ring scale 1)
        z=f*2*5.376/dia
        t=np.array([g.uniform(-.14,.14)*z*W/f,g.uniform(-.14,.14)*z*H/f,z])
        views.append((R,t))
    return cam,views
def proj(cam,R,t,xy,jac=False):
    fx,fy,cx,cy,k1,k2,p1,p2=cam
    P=xy[...,0:1]*R[:,0]+xy[...,1:2]*R[:,1]+t
    a,b=P[...,0]/P[...,2],P[...,1]/P[...,2]
    r2=a*a+b*b; q=1+k1*r2+k2*r2*r2
    u=fx*(a*q+2*p1*a*b+p2*(r2+2*a*a))+cx; v=fy*(b*q+p1*(r2+2*b*b)+2*p2*a*b)+cy
    uv=np.stack([u,v],-1)
    if not jac: return uv
    dq=2*(k1+2*k2*r2)  # dq/da = dq*a
    uaa=q+dq*a*a+2*p1*b+6*p2*a; uab=dq*a*b+2*p1*a+2*p2*b
    vba=dq*a*b+2*p1*a+2*p2*b; vbb=q+dq*b*b+6*p1*b+2*p2*a
    detH=np.linalg.det(np.stack([R[:,0],R[:,1],t],1))
    return uv, np.abs(fx*fy*(uaa*vbb-uab*vba)*detH/P[...,2]**3)
def words():
    w=json.load(open(ROOT/'tools/codebook.json'))['profiles']['base']['codewords']
    return [int(x,16) for x in w[:LATT[0]*LATT[1]]]
def nodes(rs,q=1):
    """quadrature (r,theta,w) of full annuli and of one sector's code band"""
    e=[x*rs for x in E_]
    def gl(a,b,n):
        x,w=np.polynomial.legendre.leggauss(n); return (a+b)/2+(b-a)/2*x,(b-a)/2*w
    full=[]
    for a,b,n,m in ((e[0],e[1],9*q,160*q),(e[2],e[3],9*q,208*q)):
        r,w=gl(a,b,n); th=(np.arange(m)+.5)*2*np.pi/m
        full.append((np.repeat(r,m),np.tile(th,n),np.repeat(r*w,m)*2*np.pi/m))
    r,w=gl(e[1],e[2],5*q); sec=[]
    for s in range(16):
        th,wt=gl(-np.pi+s*np.pi/8,-np.pi+(s+1)*np.pi/8,12*q)
        sec.append((np.repeat(r,len(th)),np.tile(th,len(r)),np.repeat(r*w,len(th))*np.tile(wt,len(r))))
    pack=lambda L:tuple(np.concatenate(x) for x in zip(*L))
    return pack(full),sec
def ink_image(cam,R,t,W,H,rs,sigma=.8,q=1,bits=None,centers=None):
    """ink coverage after Gaussian blur and pixel averaging; forward quadrature of the printed area"""
    im=np.zeros((H,W)); full,sec=nodes(rs,q); C=board() if centers is None else centers
    ws=words() if bits is None else bits
    c0=proj(cam,R,t,C); s2=sigma*np.sqrt(2)
    for k in np.flatnonzero(((c0>-60)&(c0<[W+60,H+60])).all(1)):
        # guard: behind-fold points cannot occur, distortion is monotone here
        L=[full]+[sec[s] for s in range(16) if not ws[k]>>s&1]
        r,th,w=(np.concatenate(x) for x in zip(*L))
        uv,J=proj(cam,R,t,C[k]+np.stack([r*np.cos(th),r*np.sin(th)],-1),True)
        m=w*J
        x0,y0=np.maximum(np.floor(uv.min(0)-6).astype(int),0); x1=min(int(uv[:,0].max()+7),W-1); y1=min(int(uv[:,1].max()+7),H-1)
        if x1<=x0 or y1<=y0: continue
        def K(p,a,b):
            e=erf((np.arange(a,b+2)-.5-p[:,None])/s2); return (e[:,1:]-e[:,:-1])/2
        im[y0:y1+1,x0:x1+1]+=(K(uv[:,1],y0,y1)*m[:,None]).T@K(uv[:,0],x0,x1)
    return im
def image(case,seq,i):
    W,H,f,_,_,rs,noise,_=CASES[case]; cam,V=scene(case,seq)
    g=np.random.default_rng([772,seq,i,sorted(CASES).index(case)])
    im=180-100*ink_image(cam,*V[i],W,H,rs)
    if noise: im=im+g.normal(0,noise,im.shape)
    return np.clip(np.rint(im),0,255).astype(np.uint8)
def undist(cam,uv):
    """pixel -> normalized, Newton with own Jacobian"""
    fx,fy,cx,cy,k1,k2,p1,p2=cam
    y=(uv-[cx,cy])/[fx,fy]; x=y.copy()
    I=np.eye(3)[:, :]; 
    for _ in range(30):
        a,b=x.T; r2=a*a+b*b; q=1+k1*r2+k2*r2*r2; dq=2*(k1+2*k2*r2)
        F=np.stack([a*q+2*p1*a*b+p2*(r2+2*a*a),b*q+p1*(r2+2*b*b)+2*p2*a*b],1)-y
        A=q+dq*a*a+2*p1*b+6*p2*a; B=dq*a*b+2*p1*a+2*p2*b; Dd=q+dq*b*b+6*p1*b+2*p2*a
        det=A*Dd-B*B
        x=x-np.stack([(Dd*F[:,0]-B*F[:,1])/det,(A*F[:,1]-B*F[:,0])/det],1)
    return x
