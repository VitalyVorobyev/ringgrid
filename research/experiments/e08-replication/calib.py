# usage: calib.py case:seq ...   (calibrates from the detections of pass 1)
import sys
from lib import *
from vision_calibration.planar_intrinsics import run_calibration
from vision_calibration.models import PlanarIntrinsicsInput
import vision_calibration.models as m, inspect
def calib(det):
    """det rows view,id,x,y -> cam8, reprojection RMS (2D), poses. No start values given."""
    C=board()/1000; views=[]; idx=[]
    for i in range(16):
        d=det[det[:,0]==i]
        if len(d)<6: continue
        k=d[:,1].astype(int); idx.append(i)
        views.append(dict(points_3d=[[*c,0.] for c in C[k]],points_2d=d[:,2:4].tolist()))
    r=run_calibration(PlanarIntrinsicsInput(views=[m.PlanarView(observation=m.Observation(**v)) for v in views]))
    o=r.export
    cp=o['camera']; I=cp['intrinsics']; K=cp['distortion']; assert K.get('k3',0)==0
    cam=np.array([I['fx'],I['fy'],I['cx'],I['cy'],K['k1'],K['k2'],K['p1'],K['p2']])
    s=0;n=0;P={}
    for i,T in zip(idx,o['cam_se3_target']):
        R=Rot.from_quat(T['rotation']).as_matrix(); t=np.array(T['translation'])*1000; d=det[det[:,0]==i]
        s+=((proj(cam,R,t,board()[d[:,1].astype(int)])-d[:,2:4])**2).sum(); n+=len(d); P[i]=(R,t)
    return cam,np.sqrt(s/n),P

from scipy.optimize import least_squares
def unit(cam,uv):
    v=np.c_[undist(cam,uv),np.ones(len(uv))]; return v/np.linalg.norm(v,axis=1,keepdims=True)
def ray(est,true,uv,free=True):
    """RMS angle between the two viewing rays of a pixel, times true fx; own fit of the common rotation"""
    a,b=unit(est,uv),unit(true,uv); f=true[0]
    fun=lambda w:(f*np.cross(Rot.from_rotvec(w/f).apply(a),b)).ravel()
    w=least_squares(fun,np.zeros(3),xtol=1e-14,ftol=1e-14).x if free else np.zeros(3)
    return np.sqrt((fun(w)**2).sum()/len(uv))
def grid(W,H): return np.stack(np.meshgrid(np.linspace(0,W-1,33),np.linspace(0,H-1,25)),-1).reshape(-1,2)
if __name__=='__main__':
    for job in sys.argv[1:]:
        case,seq=job.split(':'); d=np.load(D+f'det/{case}-{seq}-det1.npz')
        out={k:calib(d[k])[0] for k in ('pc','ph')}; np.savez(D+f'det/{case}-{seq}-cal1.npz',**out); print(job,out,flush=True)
