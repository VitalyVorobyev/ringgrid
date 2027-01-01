# usage: detect.py 1|2 case:seq ...   (pass 1 renders and detects without lens, pass 2 with the lens of pass 1)
import sys
from lib import *
import ringgrid as rg
M=rg.CircleRefinementMethod
for job in sys.argv[2:]:
    case,seq=job.split(':'); W,H,f,_,_,rs,noise,prior=CASES[case]
    T=rg.TargetLayout.coded_rect(PITCH,LATT[1],LATT[0],4.8*rs,3.2*rs,1.152*rs)
    p=D+f'img/{case}-{seq}.npy'
    if sys.argv[1]=='1' and not os.path.exists(p): np.save(p,np.stack([image(case,int(seq),i) for i in range(16)]))
    ims=np.load(p); out={}
    for name,meth in (('pc',M.PROJECTIVE_CENTER),('ph',M.PHOTOMETRIC)):
        cfg=rg.DetectConfig(T); cfg.scale=rg.FixedScale(rg.MarkerScalePrior(*map(float,prior))); cfg.circle_refinement=meth; d=rg.Detector(cfg)
        mapper=None
        if sys.argv[1]=='2':
            c=[float(x) for x in np.load(D+f'det/{case}-{seq}-cal1.npz')[name]]
            mapper=rg.CameraModel(rg.CameraIntrinsics(fx=c[0],fy=c[1],cx=c[2],cy=c[3]),rg.RadialTangentialDistortion(k1=c[4],k2=c[5],p1=c[6],p2=c[7],k3=0.))
        rows=[]; nosrc=0; noid=0
        for i,im in enumerate(ims):
            r=d.detect(im) if mapper is None else d.detect_with_mapper(im,mapper)
            for m in r.detected_markers:
                if m.id is None: noid+=1; continue
                nosrc+=m.center_source.kind!=dict(pc='projective_center',ph='photometric')[name]
                rows.append((i,m.id,*m.center))
        out[name]=np.array(rows); print(job,sys.argv[1],name,len(rows),'noid',noid,'fallback',nosrc,flush=True)
    np.savez(D+f'det/{case}-{seq}-det{sys.argv[1]}.npz',**out)
