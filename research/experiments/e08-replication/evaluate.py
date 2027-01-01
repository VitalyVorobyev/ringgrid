# usage: evaluate.py case:seq ...   then once without arguments to write results.csv
import sys
from calib import *
import pickle
def main(job):
    case,seq=job.split(':'); W,H,f=CASES[case][:3]; cam,V=scene(case,int(seq)); C=board()
    true=np.stack([proj(cam,R,t,C) for R,t in V]); d1,d2=(np.load(D+f'det/{case}-{seq}-det{i}.npz') for i in (1,2))
    arms={'c':d1['pc'],'d':d2['pc'],'e':d1['ph'],'f':d2['ph']}
    key={a:(x[:,0]*len(C)+x[:,1]).astype(int) for a,x in arms.items()}
    common=sorted(set.intersection(*(set(k) for k in key.values()))); rows=[]
    for which in ('common','own'):
        for a in 'cdefg':
            x=arms['c' if a=='g' else a]; k=key['c' if a=='g' else a]
            s=np.isin(k,common) if which=='common' else np.ones(len(k),bool); x=x[s].copy(); T=true.reshape(-1,2)[k[s]]
            if a=='g': x[:,2:]=T+np.random.default_rng([5,int(seq)]).normal(0,rmsd/np.sqrt(2),T.shape)
            e=x[:,2:]-T; rms=np.sqrt((e**2).sum(1).mean())
            if a=='d': rmsd=rms      # g: white noise with the RMS of d
            rad=T-cam[2:4]; rad/=np.linalg.norm(rad,axis=1,keepdims=True)
            est,rep,P=calib(x)
            tz=np.sqrt(np.mean([((P[i][1]-V[i][1])[2]/V[i][1][2])**2 for i in P]))
            # wrong positions, duplicates
            rows.append(dict(job=job,which=which,arm=a,n=len(x),centre=rms,mean=np.abs(e.mean(0)).max(),radial=(e*rad).sum(1).mean(),reproj=rep,
              ray=ray(est,cam,grid(W,H)),raydata=ray(est,cam,T[::7]),raynorot=ray(est,cam,grid(W,H),False),df=est[0]-cam[0],dz=tz*1e5,
              bad=int((np.linalg.norm(e,axis=1)>1).sum()),dup=len(k)-len(set(k)),maxe=np.linalg.norm(e,axis=1).max()))
    pickle.dump(rows,open(D+f'det/{job.replace(":","-")}-eval.pkl','wb'))
    for r in rows: print(' '.join(f'{v:.4f}' if isinstance(v,float) else str(v) for v in r.values()),flush=True)
if len(sys.argv)>1:
    for j in sys.argv[1:]: main(j)
else:  # collect the finished jobs
    import csv,glob
    rows=[r for p in sorted(glob.glob(D+'det/*-eval.pkl')) for r in pickle.load(open(p,'rb'))]
    with open(Path(__file__).with_name('results.csv'),'w',newline='') as f:
        w=csv.DictWriter(f,rows[0],lineterminator='\n'); w.writeheader()
        w.writerows({k:f'{v:.6g}' if isinstance(v,(float,np.floating)) else v for k,v in r.items()} for r in rows)
