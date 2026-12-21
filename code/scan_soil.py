"""Finite-column SCAN conditional hindcast; run from any directory."""
from pathlib import Path
import csv, json
import numpy as np
from scipy.linalg import solve_banded
from scipy.optimize import minimize_scalar, minimize
import matplotlib.pyplot as plt
R=Path(__file__).resolve().parents[1]
rows=list(csv.reader(l for l in (R/'data/Circleville_SCAN_2019_Aug.csv').open() if not l.startswith('#') and l.strip()))
t=np.array([np.datetime64(r[0]) for r in rows[1:]])
y=(np.array([[float(v) for v in r[1:5]] for r in rows[1:]])-32)*5/9
assert len(y)==144 and np.all(np.diff(t)==np.timedelta64(1,'h')) and np.isfinite(y).all()
zobs=np.array([2,4,8,20])*.0254

def sim(a,n=36,sub=12,theta=.5,obs=y):
 z=np.linspace(zobs[0],zobs[-1],n+1); h=z[1]-z[0]; dt=3600/sub
 # exact resistance across each face, including interface
 left=np.clip(.127-z[:-1],0,h); face=h/(left/a[0]+(h-left)/a[-1]); l=face[:-1]/h**2; r=face[1:]/h**2; d=-l-r
 ab=np.zeros((3,n-1)); ab[0,1:]=-theta*dt*r[:-1]; ab[1]=1-theta*dt*d; ab[2,:-1]=-theta*dt*l[1:]
 u=np.interp(z,zobs,obs[0])[1:-1]; out=[obs[0,1:3]]; extrema=[u.min(),u.max()]
 for k in range(len(obs)-1):
  for j in range(sub):
   g0=obs[k,[0,3]]+(obs[k+1,[0,3]]-obs[k,[0,3]])*j/sub; g1=obs[k,[0,3]]+(obs[k+1,[0,3]]-obs[k,[0,3]])*(j+1)/sub
   rhs=u+(1-theta)*dt*(d*u+np.r_[0,l[1:]*u[:-1]]+np.r_[r[:-1]*u[1:],0]); rhs[0]+=dt*l[0]*((1-theta)*g0[0]+theta*g1[0]); rhs[-1]+=dt*r[-1]*((1-theta)*g0[1]+theta*g1[1]); u=solve_banded((1,1),ab,rhs) if theta else rhs
   extrema=[min(extrema[0],u.min()),max(extrema[1],u.max())]
  out.append(np.interp(zobs[1:3],z,np.r_[obs[k+1,0],u,obs[k+1,3]]))
 return np.array(out),extrema

def loss(p,end):
 a=10**np.asarray(p); v,_=sim(a,obs=y[:end]); return np.mean((v[1:]-y[1:end,1:3])**2)

def fit(end):
 grid=np.linspace(-8,-5,31); vals=np.array([loss([p],end) for p in grid]); opt=minimize_scalar(lambda p:loss([p],end),bounds=(-8,-5),method='bounded'); p=opt.x; good=grid[vals<=opt.fun+.01]; good=np.r_[good,p]; return p,[float(10**good.min()),float(10**good.max())]

def harmonic(v):
 w=2*np.pi*np.arange(len(v))/24; b=np.linalg.lstsq(np.c_[np.ones(len(v)),np.cos(w),np.sin(w)],v,rcond=None)[0]; c=b[1]-1j*b[2]; return float(abs(c[1])/abs(c[0])),float((-np.angle(c[1]/c[0])%(2*np.pi))*24/(2*np.pi))
if __name__=='__main__':
 p5,range5=fit(120); p3,range3=fit(72); opt=minimize(lambda p:loss(p,72),[p3,p3],method='L-BFGS-B',bounds=[(-8,-5)]*2); models={'M0-five': [10**p5],'M0-three':[10**p3],'M1-three':10**opt.x}; results={}; predictions={}
 for name,a in models.items():
  v,ext=sim(a); predictions[name]=v; fine,_=sim(a,72,48); results[name]={'alpha':list(a),'max_grid_difference_C':float(np.max(abs(v-fine))),'extrema_C':ext}
  for label,s in [('fit5',slice(1,120)),('fit3',slice(1,72)),('holdout',slice(72,120)),('extra',slice(120,144))]:
   e=v[s]-y[s,1:3]; results[name][label]={'rmse':np.sqrt(np.mean(e**2,axis=0)).tolist(),'bias':np.mean(e,axis=0).tolist()}
  results[name]['harmonic5']=harmonic(v[:120]); results[name]['harmonic_holdout']=harmonic(v[72:120])
 results['ranges']=[range5,range3]; results['observed_harmonic5']=harmonic(y[:120,1:3]); results['observed_harmonic_holdout']=harmonic(y[72:120,1:3]); results['optimizer_success']=bool(opt.success)
 (R/'results/scan_metrics.json').write_text(json.dumps(results,indent=2)); np.savetxt(R/'results/scan_predictions.csv',np.column_stack([np.arange(144),y,*predictions.values()]),delimiter=',',header='hour,T2,T4,T8,T20,M0five4,M0five8,M0three4,M0three8,M1three4,M1three8',comments='')
 fig,axs=plt.subplots(2,1,figsize=(9,5),sharex=True)
 for i,ax in enumerate(axs):
  ax.plot(y[:,i+1],label='Observed',color='black');
  for name in ['M0-three','M1-three']: ax.plot(predictions[name][:,i],label=name)
  ax.axvline(71.5,ls='--',color='gray'); ax.axvline(119.5,ls=':',color='gray'); ax.set_ylabel(f'{[4,8][i]} in (C)'); ax.legend(ncol=3,fontsize=8)
 axs[-1].set_xlabel('Hours since 15 Aug 2019'); fig.tight_layout(); fig.savefig(R/'figures/scan_transfer.pdf'); print(json.dumps(results,indent=2))
