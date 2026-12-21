"""Exploratory interface-free bounded conductivity and moisture heat capacity.
All material limits are assumed scenarios, not site measurements.
"""
from pathlib import Path
import sys,json
import numpy as np
from scipy.linalg import solve_banded
from scipy.optimize import minimize
import matplotlib.pyplot as plt
import soil_surface_experiment as source
P=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(P/'code'))
import scan_soil as old
obs=source.temp[:,:4]; moisture=source.data[:,7:11]/100
assert np.isfinite(moisture).all() and (moisture>=0).all() and (moisture<=1).all()
scale=obs[1:72,1:3].std(axis=0)

def sim(x,kind,count=144,n=36,sub=6):
 z=np.linspace(.0508,.508,n+1);h=z[1]-z[0];dt=3600/sub
 theta=np.array([np.interp(z,source.depth[1:],r) for r in moisture])
 u=np.interp(z,source.depth[1:],obs[0])[1:-1]
 out=np.empty((count,2));out[0]=obs[0,1:3]
 for t in range(count-1):
  for j in range(sub):
   w=(j+.5)/sub;th=(1-w)*theta[t]+w*theta[t+1]
   # Dry capacity and saturation fixed for this exploratory scenario.
   C=1.3e6+(4.18e6*th if kind!='constant' else np.full(n+1,4.18e6*np.mean(moisture[:72])))
   k=np.full(n+1,np.exp(x[0]))
   if kind=='M2':
    k=np.exp(np.interp(z,[.0508,.2032,.508],x[:3]))+0*np.exp(x[3])*np.clip(th/.45,0,1)
   if kind=='bounded':
    se=np.clip(th/.45,0,1)
    k=k+np.exp(x[1])*se**np.exp(x[2])
   face=2*k[:-1]*k[1:]/(k[:-1]+k[1:])
   l=face[:-1]/(C[1:-1]*h*h);r=face[1:]/(C[1:-1]*h*h);diag=-l-r
   rhs=u+dt/2*(diag*u+np.r_[0,l[1:]*u[:-1]]+np.r_[r[:-1]*u[1:],0])
   g=(1-w)*obs[t,[0,3]]+w*obs[t+1,[0,3]]
   rhs[0]+=dt*l[0]*g[0];rhs[-1]+=dt*r[-1]*g[1]
   ab=np.zeros((3,n-1));ab[0,1:]=-dt/2*r[:-1];ab[1]=1-dt/2*diag;ab[2,:-1]=-dt/2*l[1:]
   u=solve_banded((1,1),ab,rhs,check_finite=False)
  out[t+1]=np.interp(source.depth[2:4],z,np.r_[obs[t+1,0],u,obs[t+1,3]])
 return out

def metrics(v,s):
 o=obs[s,1:3];p=v[s];e=p-o
 X=np.c_[np.ones(len(o)),np.cos(np.arange(len(o))*2*np.pi/24),np.sin(np.arange(len(o))*2*np.pi/24)]
 a=np.linalg.lstsq(X,p,rcond=None)[0];b=np.linalg.lstsq(X,o,rcond=None)[0]
 return {'rmse_C':np.sqrt((e*e).mean(axis=0)).tolist(),'bias_C':e.mean(axis=0).tolist(),'balanced_MSE':float(np.mean((e/scale)**2)),'correlation':[float(np.corrcoef(p[:,j],o[:,j])[0,1]) for j in range(2)],'daily_amp_pred_over_obs':(np.hypot(a[1],a[2])/np.hypot(b[1],b[2])).tolist(),'peak_delay_h':(((np.arctan2(a[2],a[1])-np.arctan2(b[2],b[1])+np.pi)%(2*np.pi)-np.pi)*24/(2*np.pi)).tolist()}
report={'assumptions':{'Cdry_J_m3_K':1.3e6,'theta_r':0,'theta_s':.45,'note':'Assumed sensitivity scenario, not independently measured site material properties; dry k .01--4 W/mK, conductivity increment zero (fourth parameter inactive). Coefficients inferred from temperature, not measured. No fixed layer interface. Moisture prescribed from original 144h CSV; theta percent converted to fraction. CTt omits water transport/latent heat and is not full enthalpy conservation.'},'protocol':'Fit Aug15--17; Aug18--19 and Aug20 exploratory checks already inspected. Same measured 2/20in boundaries; no output offsets. Objective equal depth normalized squared error.','M2_description':'No fixed interface: log dry conductivity linearly interpolated through 2,8,20in controls; k=k_dry(z); C=1.3e6+4.18e6 theta. Assumed bounds, not independently measured properties.','models':{}}
preds={}
for kind in ['M2']:
 bounds=[(np.log(.01),np.log(4))]*3+[(np.log(.001),np.log(.001))]
 def loss(x):return np.mean(((sim(x,kind,72)[1:]-obs[1:72,1:3])/scale)**2)
 runs=[]
 for k in [.2,1.]:
  x=np.log([k,.15,.15,.1]);q=minimize(loss,x,bounds=bounds,method='L-BFGS-B',options={'maxiter':90,'ftol':1e-9});runs.append(q)
 q=min(runs,key=lambda a:a.fun);v=sim(q.x,kind);preds[kind]=v
 fine=sim(q.x,kind,n=72,sub=24)
 report['models'][kind]={'params_exp':np.exp(q.x).tolist(),'success':bool(q.success),'training_objective':float(q.fun),'grid_time_joint_change_C':float(abs(v-fine).max()),'metrics':{k:metrics(v,s) for k,s in [('train',slice(1,72)),('Aug18_19',slice(72,120)),('Aug20',slice(120,144))]}}
 print(kind,json.dumps(report['models'][kind]),flush=True)
q=minimize(lambda x:np.mean(((old.sim(10**x,obs=obs[:72])[0][1:]-obs[1:72,1:3])/scale)**2),[-6,-7],bounds=[(-8,-5)]*2)
v=old.sim(10**q.x,obs=obs)[0];preds['original_M1_balanced']=v
report['models']['original_M1_balanced']={'alpha':(10**q.x).tolist(),'metrics':{k:metrics(v,s) for k,s in [('train',slice(1,72)),('Aug18_19',slice(72,120)),('Aug20',slice(120,144))]}}
(P/'results/M2_conductivity_ablation.json').write_text(json.dumps(report,indent=2))
fig,axs=plt.subplots(2,1,figsize=(11,6),sharex=True)
for j,ax in enumerate(axs):
 ax.plot(obs[:,j+1],color='black',label='Observed',lw=1.3)
 for name,v in preds.items():ax.plot(v[:,j],label=name,lw=1)
 ax.axvline(72,color='gray',ls='--');ax.axvline(120,color='gray',ls=':');ax.set_ylabel(f'{[4,8][j]}in C')
axs[0].legend(fontsize=8,ncol=2);axs[-1].set_xlabel('Hours since 15 Aug 2019');fig.tight_layout();fig.savefig(P/'figures/M2_conductivity_ablation.png',dpi=160)
