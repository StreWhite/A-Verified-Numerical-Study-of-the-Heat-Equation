"""M1 inverse audit: synthetic recovery, multiple starts, local sensitivities."""
from pathlib import Path
import json
import numpy as np
from scipy.optimize import minimize
import matplotlib.pyplot as plt
import scan_soil as s
R=Path(__file__).resolve().parents[1]
y=s.y
# Original unweighted temperature objective; 15--17 August only.
def forward(x,obs=y[:72]):return s.sim(10**np.asarray(x),obs=obs,n=36,sub=12)[0]
def loss(x):return np.mean((forward(x)[1:]-y[1:72,1:3])**2)
runs=[]
for x in [[-6,-7],[-7,-6],[-7,-7]]:
 q=minimize(loss,x,bounds=[(-8,-5)]*2,method='L-BFGS-B',options={'ftol':1e-10,'maxiter':90});runs.append(q);print(q.fun,q.x,flush=True)
q=min(runs,key=lambda q:q.fun);x=q.x;h=.002
J=np.column_stack([((forward(x+np.eye(2)[j]*h)-forward(x-np.eye(2)[j]*h))/(2*h))[1:].ravel() for j in range(2)])
sv=np.linalg.svd(J,compute_uv=False)
# Conditional one-at-a-time objective cuts, not confidence intervals.
cuts=[]
fig,ax=plt.subplots()
for j in range(2):
 offsets=np.linspace(-.5,.5,17);vals=[]
 for v in offsets:
  xx=x.copy();xx[j]+=v;vals.append(loss(np.clip(xx,-8,-5)))
 cuts.append({'log10_offset':offsets.tolist(),'MSE_C2':vals});ax.plot(offsets,vals,label=f'layer {j+1}; other fixed')
ax.set_xlabel('Change in log10 diffusivity');ax.set_ylabel('Training MSE (C squared)');ax.legend();fig.tight_layout();fig.savefig(R/'figures/inverse_sensitivity.png',dpi=150)
# Noise-free, same-grid synthetic inverse check with known parameters.
truth=np.array([-6.4,-6.9]);v=forward(truth);synthetic=y[:72].copy();synthetic[:,1:3]=v
fit=minimize(lambda p:np.mean((forward(p,synthetic)[1:]-v[1:])**2),[-6.2,-7.1],bounds=[(-8,-5)]*2,method='L-BFGS-B',options={'ftol':1e-13,'gtol':1e-9})
report={'protocol':'Original 2--20in M1, 5in interface, unweighted training MSE Aug15--17. Later dates previously inspected, not new independent tests.', 'multistart':[{'x_log10':z.x.tolist(),'MSE_C2':float(z.fun),'success':bool(z.success)} for z in runs],'best_alpha_m2_s':(10**x).tolist(),'sensitivity_singular_values_C_per_log10':sv.tolist(),'local_condition_number':float(sv[0]/sv[-1]),'conditional_cuts':cuts,'synthetic':{'truth_log10':truth.tolist(),'recovered_log10':fit.x.tolist(),'success':bool(fit.success),'MSE_C2':float(fit.fun)},'limitations':'Local rank and multistart agreement do not establish global uniqueness. Conditional cuts hold the other parameter fixed and are not profile likelihoods or statistical confidence intervals. Synthetic same-grid recovery tests optimizer/implementation, not physical adequacy.'}
(R/'results/inverse_audit.json').write_text(json.dumps(report,indent=2));print(json.dumps(report['synthetic']),flush=True)
