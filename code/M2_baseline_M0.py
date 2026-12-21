from pathlib import Path
import json
import numpy as np
from scipy.optimize import minimize_scalar
import scan_soil as s
R=Path(__file__).resolve().parents[1]
scale=s.y[1:72,1:3].std(axis=0)
def loss(p):
 v,_=s.sim([10**p],obs=s.y[:72]);return np.mean(((v[1:]-s.y[1:72,1:3])/scale)**2)
f=minimize_scalar(loss,bounds=(-8,-5),method='bounded');v,_=s.sim([10**f.x]);r={'alpha_m2_s':float(10**f.x),'training_balanced_MSE':float(f.fun),'success':bool(f.success),'metrics':{}}
for n,sl in [('Aug18_19',slice(72,120)),('Aug20',slice(120,144))]:
 e=v[sl]-s.y[sl,1:3];r['metrics'][n]={'rmse_C':np.sqrt((e*e).mean(axis=0)).tolist(),'bias_C':e.mean(axis=0).tolist()}
(R/'results/M2_baseline_M0.json').write_text(json.dumps(r,indent=2));print(r)
