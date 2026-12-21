"""Post-hoc extended-date diagnostic, separate from the original predeclared SCAN test.

Run from project root: python code/scan_extended.py
Uses additional official hourly SCAN export in data/circleville_extended.csv.
Train 15–17 Aug, select empirical lags on 18–20 Aug, evaluate 21–31 Aug.
Source URL:
https://wcc.sc.egov.usda.gov/reportGenerator/view/customSingleStationReport/hourly/start_of_period/2125:UT:SCAN%7Cid=%22%22%7Cname/2019-08-15,2019-08-31:M%7C8/stationId,TOBS::value,SRADV::value,WSPDV::value,STO:-2:value,STO:-4:value,STO:-8:value,STO:-20:value,STO:-40:value?fitToScreen=false
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.optimize import minimize, minimize_scalar
import matplotlib.pyplot as plt
import scan_soil

ROOT=Path(__file__).resolve().parents[1]
df=pd.read_csv(ROOT/'data/circleville_extended.csv',comment='#',parse_dates=['Date'])
assert len(df)==408 and df.Date.diff().iloc[1:].eq(pd.Timedelta(hours=1)).all()
y=(df[['T2_F','T4_F','T8_F','T20_F']].to_numpy(float)-32)*5/9

def loss(p):
    v,_=scan_soil.sim(10**np.atleast_1d(p),obs=y[:72])
    return float(np.mean((v[1:]-y[1:72,1:3])**2))

p0=minimize_scalar(lambda p:loss([p]),bounds=(-8,-5),method='bounded').x
p1=minimize(loss,[p0,p0],bounds=[(-8,-5)]*2,method='L-BFGS-B').x
physical,_=scan_soil.sim(10**p1,obs=y)
predict=np.full((len(y),2),np.nan)
res={'model':'post-hoc conditional boundary-transfer diagnostic',
     'train':'2019-08-15..17','lag_selection':'2019-08-18..20',
     'untouched_evaluation':'2019-08-21..31',
     'layered_alpha_m2_s':(10**p1).tolist()}
for col,depth in [(1,4),(2,8)]:
    variants=[]
    for lag in range(13):
        t=np.arange(lag,len(y))
        X=np.c_[np.ones(len(t)),y[t-lag,0],y[t,3]]
        tr=(t>=max(lag,1))&(t<72)
        val=(t>=72)&(t<144)
        coef=np.linalg.lstsq(X[tr],y[t[tr],col],rcond=None)[0]
        score=np.sqrt(np.mean((X[val]@coef-y[t[val],col])**2))
        variants.append((score,lag,coef))
    score,lag,coef=min(variants,key=lambda x:x[0])
    t=np.arange(lag,len(y))
    predict[t,col-1]=np.c_[np.ones(len(t)),y[t-lag,0],y[t,3]]@coef
    test=slice(144,None)
    rmse=lambda v:float(np.sqrt(np.mean((v-y[test,col])**2)))
    res[f'{depth}in']={'lag_h':lag,'coefficients_C':coef.tolist(),
                      'selection_rmse_C':float(score),
                      'test_M1_rmse_C':rmse(physical[test,col-1]),
                      'test_transfer_rmse_C':rmse(predict[test,col-1])}

res['observed_max_F']={s:int(df[f'T{s}_F'].max()) for s in [2,4,8,20]}
res['fraction_4in_above_both_boundaries_on_test']=float(np.mean(y[144:,1]>np.maximum(y[144:,0],y[144:,3])))
(ROOT/'results/scan_extended.json').write_text(json.dumps(res,indent=2))
fig,axes=plt.subplots(2,1,figsize=(10,5.5),sharex=True)
for k,ax in enumerate(axes):
    ax.plot(df.Date.iloc[144:],y[144:,k+1],color='black',label='Observed',lw=1.4)
    ax.plot(df.Date.iloc[144:],physical[144:,k],color='#36547d',label='M1 diffusion',lw=1.1)
    ax.plot(df.Date.iloc[144:],predict[144:,k],color='#c96d24',label='Empirical delayed transfer',lw=1.1)
    ax.set_ylabel(f'{[4,8][k]} in ($^\\circ$C)')
    ax.legend(ncol=3,fontsize=8)
axes[-1].set_xlabel('August 2019: untouched evaluation, observed 2- and 20-in inputs')
fig.tight_layout()
fig.savefig(ROOT/'figures/scan_extended.pdf')
fig.savefig(ROOT/'figures/scan_extended.png',dpi=170)
print(json.dumps(res,indent=2))
