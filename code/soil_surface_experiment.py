"""Exploratory 0--20 inch soil column with air/solar Robin surface forcing.

Run: put Circleville_SCAN_2019_Aug.csv beside this file, then run
python soil_surface_experiment.py. Alternatively, the project's uploaded
CSV at ../upload/Circleville_SCAN_2019_Aug(3).csv is used.
The original 2--20 inch M0/M1 baseline is included only if the project code
at ../latest/code/scan_soil.py is present.
No site thermal properties or surface heat flux were independently measured.
"""
from pathlib import Path
import csv, json, sys
import numpy as np
from scipy.linalg import solve_banded
from scipy.optimize import minimize
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1]
CSV=ROOT/'data/Circleville_SCAN_2019_Aug.csv'
if not CSV.exists(): CSV=ROOT/'upload/Circleville_SCAN_2019_Aug(3).csv'
OUT=Path(__file__).resolve().parent/'soil_surface_results'
OUT.mkdir(exist_ok=True)
with CSV.open(newline='') as f:
    rows=list(csv.reader(line for line in f if line.strip() and not line.startswith('#')))
data=np.array([[float(x) for x in row[1:]] for row in rows[1:]],float)
assert data.shape==(144,12) and np.isfinite(data).all()
temp=(data[:,:6]-32)*5/9
air=(data[:,5]-32)*5/9
solar=data[:,6]
depth=np.array([0,2,4,8,20])*.0254
train=slice(1,72); hold=slice(72,120); extra=slice(120,144)

def simulate(alpha,beta,delta,dx=.0127,substeps=12,n_hours=144):
    """CN conservative finite-volume system, T at 20 in prescribed hourly.

    Surface downward flux divided by heat capacity:
      q/C = beta * (Tair + delta * solar - Tsurface)
    beta has m/s; delta has K/(W/m^2). Initial surface T is linearly
    extrapolated from 2 and 4 in; measured 2/4/8/20 form the initial profile.
    """
    n=round(depth[-1]/dx); h=depth[-1]/n; dt=3600/substeps
    z=np.linspace(0,depth[-1],n+1)
    init_surface=2*temp[0,0]-temp[0,1]
    # temp columns 0:2in 1:4in 2:8in 3:20in; array above is 0,2,4,8,20
    u=np.interp(z[:-1],depth,np.r_[init_surface,temp[0,[0,1,2,3]]])
    m=n
    a=np.atleast_1d(alpha)
    # Face-centred conductivity/diffusivity. With the 0.5-inch grid,
    # z=5 inches is an exact node and every face lies entirely in one layer.
    mid=z[:-1]+h/2
    if len(a)==3:
        face=np.where(mid<.0508,a[0],np.where(mid<.127,a[1],a[2]))
    else:
        face=np.where(mid<.127,a[0],a[-1])
    lower=face[:m-1]/h**2
    upper=face[:m-1]/h**2; upper[0]=2*face[0]/h**2
    diag=np.empty(m)
    diag[0]=-2*face[0]/h**2-2*beta/h
    diag[1:]=-(face[:m-1]+face[1:m])/h**2
    th=.5
    ab=np.zeros((3,m))
    ab[0,1:]=-th*dt*upper
    ab[1]=1-th*dt*diag
    ab[2,:-1]=-th*dt*lower
    index=np.array([round(v/h) for v in depth[1:4]])
    assert np.max(np.abs(z[index]-depth[1:4]))<1e-10
    pred=np.empty((n_hours,3));pred[0]=u[index]
    maxsurf=u[0]
    for k in range(n_hours-1):
        for j in range(substeps):
            w0=j/substeps;w1=(j+1)/substeps
            rhs=u+dt*(1-th)*(diag*u+np.r_[0,lower*u[:-1]]+np.r_[upper*u[1:],0])
            a0=air[k]*(1-w0)+air[k+1]*w0
            a1=air[k]*(1-w1)+air[k+1]*w1
            s0=solar[k]*(1-w0)+solar[k+1]*w0
            s1=solar[k]*(1-w1)+solar[k+1]*w1
            b0=(2*beta/h)*(a0+delta*s0)
            b1=(2*beta/h)*(a1+delta*s1)
            d0=temp[k,3]*(1-w0)+temp[k+1,3]*w0
            d1=temp[k,3]*(1-w1)+temp[k+1,3]*w1
            rhs[0]+=dt*((1-th)*b0+th*b1)
            rhs[-1]+=dt*face[-1]/h**2*((1-th)*d0+th*d1)
            u=solve_banded((1,1),ab,rhs,overwrite_ab=False,overwrite_b=True,check_finite=False)
            maxsurf=max(maxsurf,u[0])
        pred[k+1]=u[index]
    return pred,float(maxsurf)

def params(x,solar_model=True,layered=False):
    alpha=[10**x[0],10**x[1]] if layered else 10**x[0]
    pos=2 if layered else 1
    beta=10**x[pos];delta=x[pos+1] if solar_model else 0.
    return alpha,beta,delta

def fit(solar_model=True,layered=False):
    bounds=[(-8,-5.7)]*(2 if layered else 1)+[(-7,-4)] + ([(0,.08)] if solar_model else [])
    if layered:
        seeds=[[-6.4,-6.7,-5.2,.02],[-6.1,-7,-5.2,.015],[-6.5,-6.5,-5.2,.03]]
    else:
        seeds=([[-6.4,-5.2,.02],[-7,-5,.04],[-6,-5.8,.005]] if solar_model
               else [[-6.4,-5.2],[-7,-5],[-6,-5.8]])
    def objective(x):
        pred,_=simulate(*params(x,solar_model,layered),n_hours=72)
        e=pred[train]-temp[train,:3]
        return float(np.mean(e**2))
    runs=[minimize(objective,x,bounds=bounds,method='L-BFGS-B',options={'maxiter':80,'ftol':1e-10}) for x in seeds]
    best=min(runs,key=lambda q:q.fun)
    return params(best.x,solar_model,layered),{'success':bool(best.success),'message':str(best.message),
                                      'train_mse':float(best.fun),'all_fits':[
            {'params':list(map(float,q.x)),'mse':float(q.fun),'success':bool(q.success)} for q in runs]}

def metrics(pred,which):
    e=pred[which]-temp[which,:3]
    rmse=np.sqrt(np.mean(e*e,axis=0))
    bias=np.mean(e,axis=0)
    peaks=np.max(pred[which],axis=0)
    obs_peaks=np.max(temp[which,:3],axis=0)
    return {'rmse_C':rmse.tolist(),'bias_C':bias.tolist(),
            'max_C':peaks.tolist(),'observed_max_C':obs_peaks.tolist(),
            'peak_shortfall_C':(peaks-obs_peaks).tolist()}

def harmonic(pred,which):
    from numpy.linalg import lstsq
    v=pred[which]
    hours=np.arange(len(v))
    x=np.c_[np.ones(len(v)),np.cos(2*np.pi*hours/24),np.sin(2*np.pi*hours/24)]
    coef=lstsq(x,v,rcond=None)[0]
    amp=np.hypot(coef[1],coef[2]); phase=np.arctan2(coef[2],coef[1])
    # The phase of cos(w t - phi) is atan2(sin coefficient, cos coefficient).
    lag=((phase[2]-phase[1])%(2*np.pi))*24/(2*np.pi)
    return {'amp8_over_4':float(amp[2]/amp[1]),'lag8_behind_4_hours':float(lag)}

if __name__=='__main__':
    results={'input':str(CSV.name),'train':'Aug 15-17 (hours 1..71)',
             'holdout':'Aug 18-19 (hours 72..119)','extra':'Aug 20 (hours 120..143)',
             'initial_surface':'linear extrapolation from 2in and 4in at hour zero',
             'surface_flux':'q/C=beta*(Tair+delta*solar-Tsurface)',
             'units':{'alpha':'m2/s','beta':'m/s','delta':'K per (W/m2)'},
             'notes':['2/4/8in observations all enter fitting on training hours; 20in and air/solar histories are known inputs on evaluation hours.',
                      'At hour zero, 2/4/8 readings set the initial profile, so hour zero is excluded from fitting errors.',
                      'The solar heat flux and surface temperature are inferred, not measured.']}
    predictions={}
    for name,solar_on,layer_on in [('surface_air_only',False,False),('surface_air_solar',True,False),('surface_layered_air_solar',True,True)]:
        p,info=fit(solar_on,layer_on)
        pred,maxsurf=simulate(*p);fine,_=simulate(*p,dx=.00635,substeps=24)
        predictions[name]=pred
        results[name]={'params':{'alpha':list(map(float,np.atleast_1d(p[0]))),'beta':float(p[1]),'delta':float(p[2])},
                       'optimizer':info,'surface_max_C':maxsurf,
                       'grid_difference_max_C':float(np.max(abs(pred-fine))),
                       'fit':metrics(pred,train),'holdout':metrics(pred,hold),
                       'extra':metrics(pred,extra),'holdout_daily':harmonic(pred,hold)}
    results['observed_daily']=harmonic(temp[:,:3],hold)
    # Existing 2--20in baseline; different forcing and sensor roles.
    if (ROOT/'latest/code/scan_soil.py').exists():
        sys.path.insert(0,str(ROOT/'latest/code'))
        import scan_soil as old
        p3,_=old.fit(72)
        old0,_=old.sim([10**p3])
        from scipy.optimize import minimize as opt
        o=opt(lambda p:old.loss(p,72),[p3,p3],method='L-BFGS-B',bounds=[(-8,-5)]*2)
        old1,_=old.sim(10**o.x)
        results['baseline_M0_2to20']={'params_alpha':[float(10**p3)],'holdout':metrics(np.column_stack([temp[:,0],old0]),hold)}
        results['baseline_M1_2to20']={'params_alpha':list(map(float,10**o.x)),'holdout':metrics(np.column_stack([temp[:,0],old1]),hold)}
    results['comparison_caution']='Baseline has measured 2in and 20in boundary inputs, surface models use measured air, solar, 20in boundary and the 2in is an internal checked depth. Different information is supplied; RMSE alone is not a controlled comparison.'
    (OUT/'metrics.json').write_text(json.dumps(results,indent=2,ensure_ascii=False))
    np.savetxt(OUT/'predictions.csv',np.column_stack([np.arange(144),temp[:,:4],predictions['surface_air_only'],predictions['surface_air_solar'],predictions['surface_layered_air_solar']]),
       delimiter=',',comments='',header='hour,T2_C,T4_C,T8_C,T20_C,air_only_T2_C,air_only_T4_C,air_only_T8_C,air_solar_T2_C,air_solar_T4_C,air_solar_T8_C,layered_T2_C,layered_T4_C,layered_T8_C')
    fig,axs=plt.subplots(3,1,figsize=(10,8),sharex=True)
    for j,ax in enumerate(axs):
        ax.plot(temp[:,j],color='black',lw=1.5,label='Observed')
        ax.plot(predictions['surface_air_only'][:,j],label='Surface air only',lw=1)
        ax.plot(predictions['surface_air_solar'][:,j],label='Surface air + solar',lw=1)
        ax.plot(predictions['surface_layered_air_solar'][:,j],label='Surface layered + air + solar',lw=1)
        ax.axvline(71.5,color='gray',ls='--');ax.axvline(119.5,color='gray',ls=':')
        ax.set_ylabel(f'{[2,4,8][j]} in (°C)');ax.legend(fontsize=8,ncol=3)
    axs[-1].set_xlabel('Hours since 15 Aug 2019')
    fig.suptitle('Exploratory 0–20 in surface-driven soil models (conditional hindcast)')
    fig.tight_layout();fig.savefig(OUT/'surface_vs_observed.pdf');fig.savefig(OUT/'surface_vs_observed.png',dpi=170)
    for name in ['surface_air_only','surface_air_solar','surface_layered_air_solar']:
        r=results[name];print(name,'params',r['params'],'holdout RMSE 2/4/8',r['holdout']['rmse_C'],
              'heldout 4in peak',r['holdout']['max_C'][1],'observed',r['holdout']['observed_max_C'][1],
              'grid diff',r['grid_difference_max_C'])
    if 'baseline_M0_2to20' in results:
        print('baseline 4/8 RMSE',results['baseline_M0_2to20']['holdout']['rmse_C'][1:],results['baseline_M1_2to20']['holdout']['rmse_C'][1:])
