"""Additional independently regenerated figures for the Heat Equation report."""
from pathlib import Path
import csv, sys, time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from heat import grid,operator,simulate,exact,errors,step
ROOT=Path(__file__).resolve().parents[1]
FIG=ROOT/"figures"
OUT=ROOT/"results"
def load():
    with (OUT/"results.csv").open() as f:return list(csv.DictReader(f))
def finish(fig,name):
    fig.tight_layout();fig.savefig(FIG/name);fig.savefig((FIG/name).with_suffix(".png"),dpi=170);plt.close(fig)
def run():
    data=load()
    # 5,6: convergence, sourced directly from numerical CSV
    fig,ax=plt.subplots(figsize=(6.8,4.2))
    r=[z for z in data if z["test"]=="isolated-spatial" and z["method"]=="CN"]
    h=np.array([1/(int(z["n"])+1) for z in r]);e=np.array([float(z["L2"]) for z in r])
    ax.loglog(h,e,'o-',label='CN, fixed dt=1e-4')
    ax.loglog(h,e[0]*(h/h[0])**2,'k--',label='slope 2')
    ax.set(xlabel='Grid spacing h',ylabel='Discrete L2 error',title='Isolated spatial refinement, T=0.1');ax.legend()
    finish(fig,'spatial_convergence.pdf')
    fig,ax=plt.subplots(figsize=(6.8,4.2))
    for method,power in [('BE',1),('CN',2)]:
        r=[z for z in data if z['test']=='temporal' and z['method']==method]
        dt=np.array([float(z['dt']) for z in r]);e=np.array([float(z['L2']) for z in r])
        ax.loglog(dt,e,'o-',label=method)
        ax.loglog(dt,e[0]*(dt/dt[0])**power,'--',alpha=.65,label=f'{method} slope {power}')
    ax.set(xlabel='Time step dt',ylabel='Discrete L2 error',title='Temporal refinement, N=511, T=0.1');ax.legend(fontsize=8)
    finish(fig,'temporal_convergence.pdf')
    # 7: time evolution of error with same time grid
    n=63;h=1/(n+1);dt=.35*h*h;T=.1
    fig,ax=plt.subplots(figsize=(6.8,4.2))
    for method in ['FTCS','BE','CN']:
        x,u,hist=simulate(n,dt,T,method,snapshots=True)
        count=int(np.floor(T/dt+1e-12))
        times=np.arange(count+1)*dt
        if len(hist)>len(times):times=np.r_[times,T]
        err=np.array([errors(v,exact(x,t),h)[0] for t,v in zip(times,hist)])
        ax.plot(times,err,label=method)
    ax.set(xlabel='Time',ylabel='Discrete L2 error',title='Error evolution, N=63, dt=0.35 h²');ax.legend()
    finish(fig,'error_vs_time.pdf')
    # 8: numerical amplification from a single eigenmode step versus exact discrete factor
    n=99;h=1/(n+1);j=n;x=np.arange(1,n+1)*h;v=np.sin(j*np.pi*x)
    rs=np.linspace(.05,5,75)
    fig,ax=plt.subplots(figsize=(7.2,4.3))
    for method in ['FTCS','BE','CN']:
        measured=[]
        for r in rs:
            _,u,_=simulate(n,r*h*h,r*h*h,method,lambda z:np.sin(j*np.pi*z))
            measured.append(float(u@v/(v@v)))
        lam=-4*np.sin(j*np.pi/(2*(n+1)))**2
        z=rs*lam
        theory={'FTCS':1+z,'BE':1/(1-z),'CN':(1+z/2)/(1-z/2)}[method]
        ax.plot(rs,theory,label=f'{method} theory')
        ax.plot(rs[::8],np.array(measured)[::8],'o',ms=3,label=f'{method} measured')
    ax.axhline(-1,color='gray',ls=':',lw=.7)
    ax.set(xlabel='r = dt/h²',ylabel='Signed modal amplification',title='Exact discrete amplification vs numerical one-step measurement')
    ax.set_ylim(-4,2);ax.legend(ncol=2,fontsize=7)
    finish(fig,'amplification_validation.pdf')
    # 9: manufactured variable-coefficient solution, reuse exactly the numerical discretization from run_all
    n=127;x,h=grid(n);T=.1;dt=.1*h*h;steps=int(np.ceil(T/dt));dt=T/steps
    lo,di,up=operator(n,lambda z:1+z)
    u=np.sin(np.pi*x)
    def force(t):return np.exp(-t)*(-np.sin(np.pi*x)-np.pi*np.cos(np.pi*x)+(1+x)*np.pi**2*np.sin(np.pi*x))
    for j in range(steps):
        t=j*dt; u=step(u,dt,'CN',(lo,di,up),force(t),force(t+dt))
    ref=np.exp(-T)*np.sin(np.pi*x)
    fig,ax=plt.subplots(figsize=(6.8,4.2))
    ax.plot(x,ref,label='Manufactured exact')
    ax.plot(x,u,'--',label='CN conservative flux')
    ax.set(xlabel='x',ylabel='u(x,T)',title='Variable kappa=1+x, forced problem, N=127, T=0.1');ax.legend()
    finish(fig,'variable_solution.pdf')
    fig,ax=plt.subplots(figsize=(6.8,4.2))
    ax.plot(x,u-ref,label='Signed error')
    ax.axhline(0,color='gray',lw=.7)
    ax.set(xlabel='x',ylabel='Numerical minus exact',title='Variable diffusion pointwise error, N=127, T=0.1')
    finish(fig,'variable_pointwise_error.pdf')
    # 10: matched accuracy cost; do not fabricate unachieved methods
    r=[z for z in data if z['test']=='cost']
    fig,ax=plt.subplots(figsize=(6.8,4.2))
    labels=[z['method'] for z in r];sec=[float(z['wallclock_s']) for z in r]
    bars=ax.bar(labels,sec)
    for bar,z in zip(bars,r):
        ax.text(bar.get_x()+bar.get_width()/2,bar.get_height(),f"L2={float(z['L2']):.1e}",ha='center',va='bottom',fontsize=8)
    ax.set(xlabel='Method meeting L2 <= 1e-4',ylabel='Median wall time (s)',title='Matched-accuracy cost, N=127, T=0.1')
    ax.set_ylim(0,max(sec)*1.3)
    finish(fig,'matched_cost.pdf')
    print('Generated seven additional verification figures.')
if __name__=='__main__':run()
