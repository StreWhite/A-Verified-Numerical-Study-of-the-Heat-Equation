from pathlib import Path
import sys,time,csv
from scipy.linalg import solve_banded
from enhance import run as enhance_run
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
sys.path.insert(0,str(Path(__file__).resolve().parent))
from heat import *
ROOT=Path(__file__).resolve().parents[1]; FIG=ROOT/'figures'; OUT=ROOT/'results'; FIG.mkdir(exist_ok=True);OUT.mkdir(exist_ok=True)
rows=[]
def record(kind,method,n,dt,T,e2,ei,**extra):
    rows.append(dict(test=kind,method=method,n=n,dt=dt,T=T,L2=e2,Linf=ei,**extra))
def tex_table(name,caption,header,lines):
    s='\\begin{table}[htbp]\\centering\\small\n\\caption{'+caption+'}\\label{tab:'+name+'}\n\\begin{tabular}{'+'l'*(len(header))+'}\\toprule\n'+' & '.join(header)+r' \\'+'\n\\midrule\n'
    s+='\n'.join(' & '.join(map(str,l))+r' \\' for l in lines)+'\n\\bottomrule\\end{tabular}\\end{table}\n'
    (OUT/(name+'.tex')).write_text(s)

def convergence():
    T=.1; lines=[]
    for scheme in ['FTCS','BE','CN']:
        prev=None
        for n in [15,31,63,127]:
            h=1/(n+1);dt=.15*h*h
            if scheme=='CN':dt=.15*h*h
            x,u,_=simulate(n,dt,T,scheme)
            e2,ei=errors(u,exact(x,T),h)
            order='--' if prev is None else f'{np.log2(prev/e2):.2f}'
            lines.append([scheme,n,f'{dt:.2e}',f'{e2:.3e}',f'{ei:.3e}',order]);record('spatial',scheme,n,dt,T,e2,ei,order=order);prev=e2
    tex_table('spatial','Spatial refinement for the sine solution at $T=0.1$; $\\Delta t=0.15h^2$ to suppress time error. Errors use the exact continuous solution.', ['Method','$N$','$\\Delta t$','$L^2_h$','$L^\\infty$','Order'],lines)
    # Isolated spatial refinement: fixed tiny time step per implicit method.
    # CN temporal error at 1e-4 is O(1e-8); BE is first-order, so it needs a
    # smaller step (1e-7) to push its temporal contribution below the spatial floor.
    lines=[];prev=None
    for method,fixed_dt in [('CN',1e-4),('BE',1e-7)]:
        prev=None
        for n in [15,31,63,127]:
            h=1/(n+1);x,u,_=simulate(n,fixed_dt,T,method)
            e2,ei=errors(u,exact(x,T),h)
            order='--' if prev is None else f'{np.log2(prev/e2):.2f}'
            lines.append([method,n,f'{fixed_dt:.1e}',f'{e2:.3e}',f'{ei:.3e}',order]);record('isolated-spatial',method,n,fixed_dt,T,e2,ei,order=order);prev=e2
    tex_table('spatial_fixed_dt',r'Isolated spatial refinement at fixed $\Delta t$ ($10^{-4}$ for CN, $10^{-7}$ for BE), $T=0.1$, exact sine reference; the temporal contribution lies below the spatial error.', ['Method',r'\(N\)',r'$\Delta t$',r'$L^2_h$',r'$L^\infty$','Order'],lines)
    n=511;T=.1; lines=[]
    for scheme in ['BE','CN']:
        prev=None
        for steps in [10,20,40,80]:
            dt=T/steps;x,u,_=simulate(n,dt,T,scheme);h=1/(n+1); ref=np.exp(-4/h**2*np.sin(np.pi*h/2)**2*T)*np.sin(np.pi*x);e2,ei=errors(u,ref,h);order='--' if prev is None else f'{np.log2(prev/e2):.2f}'
            lines.append([scheme,steps,f'{dt:.5f}',f'{e2:.3e}',order]);record('temporal',scheme,n,dt,T,e2,ei,order=order);prev=e2
    tex_table('temporal','Temporal refinement at fixed $N=511$ and $T=0.1$, against the exact semidiscrete sine mode.', ['Method','Steps','$\\Delta t$','$L^2_h$','Order'],lines)

    # FTCS isolated temporal order, measured against the exact semidiscrete
    # solution (rather than the continuous PDE) to remove the spatial error floor.
    n=31;h=1/(n+1);T=.1;lam=-4/h**2*np.sin(np.pi/(2*(n+1)))**2
    x=np.arange(1,n+1)*h;semidiscrete=np.exp(lam*T)*np.sin(np.pi*x)
    ftcs_lines=[];prev=None
    for steps in [256,512,1024,2048]:
        dt=T/steps;xx,u,_=simulate(n,dt,T,'FTCS');e2,ei=errors(u,semidiscrete,h)
        order='--' if prev is None else f'{np.log2(prev/e2):.2f}'
        ftcs_lines.append(['FTCS',steps,f'{dt:.6f}',f'{e2:.3e}',order]);record('ftcs-temporal','FTCS',n,dt,T,e2,ei,order=order,reference='exact semidiscrete mode');prev=e2
    tex_table('ftcs_temporal',r'FTCS temporal convergence at fixed $N=31$, $T=0.1$, against the exact semidiscrete sine-mode solution (spatial error excluded); $r\le 0.4$ throughout.', ['Method','Steps',r'$\Delta t$','$L^2_h$','Order'],ftcs_lines)

def stress():
    n=99;h=1/(n+1);T=.02; high=lambda x:np.sin(n*np.pi*x); rs=np.linspace(.35,.70,36);lines=[]; growth=[]
    for r in rs:
        dt=r*h*h;x,u,_=simulate(n,dt,T,'FTCS',high)
        amp=np.max(np.abs(u));growth.append(amp)
        record('stability-sweep','FTCS',n,dt,T,'','',maximum=amp,r=f'{r:.4f}')
    fig,ax=plt.subplots(figsize=(7,4));ax.semilogy(rs,np.maximum(growth,1e-300),'o-',ms=3);ax.axvline(.5,color='gray',ls='--',label='mesh-independent $r=0.5$')
    rcrit=1/(2*np.sin(n*np.pi/(2*(n+1)))**2);ax.axvline(rcrit,color='black',ls=':',label=f'finite-grid $r_{{crit}}={rcrit:.6f}')
    ax.set(xlabel='$r$',ylabel='maximum absolute amplitude at $T=0.02$',title='FTCS highest-mode stability sweep');ax.legend(fontsize=8);fig.tight_layout();fig.savefig(FIG/'stability_sweep.pdf');fig.savefig(FIG/'stability_sweep.png',dpi=170);plt.close(fig)
    for r in [.49,.5,.51,.6]:
        dt=r*h*h;x,u,_=simulate(n,dt,T,'FTCS',high);a=np.max(np.abs(u));lines.append([f'{r:.2f}',f'{a:.3e}', 'amplified' if a>1 else 'decayed'])
    tex_table('stability','FTCS high-mode falsification test, $N=99$, $T=0.02$, initial datum $\\sin(99\\pi x)$; the exact mode decays rapidly.', ['$r$','Final max amplitude','Outcome'],lines)
    # CN sign alternating high mode, r large, short time
    r=5.;dt=r*h*h;x,u,hist=simulate(n,dt,6*dt,'CN',high,snapshots=True)
    m=np.sin(n*np.pi*x);coeff=hist@m/(m@m)
    fig,ax=plt.subplots(figsize=(6,3.5));ax.plot(range(len(coeff)),coeff,'o-');ax.set(xlabel='Time-step index',ylabel='High-mode coefficient',title='CN bounded alternating high-frequency mode');fig.tight_layout();fig.savefig(FIG/'cn_oscillation.pdf');fig.savefig(FIG/'cn_oscillation.png',dpi=170);plt.close(fig)
    (OUT/'cn_value.tex').write_text(f'{coeff[1]/coeff[0]:.6f}')

def fidelity():
    n=63;h=1/(n+1);T=.1;dt=.35*h*h
    fig,ax=plt.subplots(figsize=(7,4));x=np.arange(1,n+1)*h;ax.plot(x,exact(x,T),'k-',label='exact')
    lines=[]
    for method in ['FTCS','BE','CN']:
        xx,u,_=simulate(n,dt,T,method);e2,ei=errors(u,exact(x,T),h);lines.append([method,f'{e2:.3e}',f'{ei:.3e}',f'{np.max(u):.5f}']);record('fidelity',method,n,dt,T,e2,ei)
        ax.plot(x,u,'--',label=method,alpha=.8)
    ax.set(xlabel='$x$',ylabel='$u(x,T)$',title='Smooth-mode decay at $T=0.1$');ax.legend();fig.tight_layout();fig.savefig(FIG/'fidelity.pdf');fig.savefig(FIG/'fidelity.png',dpi=170);plt.close(fig)
    tex_table('fidelity','Fidelity of three schemes, $N=63$, $\\Delta t=0.35h^2$, $T=0.1$; exact sine decay is the reference.', ['Method','$L^2_h$','$L^\\infty$','Max $u$'],lines)

def variable():
    # manufactured stationary coefficient with exact solution u=e^-t sin(pi x) and forcing f=u_t-(k u_x)_x
    # k=1+x; flux operator finite volume and forcing on nodes, time-centered for CN
    nlist=[31,63,127,255];T=.1;lines=[];prev=None
    for n in nlist:
        x,h=grid(n); k=lambda z:1+z; op=operator(n,k);dt=.1*h*h; steps=int(np.ceil(T/dt));dt=T/steps
        u=np.sin(np.pi*x)
        lo,di,up=op
        def f(t):return np.exp(-t)*(-np.sin(np.pi*x)-np.pi*np.cos(np.pi*x)+(1+x)*np.pi**2*np.sin(np.pi*x))
        for j in range(steps):
            t=j*dt; u=step(u,dt,'CN',op,f(t),f(t+dt))
        e2,ei=errors(u,np.exp(-T)*np.sin(np.pi*x),h);order='--' if prev is None else f'{np.log2(prev/e2):.2f}';prev=e2
        lines.append([n,f'{e2:.3e}',f'{ei:.3e}',order]);record('variable-kappa', 'CN-forced',n,dt,T,e2,ei,order=order)
    tex_table('variable','Depth direction: variable $\\kappa(x)=1+x$ in conservative form with manufactured forcing and exact $e^{-t}\\sin(\\pi x)$, $T=0.1$, $\\Delta t\\approx0.1h^2$.',['$N$','$L^2_h$','$L^\\infty$','Order'],lines)
    # energy for unforced variable diffusivity
    n=99;x,h=grid(n);dt=.3*h*h
    _,u,hist=simulate(n,dt,.01,'CN',lambda z:np.sin(np.pi*z)+.2*np.sin(3*np.pi*z),lambda z:1+z,snapshots=True)
    E=h*np.sum(hist**2,axis=1);fig,ax=plt.subplots(figsize=(6,3.5));ax.plot(np.arange(len(E))*dt,E);ax.set(xlabel='Time',ylabel='$h\\sum_i u_i^2$',title='Variable diffusivity: discrete energy decay');fig.tight_layout();fig.savefig(FIG/'variable_energy.pdf');fig.savefig(FIG/'variable_energy.png',dpi=170);plt.close(fig)
    (OUT/'energy.tex').write_text(f'{E[0]:.6f} to {E[-1]:.6f}; largest step change {np.max(np.diff(E)):.2e}')

def cost():
    # matched accuracy via search at fixed N; timing median of 3
    n=127;T=.1;target=1e-4;lines=[]
    for method in ['FTCS','BE','CN']:
        found=None
        for steps in sorted(set([10,20,40,80,160,320,640,1280,2560,5120,10240]+list(range(100,5101,200)))):
            dt=T/steps
            if method=='FTCS' and dt/(1/(n+1))**2>.5:continue
            x,u,_=simulate(n,dt,T,method);e2,ei=errors(u,exact(x,T),1/(n+1))
            if e2<=target:found=(steps,dt,e2,ei);break
        if found is None:lines.append([method,'not met','--','--']);continue
        steps,dt,e2,ei=found;times=[]
        simulate(n,dt,T,method)
        for _ in range(3):
            start=time.perf_counter();simulate(n,dt,T,method);times.append(time.perf_counter()-start)
        med=np.median(times);lines.append([method,steps,f'{e2:.3e}',f'{med:.6f}',n*steps]);record('cost',method,n,dt,T,e2,ei,steps=steps,wallclock_s=med,grid_step_work=n*steps)
    tex_table('cost','Matched-accuracy cost: smallest tested time-step count meeting $L^2_h\\le10^{-4}$ at $N=127$, $T=0.1$; median of three wall-clock runs. Hardware-dependent.',['Method','Steps','$L^2_h$','Seconds','Node-steps'],lines)

def main():
    convergence();stress();fidelity();variable();cost();enhance_run(record,tex_table,FIG)
    with open(OUT/'results.csv','w',newline='') as f:
        keys=list(dict.fromkeys(k for r in rows for k in r));w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(rows)
    from extra_figures import run as extra_run
    extra_run()
    from sync_tables import sync
    sync()
    import subprocess, sys
    from pathlib import Path
    for script in ('scan_soil.py','scan_verify.py','scan_boundary_test.py'):
        subprocess.run([sys.executable,str(Path(__file__).with_name(script))],check=True)
    print('Wrote',len(rows),'experiment records and all figures/tables')
if __name__=='__main__':main()
