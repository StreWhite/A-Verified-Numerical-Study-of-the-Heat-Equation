import numpy as np
import matplotlib.pyplot as plt
from heat import grid,operator,step,simulate,exact,errors

def run(record,table,figdir):
    def save(fig,name):
        fig.tight_layout();fig.savefig(figdir/(name+'.png'),dpi=180);fig.savefig(figdir/(name+'.pdf'));plt.close(fig)
    lines=[];prev=None
    for n in (15,31,63,127):
        x,h=grid(n);dt=.4*h*h;_,u,_=simulate(n,dt,.1,'FTCS');e,m=errors(u,exact(x,.1),h);p='--' if prev is None else f'{np.log2(prev/e):.3f}';prev=e;lines.append([n,f'{dt:.3e}',f'{e:.4e}',p]);record('ftcs-r04','FTCS',n,dt,.1,e,m,order=p)
    table('ftcs_r04',r'FTCS joint refinement at $r=0.4$, $h=1/(N+1)$, $T=0.1$, continuous sine reference.',['N',r'$\Delta t$',r'$L_h^2$','Order'],lines)
    fig,ax=plt.subplots();lines=[]
    for n in (9,15,99):
        x,h=grid(n);v=np.sin(n*np.pi*x);rc=1/(2*np.cos(np.pi/(2*(n+1)))**2);rs=np.linspace(.98*rc,1.02*rc,21);g=[]
        for r in rs:
            dt=r*h*h;a=abs(step(v,dt,'FTCS',operator(n))@v/(v@v));g.append(a);record('fine-threshold','FTCS',n,dt,dt,'','',r=r,rate=a,critical=rc)
        ax.plot(rs,g,'o-',ms=3,label=f'N={n}');lines.append([n,f'{rc:.8f}',f'{g[0]:.6f}',f'{g[10]:.6f}',f'{g[-1]:.6f}'])
    ax.axhline(1,ls='--',color='k');ax.set(xlabel='r',ylabel='Absolute one-step modal multiplier');ax.legend();save(fig,'fine_threshold');table('fine_threshold',r'FTCS highest-mode one-step projection, $h=1/(N+1)$, $T=\Delta t=rh^2$; reference $|1+\lambda_N\Delta t|$.',['N',r'$r_c$','0.98 rc','rc','1.02 rc'],lines)
    n=99;x,h=grid(n);T=.005;initial=lambda x:(abs(x-.5)<=.011).astype(float);lines=[];fig,ax=plt.subplots()
    for method,r in [('FTCS',.4)]+[(m,r) for m in ('BE','CN') for r in (1,5,50)]:
        dt=r*h*h;_,u,hist=simulate(n,dt,T,method,initial,snapshots=True);mn=hist.min();changes=np.sum((u[:-1]*u[1:]<0));lines.append([method,r,f'{mn:.5f}',f'{hist.max():.5f}',changes]);record('nonsmooth',method,n,dt,T,'','',minimum=mn,maximum=hist.max(),sign_changes=changes);ax.plot(x,u,label=f'{method} r={r}')
    ax.set(xlabel='x',ylabel='u(x,T)');ax.legend(fontsize=7);save(fig,'nonsmooth');table('nonsmooth',r'Nonnegative box initial data, $N=99$, $h=0.01$, $T=0.005$, $\Delta t=rh^2$. Min/max over all snapshots; final adjacent strict sign changes. Reference: positivity and maximum principle.',['Method','r','Min','Max','Changes'],lines)
    fig,ax=plt.subplots();lines=[]
    for n in (15,31,99):
        x,h=grid(n);op=operator(n,lambda z:1+z);lo,di,up=op;A=np.diag(di)+np.diag(up[:-1],1)+np.diag(lo[1:],-1);w,V=np.linalg.eigh(A);v=V[:,0];dc=-2/w[0];bound=h*h/4;ratios=np.linspace(.9,1.1,21);g=[]
        for q in ratios:
            dt=q*dc;a=abs(step(v,dt,'FTCS',op)@v);g.append(a);record('variable-threshold','FTCS',n,dt,dt,'','',ratio=q,rate=a,critical=dc)
        ax.plot(ratios,g,'o-',ms=3,label=f'N={n}');lines.append([n,f'{dc:.6e}',f'{bound:.6e}',f'{dc/bound:.4f}',f'{g[10]:.8f}'])
    ax.axhline(1,color='k',ls='--');ax.set(xlabel='dt / critical dt',ylabel='Absolute one-step multiplier');ax.legend();save(fig,'variable_threshold');table('variable_threshold',r'Variable $\kappa=1+x$, FTCS, $h=1/(N+1)$, one step $T=\Delta t$; eigenvector projection reference $|1-2\Delta t/\Delta t_c|$.',['N',r'$\Delta t_c$', 'Bound','Ratio','Rate at threshold'],lines)
    # steady interface benchmark with nonzero boundary values, interface at central face
    lines=[];prev={};fig,ax=plt.subplots()
    for n in (16,32,64,128):
        x,h=grid(n);ref=np.where(x<=.5,1.6*x,.8+.4*(x-.5));k=np.where(np.arange(n+2)*h<.5,1.,4.)
        for name,faces in [('Arithmetic',(k[:-1]+k[1:])/2),('Harmonic',2*k[:-1]*k[1:]/(k[:-1]+k[1:]))]:
            A=np.diag(faces[:-1]+faces[1:])-np.diag(faces[1:-1],1)-np.diag(faces[1:-1],-1);b=np.zeros(n);b[-1]=faces[-1];u=np.linalg.solve(A,b);e,m=errors(u,ref,h);flux=faces*np.diff(np.r_[0,u,1])/h;p='--' if name not in prev or name=='Harmonic' else f'{np.log(prev[name][0]/e)/np.log(prev[name][1]/h):.3f}';prev[name]=(e,h);lines.append([name,n,f'{e:.3e}',p,f'{max(abs(flux-1.6)):.3e}']);record('interface',name,n,0,0,e,m,order=p,flux_error=max(abs(flux-1.6))); 
            if n==16:ax.plot(x,u-ref,'o-',label=name)
    ax.set(xlabel='x',ylabel='Signed steady solution error');ax.legend();save(fig,'interface');table('interface',r'Steady interface benchmark ($\kappa=1,4$, interface $x=1/2$), $h=1/(N+1)$; no time step. Exact piecewise linear reference, flux magnitude 1.6.',['Average','N',r'$L_h^2$','Order','Max flux error'],lines)
