import numpy as np
from scipy.linalg import solve_banded

def grid(n):
    h=1/(n+1); return np.arange(1,n+1)*h,h

def operator(n,kappa=1.0):
    x,h=grid(n); faces=np.arange(n+1)*h+h/2
    k=np.asarray(kappa(faces),float) if callable(kappa) else np.full(n+1,float(kappa))
    lower=k[:-1]/h**2; upper=k[1:]/h**2
    diag=-(lower+upper)
    return lower,diag,upper

def step(u,dt,scheme,op,source_now=0.,source_next=0.):
    lo,di,up=op
    Au=di*u
    Au[1:]+=lo[1:]*u[:-1]
    Au[:-1]+=up[:-1]*u[1:]
    if scheme=='FTCS':return u+dt*(Au+source_now)
    theta={'BE':1.,'CN':.5}[scheme]
    rhs=u+(1-theta)*dt*Au+dt*((1-theta)*source_now+theta*source_next)
    ab=np.zeros((3,len(u)));ab[1]=1-theta*dt*di
    ab[0,1:]=-theta*dt*up[:-1];ab[2,:-1]=-theta*dt*lo[1:]
    return solve_banded((1,1),ab,rhs,check_finite=False)

def simulate(n,dt,T,scheme,initial=lambda x:np.sin(np.pi*x),kappa=1.,snapshots=False):
    x,h=grid(n);op=operator(n,kappa);u=np.asarray(initial(x),float).copy(); t=0.; hist=[u.copy()]
    count=int(np.floor(T/dt+1e-12)); rem=T-count*dt
    for _ in range(count):u=step(u,dt,scheme,op);hist.append(u.copy()) if snapshots else None
    if rem>1e-12:u=step(u,rem,scheme,op);hist.append(u.copy()) if snapshots else None
    return x,u,np.array(hist) if snapshots else None

def exact(x,t,kappa=1.):return np.exp(-kappa*np.pi**2*t)*np.sin(np.pi*x)
def errors(u,ref,h):
    e=np.abs(u-ref);return np.sqrt(h*np.sum(e**2)),np.max(e)
