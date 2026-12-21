import numpy as np
from heat import grid,operator,step,simulate,exact,errors

def test():
    n=31;x,h=grid(n);m=np.sin(np.pi*x)
    op=operator(n); lam=-4/h**2*np.sin(np.pi/(2*(n+1)))**2
    A=op[1]*m;A[1:]+=op[0][1:]*m[:-1];A[:-1]+=op[2][:-1]*m[1:]
    assert np.max(np.abs(A-lam*m))<1e-9
    dt=.2*h*h
    for method in ('FTCS','BE','CN'):
        u=step(m.copy(),dt,method,op)
        g={'FTCS':1+dt*lam,'BE':1/(1-dt*lam),'CN':(1+.5*dt*lam)/(1-.5*dt*lam)}[method]
        assert np.max(np.abs(u-g*m))<1e-11,(method,np.max(np.abs(u-g*m)))
    x,u,_=simulate(63,.2/64**2,.1,'CN'); assert errors(u,exact(x,.1),1/64)[0]<2e-4
    print('All smoke tests passed')
if __name__=='__main__':test()

# Additional independent structural checks.
for n in (9,31):
    x,h=grid(n);v=np.sin(n*np.pi*x);rc=1/(2*np.cos(np.pi*h/2)**2)
    assert np.linalg.norm(step(v,1.01*rc*h*h,'FTCS',operator(n)))>np.linalg.norm(v)
    lo,di,up=operator(n,lambda x:1+x)
    A=np.diag(di)+np.diag(up[:-1],1)+np.diag(lo[1:],-1)
    assert np.allclose(A,A.T) and np.linalg.eigvalsh(A)[-1]<0
    for method in ('BE','CN'):
        assert np.linalg.norm(step(v,h*h,method,(lo,di,up)))<=np.linalg.norm(v)
print('Additional stability, symmetry and energy checks passed')

# Forced CN: exact semidiscrete manufactured mode, with independent dense oracle.
n=15; x,h=grid(n); op=operator(n,lambda z:1+z)
lo,di,up=op; A=np.diag(di)+np.diag(up[:-1],1)+np.diag(lo[1:],-1)
v=np.sin(np.pi*x); dt=.01; f0=v; f1=2*v
assert np.allclose(step(v,dt,'CN',op,f0,f1),np.linalg.solve(np.eye(n)-dt*A/2,(np.eye(n)+dt*A/2)@v+dt*(f0+f1)/2))
assert np.array_equal(step(v,dt,'CN',op),step(v,dt,'CN',op,0.,0.))
def forced_error(m):
    dt=.1/m; u=v.copy()
    def f(t): return np.exp(-t)*(-v-A@v)
    for j in range(m): u=step(u,dt,'CN',op,f(j*dt),f((j+1)*dt))
    return np.linalg.norm(u-np.exp(-.1)*v)
e=[forced_error(m) for m in (10,20,40)]
assert all(1.9<np.log2(a/b)<2.1 for a,b in zip(e,e[1:])),e
print('Forced CN dense oracle, zero-source and temporal-order checks passed')
