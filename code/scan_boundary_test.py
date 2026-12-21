"""Independent exact affine-in-time boundary oracle and semidiscrete time oracle."""
from scan_soil import *
import platform, scipy, matplotlib, sys

def run():
 a=4e-7; L=zobs[-1]-zobs[0]; n=36; h=L/n; x=np.linspace(0,L,n+1); k=np.pi/L; T=7200.; rate=a*k*k
 # Exact quadratic solution: linear time-dependent endpoints, exact centred second derivative.
 # Initial profile quadratic cannot be reconstructed from four sensors, so use a separate
 # exact piecewise-linear initial state and its discrete sine expansion for time convergence.
 obs=np.array([10+2*zobs+0.5*j for j in range(3)])
 # affine boundary ramp, subtract spatially constant ramp; exact discrete solution via eigenmodes
 j=np.arange(1,n); Q=np.sqrt(2/n)*np.sin(np.pi*np.outer(j,j)/n); lam=-4*a/h**2*np.sin(np.pi*j/(2*n))**2
 c=Q.T@np.full(n-1,-.5/3600); exact=10+2*(x[1:-1]+zobs[0])+1+Q@(c*np.expm1(lam*T)/lam)
 ref=np.interp(zobs[1:3],x+zobs[0],np.r_[obs[-1,0],exact,obs[-1,3]])
 records=[]
 for name,theta in [('FTCS',0),('BE',1),('CN',.5)]:
  prev=None
  for sub in (60,120,240,480):
   v,_=sim([a],n,sub,theta,obs); e=float(np.max(abs(v[-1]-ref))); order=None if prev is None else float(np.log2(prev/e)); records.append([name,3600/sub,e,order]); prev=e
  assert records[-1][-1] > (1.8 if theta==.5 else .9)
 # spatial convergence against continuous sine-series solution for same ramp
 modes=np.arange(1,2000,2); xx=zobs[1:3]-zobs[0]; ll=-a*(modes*np.pi/L)**2; cc=-.5/3600*4/(modes*np.pi)
 refc=10+2*zobs[1:3]+1+np.sin(np.outer(xx,modes*np.pi/L))@(cc*np.expm1(ll*T)/ll)
 spatial=[]; prev=None
 for nn in (18,36,72,144):
  v,_=sim([a],nn,720,.5,obs); e=float(np.max(abs(v[-1]-refc))); spatial.append([nn,e,None if prev is None else float(np.log2(prev/e))]);prev=e
 assert spatial[-1][-1]>1.8
 cpu=next((s.split(':',1)[1].strip() for s in Path('/proc/cpuinfo').read_text().splitlines() if s.startswith('model name')),platform.processor()) if Path('/proc/cpuinfo').exists() else platform.processor()
 env={'cpu':cpu,'platform':platform.platform(),'python':platform.python_version(),'numpy':np.__version__,'scipy':scipy.__version__,'matplotlib':matplotlib.__version__}
 (R/'results/scan_boundary_test.json').write_text(json.dumps({'temporal':records,'spatial':spatial,'environment':env},indent=2)); print(records,spatial,env)
if __name__=='__main__':run()
