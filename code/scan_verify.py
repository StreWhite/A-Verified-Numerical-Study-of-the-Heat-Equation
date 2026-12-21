from scan_soil import *
def run():
 p=np.linspace(-8,-5,13); E=np.array([[loss([x,y],72) for x in p] for y in p]); m=json.loads((R/'results/scan_metrics.json').read_text()); best=np.log10(m['M1-three']['alpha']); val=loss(best,72)
 np.savetxt(R/'results/scan_parameter_grid.csv',[(10**x,10**y,E[j,i]) for j,y in enumerate(p) for i,x in enumerate(p)],delimiter=',',header='alpha1,alpha2,training_mse',comments='')
 fig,ax=plt.subplots(figsize=(6,4)); im=ax.contourf(p,p,E,levels=25); ax.plot(*best,'r*',label='Local fit'); ax.set(xlabel='log10 alpha1 (m²/s)',ylabel='log10 alpha2 (m²/s)'); ax.legend(); fig.colorbar(im,label='Training MSE (C²)'); fig.tight_layout(); fig.savefig(R/'figures/scan_identifiability.pdf'); plt.close(fig)
 obs=np.tile(10+2*zobs,(3,1)); errors=[]
 for theta in (0,.5,1):
  v,_=sim([4e-7],36,60,theta,obs); errors.append(float(np.max(abs(v-obs[:,1:3])))); assert errors[-1]<1e-10
 print('Steady linear oracle errors',errors,'grid minimum',E.min(),'local MSE',val)
 (R/'results/scan_verification.json').write_text(json.dumps({'steady_errors':errors,'grid_min':float(E.min()),'local_mse':val},indent=2))
if __name__=='__main__':run()
