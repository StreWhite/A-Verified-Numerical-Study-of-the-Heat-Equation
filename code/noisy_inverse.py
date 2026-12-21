"""M1 recovery with grid mismatch and simulated sensor errors."""
import json
import numpy as np
from scipy.optimize import least_squares
from scan_soil import sim, y, R

truth = np.array([-6.4, -6.9])
def predict(p, n=36, sub=12):
    return sim(10.**p, n=n, sub=sub, obs=y[:72])[0][1:]

fine = predict(truth, 72, 48)
rng = np.random.default_rng(321)
results = []
for sigma in [0., .2]:
    estimates = []
    for trial in range(10 if sigma else 1):
        target = fine + rng.normal(0, sigma, fine.shape)
        fit = least_squares(lambda p: (predict(p)-target).ravel(),
                            [-6.2,-7.1], bounds=(-8.,-5.), method='trf',
                            ftol=1e-9, xtol=1e-9, gtol=1e-9, max_nfev=60)
        if not fit.success:
            raise RuntimeError(fit.message)
        estimates.append(fit.x)
    errors = 100*abs(10.**(np.array(estimates)-truth)-1)
    results.append(dict(sigma_C=sigma, estimates_log10=np.array(estimates).tolist(),
                        median_pct=np.median(errors,0).tolist(), max_pct=errors.max(0).tolist()))
    print(results[-1]['median_pct'], results[-1]['max_pct'])
(R/'results/noisy_inverse.json').write_text(json.dumps(results,indent=2))
