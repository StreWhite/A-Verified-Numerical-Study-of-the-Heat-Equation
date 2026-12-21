"""Separate spatial and temporal sensitivity checks for the frozen M2 fit.

This script does not recalibrate M2.  It reads the archived fitted parameters,
reruns the same field-input problem, and changes one numerical resolution at a
time.  The reported differences are sensitivity checks, not rigorous error
bounds or independent field validation.
"""
from pathlib import Path
import json
import sys

import numpy as np
from scipy.linalg import solve_banded

P = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(P / "code"))
import soil_surface_experiment as source

obs = source.temp[:, :4]
moisture = source.data[:, 7:11] / 100
depth = source.depth[1:]


def simulate(log_params, n=36, substeps_per_hour=6, count=144):
    z = np.linspace(0.0508, 0.508, n + 1)
    h = z[1] - z[0]
    dt = 3600 / substeps_per_hour
    theta = np.array([np.interp(z, depth, row) for row in moisture])
    u = np.interp(z, depth, obs[0])[1:-1]
    out = np.empty((count, 2))
    out[0] = obs[0, 1:3]

    for hour in range(count - 1):
        for j in range(substeps_per_hour):
            w = (j + 0.5) / substeps_per_hour
            th = (1 - w) * theta[hour] + w * theta[hour + 1]
            capacity = 1.3e6 + 4.18e6 * th
            conductivity = (
                np.exp(np.interp(z, [0.0508, 0.2032, 0.508], log_params[:3]))
                + np.exp(log_params[3]) * np.clip(th / 0.45, 0, 1)
            )
            face = 2 * conductivity[:-1] * conductivity[1:] / (
                conductivity[:-1] + conductivity[1:]
            )
            left = face[:-1] / (capacity[1:-1] * h * h)
            right = face[1:] / (capacity[1:-1] * h * h)
            diagonal = -left - right
            rhs = u + dt / 2 * (
                diagonal * u
                + np.r_[0, left[1:] * u[:-1]]
                + np.r_[right[:-1] * u[1:], 0]
            )
            boundary = (1 - w) * obs[hour, [0, 3]] + w * obs[hour + 1, [0, 3]]
            rhs[0] += dt * left[0] * boundary[0]
            rhs[-1] += dt * right[-1] * boundary[1]
            banded = np.zeros((3, n - 1))
            banded[0, 1:] = -dt / 2 * right[:-1]
            banded[1] = 1 - dt / 2 * diagonal
            banded[2, :-1] = -dt / 2 * left[1:]
            u = solve_banded((1, 1), banded, rhs, check_finite=False)
        out[hour + 1] = np.interp(
            source.depth[2:4], z, np.r_[obs[hour + 1, 0], u, obs[hour + 1, 3]]
        )
    return out


def main():
    fit = json.loads((P / "results/soil_M2_smooth_metrics.json").read_text())
    params = np.asarray(fit["models"]["M2"]["params_exp"], dtype=float)
    log_params = np.log(params)
    baseline = simulate(log_params, n=36, substeps_per_hour=6)
    spatial = simulate(log_params, n=72, substeps_per_hour=6)
    temporal = simulate(log_params, n=36, substeps_per_hour=12)
    result = {
        "protocol": "Frozen M2 parameters; one numerical resolution changed at a time.",
        "baseline": {"intervals": 36, "substeps_per_hour": 6},
        "space_only": {"intervals": 72, "substeps_per_hour": 6},
        "time_only": {"intervals": 36, "substeps_per_hour": 12},
        "space_only_max_sensor_change_C": float(np.max(np.abs(spatial - baseline))),
        "time_only_max_sensor_change_C": float(np.max(np.abs(temporal - baseline))),
        "interpretation": "Sensitivity differences only; not rigorous error bounds or field validation.",
    }
    (P / "results/M2_separate_refinement.json").write_text(
        json.dumps(result, indent=2) + "\n"
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
