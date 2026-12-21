"""Regenerate every numerical result and figure referenced by main.tex.

Run from the project root with: python code/run_all.py
The scripts are deliberately executed in dependency order because later M2
checks consume the fitted parameters written by soil_M2_smooth.py.
"""
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = (
    "test_heat.py",
    "run_core.py",
    "inverse_audit.py",
    "noisy_inverse.py",
    "M2_baseline_M0.py",
    "soil_M2_smooth.py",
    "M2_conductivity_ablation.py",
    "M2_separate_refinement.py",
    "soil_bounded_material.py",
    "scan_extended.py",
    "soil_surface_experiment.py",
)


def main():
    for name in SCRIPTS:
        command = [sys.executable, str(ROOT / "code" / name)]
        print("\n===", " ".join(command), "===", flush=True)
        subprocess.run(command, cwd=ROOT, check=True)
    print("\nAll report tests, tables and figures regenerated successfully.")


if __name__ == "__main__":
    main()
