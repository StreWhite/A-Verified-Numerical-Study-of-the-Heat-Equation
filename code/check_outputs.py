"""Independent cost oracle and report asset checks. Run after run_all.py."""
import csv
import math
import re
from pathlib import Path

root = Path(__file__).resolve().parents[1]
tex = (root / "main.tex").read_text(encoding="utf-8")
assets = re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", tex)
if not assets:
    raise ValueError("No report figures found")
for asset in assets:
    if not any(p.is_file() and p.stat().st_size for p in
               (root / asset, root / "figures" / asset)):
        raise FileNotFoundError(asset)
with (root / "results/results.csv").open(newline="") as stream:
    rows = list(csv.DictReader(stream))
cost = [row for row in rows if row["test"] == "cost"]
if sorted(row["method"] for row in cost) != ["BE", "CN", "FTCS"]:
    raise ValueError("Incomplete cost comparison")
for row in cost:
    n, steps = int(row["n"]), int(row["steps"])
    h, dt, T = 1 / (n + 1), float(row["dt"]), float(row["T"])
    z = -4 * dt * (math.sin(math.pi * h / 2) / h)**2
    theta = {"FTCS": 0, "BE": 1, "CN": 0.5}[row["method"]]
    g = (1 + (1 - theta) * z) / (1 - theta * z)
    amplitude = abs(g**steps - math.exp(-math.pi**2 * T))
    for key, expected in (("L2", amplitude / math.sqrt(2)),
                          ("Linf", amplitude * math.sin(math.pi * ((n+1)//2) * h))):
        if not math.isclose(float(row[key]), expected, abs_tol=1e-10, rel_tol=1e-7):
            raise ValueError((row["method"], key, expected, row[key]))
    print(row["method"], row["L2"], row["Linf"])
sweep = [row for row in rows if row["test"] == "stability-sweep"]
if not sweep or any(row["L2"] or row["Linf"] or not math.isfinite(float(row["maximum"]))
                    for row in sweep):
    raise ValueError("Invalid sweep fields")
print("PASS", len(assets), "figures,", len(sweep), "sweep rows and 6 cost norms")
