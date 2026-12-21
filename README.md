# Team K | Heat equation and Circleville soil temperature

Run from the directory containing main.tex. The data are included. No download is required.
The validation run used Linux, Python 3.12.16, NumPy 2.3.5, SciPy 1.17.0,
Matplotlib 3.10.8, pandas 2.2.3 and one OpenBLAS thread on AMD EPYC 9V45. Table 15 retains the original 9V74 timings.

## Install dependencies
    python -m pip install -r requirements.txt

## Run regression tests only
    python code/test_heat.py

## Rebuild the numerical evidence
    python code/run_all.py

The full driver starts with the tests, runs code/run_core.py, then runs the
inverse and soil extensions through M3. It regenerates the figures and results.
The BE spatial test alone takes four million steps. Allow several minutes.
Run in a working copy. The driver replaces generated files and updates the
embedded core tables in main.tex through code/sync_tables.py. Check the
timing environment in Sections 4 and 7 when replacing the archived timings.

## Check the run
    python code/check_outputs.py

This checks the cost data against the exact discrete sine-mode update,
the FTCS sweep fields and the presence of each figure used in main.tex.
Compare the remaining diagnostics against the reproduction card in Section 7.
Timing varies by host. Node-steps are a work proxy. In results/results.csv,
stability-sweep rows store final maximum absolute amplitude in maximum.
For cost rows, L2 and Linf denote distinct error norms.

## Compile the report
    pdflatex -halt-on-error main.tex
    pdflatex -halt-on-error main.tex

Use a full TeX Live installation with algorithm and algorithmic, or select
main.tex as the main document in Overleaf. Keep the directory structure.
The SCAN provenance notes are in docs/SCAN_DATA.md. The M3 outputs are in
code/soil_surface_results/. The other plots and tables are in figures/ and
results/. No personal signatures or human review decisions are generated.
