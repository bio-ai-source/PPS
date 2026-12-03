# ppsdesign

Choose when to collect independent cells and how many to collect at each visit when a population's **covariance axis rotates in a fixed two-dimensional plane**. `ppsdesign` evaluates phase-profiled separation (PPS) between rival rotation rates while allowing an unknown starting orientation. A sampling schedule can make two rates exactly indistinguishable, even with unlimited cells.

This toolkit accompanies *Collection timing for resolving rotation rates from destructive single-cell snapshots*. The command-line tool and Python API run on a CPU with NumPy and SciPy. The repository also contains the submitted Source Data, processed observations, simulations and figure code.

## Install and try it

Download and unzip this repository, open a terminal in the directory containing `pyproject.toml`, and use Python 3.10 or newer. For the paper analyses use Python 3.13.2. Create an environment with `python -m venv .venv`. Activate it with `.\.venv\Scripts\Activate.ps1` in PowerShell or `source .venv/bin/activate` on macOS/Linux, then run the following commands.

```sh
python -m pip install .
python -m ppsdesign --version
python -m ppsdesign.examples.quickstart
```

The demo compares collections at 0, 3 and 6 hours with a schedule that moves the middle collection 25 minutes earlier. With anisotropy 0.6, equal spacing aliases rate differences of 60, 120 and 180°/h. At the shifted times, for the **specified 60°/h rival** and equal allocation, the Gaussian closest-pair planning approximation gives **69 cells total (23 per visit)** for 80% exclusion at a 5% test level. The necessary confidence-set bound gives **36 total (12 per visit)**. A particular confidence-set procedure can require more cells. The demo finishes by choosing three visits from an empirical RPE1 pilot. The wheel includes the same demo and both example CSVs. [Demo source](examples/quickstart.py)

## Use your own pilot

1. Export one row per independent pilot cell as `time,x,y`. Use the same time origin, units, two features and feature scaling at every visit. A small synthetic file illustrates the format. If you already have a `time,anisotropy` table, start at step 3.
2. Estimate the per-visit covariance eigengap divided by its trace. The output also records how many pilot cells informed each estimate.

   ```sh
   ppsdesign pilot --input examples/pilot-cells.csv --output pilot-profile.csv
   ```

3. Choose the admissible rate domain, a meaningful rate error, the visit window and a cell budget. The command below considers three visits on a 15-minute lattice over six hours. It ranks schedules for the probability of a rate error of at least 30°/h.

   ```sh
   ppsdesign design --start 0 --stop 6 --step 0.25 --visits 3 --total-cells 300 --anisotropy-table pilot-profile.csv --domain=-90,90 --deg --large-error 30 --objective large-error --top 3
   ```

4. Inspect a candidate and calculate a budget for one rival. `--cells 100` means 100 per visit. `--total-cells 300` is the experiment-wide budget. Replace the example anisotropy with your pilot values in visit order.

   ```sh
   ppsdesign check --times 0,3,6 --anisotropy 0.6 --cells 100 --domain=-90,90 --band 30,180 --deg
   ppsdesign cells --times 0,2.5833333333333335,6 --anisotropy 0.6 --rival 60 --power 0.8 --deg --json
   ```

For targeted rivals, uneven allocations, uncertain pilot profiles, the allocation certificate and the Python API, see the [planning guide](docs/planning.md).

## Reproduce the paper

From the repository root in a Python 3.13.2 environment, install the pinned dependencies and run the checks below. The three supplementary mathematical plots S1–S3 also require XeLaTeX. Omit `--supplement` to generate only the nine main figures.

```sh
python -m pip install -r reproduction/requirements.txt
python -m pip install .
python -m pytest -q
python tools/reproduce.py verify
python tools/reproduce.py figures --supplement --out reproduced
python tools/reproduce.py workbook --out reproduced
```

The figure command produces `Fig1.pdf` through `Fig9.pdf` and `FigS1.pdf` through `FigS25.pdf`. The workbook command regenerates and validates the indexed figure and supplementary data. Both use the compact inputs shipped here. For a reviewer's figure-to-script map, analysis run order, seeds and checks, open the [reproduction guide](reproduction/README.md). For versioned download links, file sizes, integrity checks and raw-data preprocessing, see the [data guide](docs/data.md).

## Citation and reuse

Use the release version when citing the toolkit. The software has an MIT license. Dataset attribution and terms accompany the data sources. [Software citation](CITATION.cff) · [License](LICENSE) · [Data attribution](docs/data.md)
