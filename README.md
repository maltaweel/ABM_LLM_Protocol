# Rule changes to a specification-defined agent-based model (working branch `zeynep-rules`)

**Purpose.** This branch is a working space to test changes to the rules of an agent-based model whose behaviour
is fixed by a written specification. It starts from the reference code of the model; each rule change is
implemented here as one commit, and for each change two reports are kept:

- a **code report**: the diff, the specification clause it implements, the functions it changes and their call
  sites (`tools/compare/code_report.py`);
- a **results report**: the outputs of the same scenario and seeds before and after the change, what moves and by
  how much (`tools/compare/results_report.py`).

The model simulates the construction of the nuraghi of Bronze Age Sardinia (quarrying, dressing, hauling and lifting
the stone, cooperation between communities). The specification (version 1.10, frozen) is not part of this
repository; it is available to collaborators on request. Only code, rule changes and their reports are kept here.

## Contents

```
code/            the reference code of the model (Python, repast4py + MPI) and its tools and tests
  model.py         entry point; alliance.py the community / alliance model; METHODS.md its methods
config/          config_full_audited.yaml: the configuration of the reference runs
data/            README.md (input schema and sources), derived/README.md (derived inputs), lithology lookup table;
                 no data is committed
tools_extra/     builders of the public input layers (DEM, lithology, rivers, slope)
tools/compare/   code_report.py and results_report.py (the two reports of every change)
CHANGES/         one entry per rule change (README.md: the workflow; TEMPLATE.md)
PROVENANCE.md    where the reference code comes from and how it differs from its public release
CODE_SHA256SUMS  SHA-256 of every file of code/ in this branch's first commit
```

## The reference code

`code/` and `config/config_full_audited.yaml` are the code and configuration of the public release of the model
(the public model release; link after acceptance), with comments and documentation edited for anonymity and one
analysis script left out; no rule differs, and with the same inputs the outputs are identical to those of the
release (details and the check in [PROVENANCE.md](PROVENANCE.md)). The model runs on repast4py (Collier, N. and
Ozik, J. 2022. Distributed agent-based simulation with Repast4Py. *Proceedings of the 2022 Winter Simulation
Conference (WSC)*. doi:[10.1109/WSC57314.2022.10015389](https://doi.org/10.1109/WSC57314.2022.10015389)) and MPI.

## How to run the model

From the release's instructions.

**Requirements.** Linux or macOS (Windows: WSL2), Python 3.12 or later for byte-identical reproduction (from 3.12
the built-in float `sum()` uses compensated summation; tested 3.13.5; on 3.10-3.11 results agree except for last
digits). MPI with compiler wrappers (OpenMPI or MPICH; Ubuntu / Debian: `sudo apt-get install -y openmpi-bin
libopenmpi-dev`; macOS: `brew install open-mpi`). Then:

```
CC=mpicc CXX=mpicxx python -m pip install -r code/requirements.txt
```

(repast4py >= 1.1.6, mpi4py >= 3.1, numpy, numba, pandas, geopandas, pyogrio, rasterio, pyyaml, scipy, matplotlib,
networkx; `torch` is not needed by the model.)

**Inputs.** See [data/README.md](data/README.md): the site inventory and per-site building stone come from the public
release's `data/` folder; the public layers (lithology, DEM, soils, rivers) are downloaded and the derived inputs
(haul tables, k-best quarry routes, sea tables, ...) rebuilt as in [data/derived/README.md](data/derived/README.md)
(about 30-45 min, peak about 2.5 GB), or taken from the results package of the release. Copy
`config/config_full_audited.yaml` to a local file (e.g. `config/local.yaml`, ignored by git) and set `data_dir`
(absolute path), `paths.cache_dir` and `paths.output_dir`.

**One scenario.** From `code/`:

```
cd code
mpirun -n 6 python model.py ../config/local.yaml --seeds 1-100 --no-shapefile \
       --alliance MOST_REALISTIC_AUDITED_LIT_P10
```

`MOST_REALISTIC_AUDITED_LIT_P10` is the headline scenario (6 ranks; about 6 min and up to about 8 GB for 100 seeds
of the whole island). Other families: `--scenario NAME` (cooperation), `--lit NAME` (literature), `--alliance NAME`
(alliances and their variants), `--pre NAME` (pre-existing networks); no flag = baseline. `--sites UID1,UID2,...`
runs a subset of sites (a small region runs one seed in seconds on one rank, under 1 GB). `--out DIR` sets the
output folder, `--parts-dir DIR` the folder of the per-seed part files, `--fresh` ignores part files already on
disk. Runs are otherwise resumable: finished seeds are kept as part files under `cache_dir/runs/<signature>/` (the
signature hashes every parameter, the code version and the site list). Field meanings and rules:
[code/METHODS.md](code/METHODS.md).

**Tests.** `cd code && NURAGHE_TEST_CONFIG=/path/to/local.yaml python -m pytest -q tests/` (unit tests: fake models,
no simulation); `tests/verify_*.py` check whole runs (commands in their docstrings).

## How to propose a rule change

1. **One rule per commit**, on this branch, starting from the current head (`BASE`). Keep the change minimal: no
   unrelated edits, new config keys default to the old rule where possible.
2. **A CHANGES entry**: `CHANGES/<id>.md` from [CHANGES/TEMPLATE.md](CHANGES/TEMPLATE.md) (id, spec clause, old
   rule, new rule, reason, citation, links to the two reports, verdict after review).
3. **Both reports**, committed next to the entry:
   ```
   python -B tools/compare/code_report.py BASE HEAD -o CHANGES/<id>_code.md
   python -B tools/compare/results_report.py BEFORE_DIR AFTER_DIR -o CHANGES/<id>_results.md
   ```
   BEFORE_DIR and AFTER_DIR are two runs of the same scenario, configuration, sites and seeds, with the code at
   `BASE` and at `HEAD` (each run with `--out BEFORE_DIR/out --parts-dir BEFORE_DIR/parts --fresh`, and the same
   for AFTER_DIR). The full workflow is in [CHANGES/README.md](CHANGES/README.md). Run outputs are never committed.

Use `python -B` (or `PYTHONDONTWRITEBYTECODE=1`) so that no `__pycache__` is written into the tree.

## Licence

The code of the public release is under the MIT License (`LICENSE`, kept unchanged from the release). The
repository as a whole is released under CC BY 4.0 by its owner; see the main branch.
