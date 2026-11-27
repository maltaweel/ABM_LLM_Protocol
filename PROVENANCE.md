# Provenance of the reference code

**Source.** `code/`, `config/config_full_audited.yaml`, `tools_extra/`, `data/lithology_STONE_classes.csv`,
`data/derived/README.md` and `LICENSE` are copied from the public release of the model, repository
the public model release (link and commit after acceptance). `data/README.md` is that release's
`data/README.md` with its sections on the site inventory and the building stone rewritten as a schema only.

**Not copied.** The release's input data (`data/` site and stone files), `notebooks/`, `ODD/`, `param_audit/`,
`sensitivity/`, `outputs/`, `config/scenarios/` and `config/queue.tsv` (the scenario variants and the run queue:
the same configuration with one value changed each), `agent_setup/`, and `code/tools/pattern_checks.py` (a post
hoc check against published site descriptions, not used by the model). Take them from the release if needed.

**Edits against the release** (all in comments, docstrings, documentation, or file and column names; no rule,
parameter value or random draw changed):

| file | edit |
|---|---|
| `code/alliance.py`, `code/run_all.sh`, `code/tests/verify_alliance_identity.py`, `code/tools/alliance_networks.py`, `census.py`, `formation.py`, `fastest_params.py`, `morris_mr.py` | comments / docstrings: names of contributors and of the data provider removed ("a collaborator") |
| `code/METHODS.md`, `code/config.yaml`, `config/config_full_audited.yaml`, `code/tools/stone_rule.py`, `scenario_guide.py`, `wl_calibration.py`, `census_bichrome.py`, `wl_inputs.py`, `data/derived/README.md` | comments / documentation: data provider and institution names replaced by neutral wording ("the site-inventory data", "the 2016 Stonehenge sledge experiment", "straight-line distance"); a site name in a comment replaced by its municipality; one word of the stone-mapping comments ("term") |
| `code/config.yaml`, `config/config_full_audited.yaml` | `paths.sites`: site shapefile name `sites/nuraghe_sites.shp` (the release uses the provider's file name; rename or link the file, or set the key; paths are not part of the run signature) |
| `code/tools/centrality.py` | the same site shapefile name (post hoc tool) |
| `code/preprocess.py` | the diagnostic table `materiale_mapping.csv` (written by `preprocess.py`, read by nothing) has one column renamed (`terms`); haul tables unchanged |
| `code/tests/test_add4_flags.py` | a comment naming the test environment |

Line numbers of every file are unchanged (each edit is within one line), so the line references of the release's
ODD and of `code/METHODS.md` still hold. `CODE_SHA256SUMS` lists the SHA-256 of every file of `code/` as committed
here (it differs from the release's for the edited files).

**Check.** With the inputs of the reference runs, one seed of the headline scenario
(`--alliance MOST_REALISTIC_AUDITED_LIT_P10`) on a regional subset of 1,422 sites gives the same run signature
and part files identical, in all eight per-seed tables (sites, pairs, spec, strategy, handoffs, tracks, helplog,
allied), to those of the code the specification was docked against (`tools/compare/results_report.py`: 8 of 8
files identical).

**The specification's reference code and the release.** The specification was docked against the code of the
model's audited runs. The public release equals it in every rule; it differs in (i) comments and documentation,
(ii) one opt-in switch `alliance.help_only_if_started` (default false = the reference behaviour; with it false or
absent the run signature and outputs are unchanged), (iii) the column name `stone_material` of the building-stone
input read by `preprocess.py` (the input file's own column name in the release), and (iv) three packages added to
`code/requirements.txt` (scipy, matplotlib, networkx) that the tools import.
