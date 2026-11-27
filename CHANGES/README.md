# Rule changes

One file per rule change, `CHANGES/<id>.md`, from [TEMPLATE.md](TEMPLATE.md), with its two reports next to it:

| id | title | spec clause | commit | code report | results report | verdict |
|---|---|---|---|---|---|---|
| (none yet) | | | | | | |

## Workflow per change

1. Start from the current head of `zeynep-rules`; note its hash as `BASE`.
2. Implement **one** rule in the code (`code/`), with any new config key defaulting to the old rule where possible.
   Do not edit comments or unrelated lines in the same commit (they show up in the code report).
3. Commit with the message `R0xx: <short title> (spec <clause>)`; note the hash as `HEAD`.
4. Code report:
   `python -B tools/compare/code_report.py BASE HEAD -o CHANGES/R0xx_code.md`, then fill its last table
   ("spec clause implemented").
5. Results report: run the same scenario, configuration, sites and seeds with `BASE` and with `HEAD` into two
   folders (each with `--out` and `--parts-dir` inside it, `--fresh`), then
   `python -B tools/compare/results_report.py BEFORE AFTER -o CHANGES/R0xx_results.md`.
   Before the first change, run BASE against itself once (two folders, same command): the report must say every
   file is identical, otherwise the run is not reproducible on your machine and later comparisons mean nothing.
6. Fill `CHANGES/R0xx.md` (template) and add a row to the table above; commit the three files (reports and entry)
   in a second commit `R0xx: reports`.
7. The verdict is filled after review.

Only the markdown reports are committed; the run folders stay outside the repository (`.gitignore`).
