# CHANGE <id>: <short title>

Copy this file to `CHANGES/<id>.md` (ids in order: `R001`, `R002`, ...). One rule per change, one change per commit.

| field | value |
|---|---|
| id | R0xx |
| commit | `<short hash of the commit that implements the rule>` (base: `<short hash of its parent>`) |
| spec clause | SPEC_PROTOCOL v1.10 section `<A.n.m>` (one clause; quote no spec text here) |
| old rule | one or two sentences: what the reference code does now (file:function) |
| new rule | one or two sentences: what it does after this change |
| reason | why the rule should change (archaeological or modelling argument) |
| citation | author year, page (the source of the new rule), or `ASSUMPTION` with a one-line reason |
| config keys | keys added or changed (default = old rule? yes / no) |
| code report | [`CHANGES/<id>_code.md`](<id>_code.md) (`python -B tools/compare/code_report.py <base> <commit>`) |
| results report | [`CHANGES/<id>_results.md`](<id>_results.md) (`python -B tools/compare/results_report.py BEFORE AFTER`) |
| runs compared | scenario `<--alliance NAME>`, config `<file>`, seeds `<a-b>`, sites `<all / subset name>` |
| verdict | (filled after review: accepted / revise / rejected, with one line why) |

## Expected effect (written before the run)

Which outputs should move, in which direction and roughly how much; which must not move.

## Observed effect (from the results report)

What moved, by how much (island man-hours, island years, per-site counts); agreement with the expectation.

## Notes

Side effects, call sites touched outside the target clause, open questions for the reviewer.
