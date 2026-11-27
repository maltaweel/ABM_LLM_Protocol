#!/usr/bin/env python3
"""RESULTS report of one rule change: the outputs of two runs with the same seeds, before vs after, in markdown.

Usage:
    python -B tools/compare/results_report.py BEFORE_DIR AFTER_DIR [-o CHANGES/<id>_results.md]
                                              [--atol 0] [--rtol 0] [--top 10]

BEFORE_DIR / AFTER_DIR: the `--out` folder of a model run (or its parent), or the `--parts-dir` folder, or both
under one folder. Files are paired by their path relative to each folder; a 12-hex run-signature folder
(`<parts-dir>/alliance_<name>/<signature>/`) is matched as `<sig>`, since a code change may change the signature.

Formats read (from the model's writers: report_alliance.write_scenario, report.write_outputs, alliance.run,
model.py part files):
  nuraghe_manhours_runs.csv.gz   one row per (seed, UID); values printed with 4 decimals   key: seed, UID
  island_by_seed.csv             one row per seed (island sums)                              key: seed
  nuraghe_manhours_summary.csv   one row per UID (mean / min / max over seeds)               key: UID
  specialisation.csv             one row per site                                            key: gid / UID
  strategy_by_season.csv         one row per 25-season bin                                   key: season_from
  stats.json                     scalar summary of the scenario                              key: name
  seed_NNNN.<table>.csv.gz       alliance part files at full precision (sites, pairs, spec, strategy, handoffs,
                                 tracks, helplog, allied)                                    key: seed + gid (or a, b)
  seed_NNNN.rankRRRofNNN.csv     baseline / cooperation / literature part files              key: UID (+ seed)
  any other *.csv / *.csv.gz     keyed by the first of seed / UID / gid / a, b / season that makes rows unique,
                                 else compared row by row
A cell "moved" when |after - before| > atol + rtol * |before| (default: any difference). Non-numeric columns are
compared as strings. Python standard library + pandas.
"""
import argparse
import gzip
import json
import math
import os
import re
import sys

import pandas as pd

SIG = re.compile(r"^[0-9a-f]{12}$")
KEY_CANDIDATES = [["seed", "UID"], ["seed", "gid"], ["seed", "a", "b"], ["seed", "season"], ["UID"], ["gid"],
                  ["seed"], ["a", "b"], ["season_from"], ["season"]]
SITE_COLS = ("UID", "gid")


def norm(rel):
    return "/".join("<sig>" if SIG.match(p) else p for p in rel.split(os.sep))


def collect(root):
    out = {}
    for dp, dn, fn in os.walk(root, followlinks=True):
        dn[:] = sorted(d for d in dn if d not in ("__pycache__", ".git"))
        for f in sorted(fn):
            if f.endswith((".csv", ".csv.gz", ".json")):
                p = os.path.join(dp, f)
                k = norm(os.path.relpath(p, root))
                if k in out:
                    k = os.path.relpath(p, root)          # two signatures side by side: keep them apart
                out[k] = p
    return out


def seed_from_name(path):
    m = re.match(r"seed_(\d{4})\.", os.path.basename(path))
    return int(m.group(1)) if m else None


def read_csv(path):
    df = pd.read_csv(path, low_memory=False)
    s = seed_from_name(path)
    if s is not None and "seed" not in df.columns:
        df.insert(0, "seed", s)
    if df.columns[0].startswith("Unnamed"):
        df = df.rename(columns={df.columns[0]: "row"})
    return df


def pick_key(b, a):
    for k in KEY_CANDIDATES:
        if all(c in b.columns and c in a.columns for c in k) and not b.duplicated(k).any() \
                and not a.duplicated(k).any():
            return k
    return None


def fmt(x, nd=6):
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "-"
    if isinstance(x, (int,)) or (isinstance(x, float) and x.is_integer() and abs(x) < 1e15):
        return f"{int(x):,}"
    ax = abs(x)
    return f"{x:.{nd}g}" if ax < 1e-3 or ax >= 1e15 else f"{x:,.{min(nd, 4)}f}"


def compare_tables(b, a, atol, rtol, top):
    """Returns (summary dict, markdown lines)."""
    md = []
    key = pick_key(b, a)
    if key:
        b2, a2 = b.set_index(key), a.set_index(key)
        only_b = b2.index.difference(a2.index)
        only_a = a2.index.difference(b2.index)
        common = b2.index.intersection(a2.index)
        b2, a2 = b2.loc[common], a2.loc[common]
        keytxt = ", ".join(key)
    else:
        n = min(len(b), len(a))
        only_b, only_a = range(n, len(b)), range(n, len(a))
        b2, a2 = b.iloc[:n].reset_index(drop=True), a.iloc[:n].reset_index(drop=True)
        b2.index.name = a2.index.name = "row"
        keytxt = "row order (no unique key)"
    cols_b, cols_a = list(b2.columns), list(a2.columns)
    common_cols = [c for c in cols_b if c in cols_a]
    gone, new = [c for c in cols_b if c not in cols_a], [c for c in cols_a if c not in cols_b]
    rows, moved_mask = [], pd.Series(False, index=b2.index)
    for c in common_cols:
        x, y = b2[c], a2[c]
        if pd.api.types.is_numeric_dtype(x) and pd.api.types.is_numeric_dtype(y):
            xf, yf = x.astype(float), y.astype(float)
            d = yf - xf
            both_nan = xf.isna() & yf.isna()
            mv = ((d.abs() > atol + rtol * xf.abs()) | (xf.isna() != yf.isna())) & ~both_nan
            mv = mv.fillna(False)
            if mv.any():
                dm = d[mv]
                rel = (dm / xf[mv].abs().where(xf[mv] != 0)).abs()
                sb, sa = float(xf.sum()), float(yf.sum())
                rows.append(dict(col=c, n=int(mv.sum()), max_abs=float(dm.abs().max()),
                                 max_rel=float(rel.max()) if rel.notna().any() else float("nan"),
                                 mean_d=float(dm.mean()), sum_b=sb, sum_a=sa,
                                 sum_rel=(sa - sb) / abs(sb) if sb else float("nan"), numeric=True))
        else:
            mv = (x.astype(str) != y.astype(str))
            if mv.any():
                rows.append(dict(col=c, n=int(mv.sum()), numeric=False))
        moved_mask |= mv
    n_rows = len(b2)
    n_moved = int(moved_mask.sum())
    site_col = next((c for c in SITE_COLS if c in (key or []) or c in b2.columns), None)
    n_sites = n_sites_moved = None
    if site_col:
        sites = (b2.index.get_level_values(site_col) if site_col in (key or []) else b2[site_col])
        sites = pd.Series(sites, index=b2.index)
        n_sites, n_sites_moved = int(sites.nunique()), int(sites[moved_mask].nunique())
    seeds_tot = seeds_same = None
    if "seed" in (key or []):
        sd = pd.Series(b2.index.get_level_values("seed"), index=b2.index)
        lone = set()                                      # seeds with rows on one side only are not identical
        for ix in (only_b, only_a):
            if len(ix):
                lone |= set(ix.get_level_values("seed"))
        all_seeds = set(sd) | lone
        seeds_tot = len(all_seeds)
        seeds_same = seeds_tot - len(set(sd[moved_mask]) | lone)
    identical = (n_moved == 0 and not len(only_b) and not len(only_a) and not gone and not new)
    md += [f"- key: {keytxt}; rows compared {n_rows:,}; rows only before {len(only_b):,}, only after {len(only_a):,}"]
    if gone or new:
        md += [f"- columns only before: {gone or '-'}; only after: {new or '-'}"]
    md += [f"- rows with any moved cell: {n_moved:,} of {n_rows:,}" +
           (f"; {site_col} moved: {n_sites_moved:,} of {n_sites:,}" if site_col else "") +
           (f"; seeds identical: {seeds_same} of {seeds_tot}" if seeds_tot else "")]
    if rows:
        md += ["", "| column | cells moved | max abs diff | max rel diff | mean diff (moved) | sum before | sum after "
               "| sum rel diff |", "|---|---|---|---|---|---|---|---|"]
        for r in rows:
            if r["numeric"]:
                md += [f"| {r['col']} | {r['n']:,} | {fmt(r['max_abs'])} | {fmt(r['max_rel'])} | {fmt(r['mean_d'])} "
                       f"| {fmt(r['sum_b'])} | {fmt(r['sum_a'])} | {fmt(r['sum_rel'])} |"]
            else:
                md += [f"| {r['col']} (text) | {r['n']:,} | - | - | - | - | - | - |"]
        # largest moves of the first headline-like column
        lead = next((r for r in rows if r["numeric"] and r["col"] in ("mh_total", "island_mh", "mh_mean")),
                    next((r for r in rows if r["numeric"]), None))
        if lead and top > 0:
            c = lead["col"]
            d = (a2[c].astype(float) - b2[c].astype(float))
            idx = d.abs().sort_values(ascending=False).index[:top]
            md += ["", f"Largest moves of `{c}` (top {min(top, len(idx))}):", "",
                   f"| {b2.index.name or ', '.join(key or ['row'])} | before | after | diff | rel diff |",
                   "|---|---|---|---|---|"]
            for i in idx:
                if d[i] == 0 or pd.isna(d[i]):
                    continue
                bv = float(b2.at[i, c])
                md += [f"| {i if not isinstance(i, tuple) else ', '.join(map(str, i))} | {fmt(bv)} | "
                       f"{fmt(float(a2.at[i, c]))} | {fmt(float(d[i]))} | {fmt(float(d[i]) / abs(bv)) if bv else '-'} |"]
    # per-seed island view for per-site tables
    if "seed" in (key or []) and "mh_total" in common_cols and site_col:
        sb = b2.groupby(level="seed").mh_total.sum()
        sa = a2.groupby(level="seed").mh_total.sum()
        md += ["", "Per seed, sum of `mh_total` over the sites compared:", "",
               "| seed | before | after | diff | rel diff |", "|---|---|---|---|---|"]
        for s in sb.index:
            md += [f"| {s} | {fmt(float(sb[s]))} | {fmt(float(sa[s]))} | {fmt(float(sa[s] - sb[s]))} | "
                   f"{fmt(float((sa[s] - sb[s]) / abs(sb[s])) if sb[s] else float('nan'))} |"]
    summ = dict(identical=identical, rows=n_rows, moved=n_moved, only=(len(only_b), len(only_a)), sites=n_sites, sites_moved=n_sites_moved,
                seeds=seeds_tot, seeds_same=seeds_same, cols=len(rows))
    return summ, md


def flat_json(path):
    with (gzip.open(path, "rt") if path.endswith(".gz") else open(path)) as fh:
        d = json.load(fh)
    out = {}

    def rec(x, p):
        if isinstance(x, dict):
            for k, v in x.items():
                rec(v, f"{p}.{k}" if p else str(k))
        elif isinstance(x, list):
            out[p] = json.dumps(x, sort_keys=True)
        else:
            out[p] = x
    rec(d, "")
    return out


def compare_json(pb, pa, atol, rtol):
    b, a = flat_json(pb), flat_json(pa)
    md, moved = [], 0
    rows = []
    for k in sorted(set(b) | set(a)):
        x, y = b.get(k), a.get(k)
        if isinstance(x, (int, float)) and isinstance(y, (int, float)) and not isinstance(x, bool):
            if (math.isnan(x) and math.isnan(y)) or abs(y - x) <= atol + rtol * abs(x):
                continue
            rows.append(f"| {k} | {fmt(float(x))} | {fmt(float(y))} | {fmt(float(y - x))} | "
                        f"{fmt((y - x) / abs(x)) if x else '-'} |")
        elif x != y:
            rows.append(f"| {k} | {str(x)[:40]} | {str(y)[:40]} | - | - |")
    moved = len(rows)
    md += [f"- keys {len(set(b) | set(a))}; moved {moved}"]
    if rows:
        md += ["", "| key | before | after | diff | rel diff |", "|---|---|---|---|---|"] + rows
    return dict(identical=moved == 0, rows=len(set(b) | set(a)), moved=moved, sites=None, sites_moved=None,
                seeds=None, seeds_same=None, cols=moved), md


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("before")
    ap.add_argument("after")
    ap.add_argument("-o", "--out")
    ap.add_argument("--atol", type=float, default=0.0)
    ap.add_argument("--rtol", type=float, default=0.0)
    ap.add_argument("--top", type=int, default=10, help="largest moves listed per table (0 = none)")
    a = ap.parse_args()
    fb, fa = collect(a.before), collect(a.after)
    both = [k for k in fb if k in fa]
    md = [f"# Results report: `{os.path.basename(os.path.normpath(a.before))}` (before) vs "
          f"`{os.path.basename(os.path.normpath(a.after))}` (after)", "",
          f"Tolerance: a value moved when |after - before| > {a.atol:g} + {a.rtol:g} x |before|. "
          f"Files paired by relative path (run-signature folders as `<sig>`).", ""]
    if not both:
        sys.exit("no output file in common (see --help for the formats read)")
    only = [("before", k) for k in fb if k not in fa] + [("after", k) for k in fa if k not in fb]
    sections, summary = [], []
    for k in both:
        try:
            if k.endswith(".json"):
                s, body = compare_json(fb[k], fa[k], a.atol, a.rtol)
            else:
                s, body = compare_tables(read_csv(fb[k]), read_csv(fa[k]), a.atol, a.rtol, a.top)
        except Exception as e:                          # keep going: one unreadable file must not hide the rest
            s, body = dict(identical=None, rows=None, moved=None, sites=None, sites_moved=None, seeds=None,
                           seeds_same=None, cols=None), [f"- not compared: {type(e).__name__}: {e}"]
        summary.append((k, s))
        sections += [f"### `{k}`", ""] + body + [""]
    n_id = sum(1 for _, s in summary if s["identical"])
    md += ["## Summary", "",
           f"{len(both)} files compared: **{n_id} identical**, {len(both) - n_id} differ."
           + (f" Files in one run only: {len(only)} (listed at the end)." if only else ""), "",
           "| file | identical | rows (or keys) | rows moved | rows only before / after | sites moved | seeds identical "
           "| columns moved |",
           "|---|---|---|---|---|---|---|---|"]
    for k, s in summary:
        idt = {True: "yes", False: "**no**", None: "?"}[s["identical"]]
        ob = s.get("only")
        md += [f"| `{k}` | {idt} | {fmt(s['rows'])} | {fmt(s['moved'])} | {f'{ob[0]} / {ob[1]}' if ob else '-'} | "
               f"{(fmt(s['sites_moved']) + ' / ' + fmt(s['sites'])) if s['sites'] is not None else '-'} | "
               f"{(str(s['seeds_same']) + ' / ' + str(s['seeds'])) if s['seeds'] else '-'} | {fmt(s['cols'])} |"]
    md += ["", "## Per file", ""] + sections
    if only:
        md += ["## Files in one run only", ""] + [f"- {w}: `{k}`" for w, k in only] + [""]
    md += ["## Reading (to be filled by the author)", "", "- what moved and why (link to the rule change):",
           "- expected direction and size vs observed:", "- anything that moved but should not have:", ""]
    text = "\n".join(md) + "\n"
    if a.out:
        with open(a.out, "w", encoding="utf-8") as fh:
            fh.write(text)
        print(f"wrote {a.out}")
    else:
        sys.stdout.write(text)


if __name__ == "__main__":
    main()
