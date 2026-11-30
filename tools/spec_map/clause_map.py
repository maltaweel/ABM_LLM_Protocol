#!/usr/bin/env python3
"""Clause dependency map of a SPEC_PROTOCOL markdown file.

Builds a directed graph in which an edge X -> Y means "the text of clause X mentions clause Y"
(X depends on Y: to build X correctly an implementer must also read Y). Ranks the clauses by how
connected they are, and optionally checks the ranking against the deep-dive error ledger.

Parsing (checked on v1.9 and v1.10):
  * a clause starts at a line '### <id> ...', '- **<id>** ...' or '**<id> ...' where <id> is
    C1.n, C2.n, A4.n..A15.n, T6.n or B16.n (an optional trailing letter is kept);
    it ends at the next clause start or the next '## ' heading. An id opening two blocks is merged.
  * the text between a '## N.' heading and its first clause is a pseudo-node 'S<N>' (section intro;
    e.g. section 4's initialisation order). Section 17 has no clauses, so it is the single node S17.
  * sections that only index other clauses are left out of the graph by default: section 0 (how to
    read; 0.5 repeats every clause in the ORDER index), section 3 (glossary of state, which names the
    clause writing each variable) and the annexes (--keep-index puts them back as S0 / S3 / ANNEX).
  * references: every id in the block other than its own; ranges 'A4.3-A4.5' / 'A4.3–A4.5' are
    expanded to every id in between; 'section N' mentions are counted but are not edges.
  * ids mentioned but never defined are listed as unresolved (a free spec-checker result).

Metrics per clause:
  in_deg       distinct clauses that mention it (how many rules lean on this one)
  out_deg      distinct clauses it mentions (how many other rules you must read to build it;
               the deep dive's 'xrefs')
  coupling     in_deg + out_deg
  reach_down   clauses reachable by following edges (everything it transitively depends on)
  reach_up     clauses that can reach it (everything a misreading of it could propagate to)
  betweenness  directed betweenness centrality (how often it is the bridge between two clauses)
  words, tag (ORDER / ANY ORDER, from the clause's own text), tv_ids (TV-* named in it)

Outputs (to --out): clauses.csv, edges.csv, unresolved.csv, graph.graphml, map.png, top.png,
summary.md; with --ledger also validation.md (does the ranking predict the trial errors?).

Usage:
  python -B tools/spec_map/clause_map.py SPEC.md --out DIR [--top 25]
         [--ledger ERROR_LEDGER.tsv --occurrences ERROR_LEDGER_OCCURRENCES.tsv]
Needs networkx, matplotlib (both in code/requirements.txt). No spec text is written to the outputs,
only clause ids and numbers.
"""
import argparse
import csv
import math
import os
import re
from collections import defaultdict

import networkx as nx

ID = r"(?:C[12]|A(?:[4-9]|1[0-5])|T6|B16)\.\d{1,2}[a-z]?"
START = re.compile(rf"^(?:### |- \*\*|\*\*)({ID})\b")
SECTION = re.compile(r"^## (\d{1,2})\.")
ANNEX = re.compile(r"^## Annex")
RANGE = re.compile(rf"\b({ID})\s*[–-]\s*({ID})\b")
SINGLE = re.compile(rf"\b({ID})\b")
SECREF = re.compile(r"\bsections? (\d{1,2})\b")
TV = re.compile(r"\bTV-[A-Z]+-\d+\b")
EXAMPLE = re.compile(r"example|e\.g\.|worked", re.I)

# section groups for colour (fixed order; categorical slots 1-7 of the reference palette)
GROUPS = [
    ("C1-C2 conformance, inputs", lambda s: s in (1, 2)),
    ("A4-A6, T6 init, season, labour", lambda s: s in (4, 5, 6)),
    ("A7-A8 transport, decisions", lambda s: s in (7, 8)),
    ("A9-A12 tower start, cooperation, day loop, finish", lambda s: s in (9, 10, 11, 12)),
    ("A13-A14 site start, outputs", lambda s: s in (13, 14)),
    ("A15 scenario switches", lambda s: s == 15),
    ("B16 engine B, S17 run list", lambda s: s in (16, 17)),
]
COLOURS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2"]
GREY = "#9c9c9c"


def split_id(cid):
    m = re.match(r"([A-Z]\d+)\.(\d+)([a-z]?)$", cid)
    return m.group(1), int(m.group(2)), m.group(3)


def sort_key(cid):
    if cid.startswith("S"):
        return (int(cid[1:]) if cid[1:].isdigit() else 99, -1, "")
    p, n, l = split_id(cid)
    return (int(re.sub(r"\D", "", p)), n, l)


def section_of(cid):
    if cid.startswith("S"):
        return int(cid[1:]) if cid[1:].isdigit() else 99
    p = split_id(cid)[0]
    return 6 if p == "T6" else int(p[1:])


def parse(path, keep_index=False):
    """Return {node_id: text}, in file order. Pseudo-nodes: S<n> section intros."""
    blocks, order = defaultdict(list), []
    cur, section = None, None
    for line in open(path, encoding="utf-8"):
        line = line.rstrip("\n")
        ms, mc = SECTION.match(line), START.match(line)
        if ms or ANNEX.match(line):
            section = int(ms.group(1)) if ms else "ANNEX"
            skip = section in (0, 3, "ANNEX") and not keep_index
            cur = None if skip else (f"S{section}" if ms else "ANNEX")
        elif mc and section not in (0, 3, "ANNEX"):
            cur = mc.group(1)
        if cur is None:
            continue
        if cur not in blocks:
            order.append(cur)
        blocks[cur].append(line)
    return {k: "\n".join(blocks[k]) for k in order}


def refs_in(text):
    """Mentions in a block: {id: count}, ranges expanded."""
    out = defaultdict(int)
    for a, b in RANGE.findall(text):
        pa, na, _ = split_id(a)
        pb, nb, _ = split_id(b)
        if pa == pb and na < nb <= na + 20:
            for n in range(na, nb + 1):
                out[f"{pa}.{n}"] += 1
    text = RANGE.sub(" ", text)
    for x in SINGLE.findall(text):
        out[x] += 1
    return out


def tag_of(text):
    if "ANY ORDER" in text:
        return "ANY ORDER"
    if re.search(r"\*\*ORDER\b|\bORDER\.\*\*|\bORDER\b", text):
        return "ORDER"
    return ""


def build(path, keep_index=False):
    blocks = parse(path, keep_index)
    g = nx.DiGraph()
    unresolved = []
    for cid, txt in blocks.items():
        g.add_node(cid, kind="intro" if cid.startswith("S") or cid == "ANNEX" else "clause",
                   section=section_of(cid) if cid != "ANNEX" else 99,
                   words=len(txt.split()), tag=tag_of(txt),
                   tv_ids=len(set(TV.findall(txt))), example=int(bool(EXAMPLE.search(txt))),
                   section_refs=len(SECREF.findall(txt)))
    for cid, txt in blocks.items():
        for ref, n in refs_in(txt).items():
            if ref == cid:
                continue
            if ref not in blocks:
                unresolved.append((cid, ref, n))
                continue
            g.add_edge(cid, ref, weight=n)
    return g, unresolved


def metrics(g):
    bet = nx.betweenness_centrality(g)
    rows = []
    for n, d in g.nodes(data=True):
        rows.append(dict(
            clause=n, kind=d["kind"], section=d["section"], tag=d["tag"], words=d["words"],
            in_deg=g.in_degree(n), out_deg=g.out_degree(n),
            coupling=g.in_degree(n) + g.out_degree(n),
            mentions_in=sum(w for _, _, w in g.in_edges(n, data="weight")),
            reach_down=len(nx.descendants(g, n)), reach_up=len(nx.ancestors(g, n)),
            betweenness=round(bet[n], 4), tv_ids=d["tv_ids"], example=d["example"],
            section_refs=d["section_refs"]))
    # rank the real clauses only; section-intro pseudo-nodes follow, unranked
    rows.sort(key=lambda r: (r["kind"] != "clause", -r["coupling"], -r["betweenness"], sort_key(r["clause"])))
    for i, r in enumerate(rows, 1):
        r["rank"] = i if r["kind"] == "clause" else ""
    return rows


def write_csv(path, rows, fields=None):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields or list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def group_of(section):
    for i, (_, test) in enumerate(GROUPS):
        if test(section):
            return i
    return None


def draw(g, rows, out, top):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    nodes = sorted(g.nodes, key=sort_key)
    pos = {n: (math.cos(2 * math.pi * i / len(nodes) + math.pi / 2),
               math.sin(2 * math.pi * i / len(nodes) + math.pi / 2)) for i, n in enumerate(nodes)}
    col = {n: (COLOURS[group_of(g.nodes[n]["section"])] if group_of(g.nodes[n]["section"]) is not None
               else GREY) for n in nodes}
    by = {r["clause"]: r for r in rows}
    fig, ax = plt.subplots(figsize=(13, 13))
    nx.draw_networkx_edges(g, pos, ax=ax, edge_color="#bbbbbb", width=0.6, alpha=0.55,
                           arrows=True, arrowsize=6, connectionstyle="arc3,rad=0.15")
    nx.draw_networkx_nodes(g, pos, ax=ax, node_color=[col[n] for n in nodes],
                           node_size=[40 + 35 * by[n]["in_deg"] for n in nodes],
                           edgecolors="white", linewidths=1.5)
    label_set = {r["clause"] for r in rows[:top]}
    for n in nodes:
        x, y = pos[n]
        big = n in label_set
        ax.text(1.09 * x, 1.09 * y, n, fontsize=8.5 if big else 6, color="#222222" if big else "#888888",
                fontweight="bold" if big else "normal", ha="center", va="center")
    handles = [Line2D([], [], marker="o", ls="", markersize=9, markerfacecolor=c, markeredgecolor="white",
                      label=name) for (name, _), c in zip(GROUPS, COLOURS)]
    handles.append(Line2D([], [], marker="o", ls="", markersize=9, markerfacecolor=GREY,
                          markeredgecolor="white", label="section intros (S<n>)"))
    ax.legend(handles=handles, loc="upper center", frameon=False, fontsize=9, ncol=2,
              bbox_to_anchor=(0.5, -0.02))
    ax.set_title("Clause dependency map: arrow X → Y means clause X mentions clause Y\n"
                 f"node size = clauses that mention it (in-degree); bold labels = top {top} by coupling",
                 fontsize=11, loc="left", color="#222222")
    ax.set_axis_off()
    ax.set_aspect("equal")
    fig.savefig(os.path.join(out, "map.png"), dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    # top-N bars: in-degree and out-degree side by side (same unit: number of clauses)
    sel = [r for r in rows if r["kind"] == "clause"][:top][::-1]
    fig, ax = plt.subplots(figsize=(8, 0.32 * len(sel) + 1.2))
    y = range(len(sel))
    ax.barh([i + 0.2 for i in y], [r["in_deg"] for r in sel], height=0.38, color=COLOURS[0],
            label="in-degree: clauses that mention it")
    ax.barh([i - 0.2 for i in y], [r["out_deg"] for r in sel], height=0.38, color=COLOURS[1],
            label="out-degree: clauses it mentions")
    ax.set_yticks(list(y))
    ax.set_yticklabels([f"{r['clause']}  {'[ORDER]' if r['tag'] == 'ORDER' else ''}" for r in sel],
                       fontsize=8)
    ax.set_xlabel("number of clauses")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(axis="x", color="#e5e5e5")
    ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    ax.set_title(f"Top {len(sel)} clauses by coupling (in + out)", loc="left", fontsize=11)
    fig.savefig(os.path.join(out, "top.png"), dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)


# ---------- validation against the deep-dive error ledger ----------

def rankdata(xs):
    order = sorted(range(len(xs)), key=lambda i: xs[i])
    r = [0.0] * len(xs)
    i = 0
    while i < len(xs):
        j = i
        while j + 1 < len(xs) and xs[order[j + 1]] == xs[order[i]]:
            j += 1
        for k in range(i, j + 1):
            r[order[k]] = (i + j) / 2 + 1
        i = j + 1
    return r


def pearson(a, b):
    n = len(a)
    ma, mb = sum(a) / n, sum(b) / n
    sa = math.sqrt(sum((x - ma) ** 2 for x in a))
    sb = math.sqrt(sum((x - mb) ** 2 for x in b))
    return sum((x - ma) * (y - mb) for x, y in zip(a, b)) / (sa * sb) if sa and sb else float("nan")


def spearman(a, b):
    return pearson(rankdata(a), rankdata(b))


def partial_spearman(a, b, c):
    """Rank correlation of a and b with c (e.g. clause length) held fixed."""
    rab, rac, rbc = spearman(a, b), spearman(a, c), spearman(b, c)
    d = math.sqrt((1 - rac ** 2) * (1 - rbc ** 2))
    return (rab - rac * rbc) / d if d else float("nan")


def validate(rows, ledger, occ, out, spec_name):
    smokes = defaultdict(set)      # clause -> smokes in which an arm error touched it
    items = defaultdict(set)       # clause -> distinct arm errors (E-ids)
    arm = set()
    with open(ledger) as f:
        for r in csv.DictReader(f, delimiter="\t"):
            if r["kind"] == "arm item":
                arm.add(r["id"])
                for c in r["clauses"].split(","):
                    items[c.strip()].add(r["id"])
    with open(occ) as f:
        for r in csv.DictReader(f, delimiter="\t"):
            if r["id"] in arm:
                for c in r["clauses"].split(","):
                    smokes[c.strip()].add(r["smoke"])
    # same scope as the deep dive's clause-smoke analysis: engine A, T6, C2 (not C1, not engine B)
    scope = [r for r in rows if r["kind"] == "clause" and (r["section"] in range(4, 16) or
                                                            r["clause"].startswith("C2"))]
    for r in scope:
        r["err_items"] = len(items.get(r["clause"], ()))
        r["err_smokes"] = len(smokes.get(r["clause"], ()))
    y = [r["err_smokes"] for r in scope]
    words = [r["words"] for r in scope]
    L = [f"# Does the dependency map predict where the arms went wrong? ({spec_name})", "",
         f"Clauses in scope: {len(scope)} (engine A sections 4-15 incl. T6, and C2; as the deep dive's 4.3). "
         f"Outcome: number of smokes (T02S-T08S) in which an arm error touched the clause "
         f"(ERROR_LEDGER, kind 'arm item', {len(arm)} items). Touched at least once: "
         f"{sum(1 for v in y if v)} clauses.", "",
         "Spearman rank correlation with the outcome; the last column holds clause length (words) fixed, "
         "because long clauses both cite more and give more room for error.", "",
         "| metric | Spearman ρ | ρ with words held fixed |", "|---|---|---|"]
    for m in ["in_deg", "out_deg", "coupling", "reach_down", "reach_up", "betweenness", "words"]:
        x = [r[m] for r in scope]
        p = "—" if m == "words" else f"{partial_spearman(x, y, words):+.2f}"
        L.append(f"| {m} | {spearman(x, y):+.2f} | {p} |")
    L += ["", "Share of clauses touched in at least one smoke, by thirds of each metric:", "",
          "| metric | low third | middle third | top third |", "|---|---|---|---|"]
    for m in ["in_deg", "out_deg", "coupling", "betweenness", "words"]:
        s = sorted(scope, key=lambda r: (r[m], sort_key(r["clause"])))
        k = len(s) // 3
        parts = [s[:k], s[k:2 * k], s[2 * k:]]
        L.append(f"| {m} | " + " | ".join(
            f"{sum(1 for r in p if r['err_smokes'])}/{len(p)} ({100 * sum(1 for r in p if r['err_smokes']) / len(p):.0f}%)"
            for p in parts) + " |")
    top = sorted(scope, key=lambda r: r["rank"])[:20]
    L += ["", "Top 20 by coupling, with their trial record:", "",
          "| rank | clause | in | out | betweenness | words | smokes with an arm error | arm errors |",
          "|---|---|---|---|---|---|---|---|"]
    for r in top:
        L.append(f"| {r['rank']} | {r['clause']} | {r['in_deg']} | {r['out_deg']} | {r['betweenness']} | "
                 f"{r['words']} | {r['err_smokes']} | {r['err_items']} |")
    worst = sorted(scope, key=lambda r: (-r["err_smokes"], r["rank"]))[:15]
    L += ["", "The 15 clauses most often touched by arm errors, with their map rank:", "",
          "| clause | smokes | map rank | in | out | words |", "|---|---|---|---|---|---|"]
    for r in worst:
        L.append(f"| {r['clause']} | {r['err_smokes']} | {r['rank']} | {r['in_deg']} | {r['out_deg']} | {r['words']} |")
    L += ["", "Caveats: the ledger records which clauses the code-compare reports *cited* for an error, so a "
          "clause cited often may also be cited because it is central; 7 smokes on one model family "
          "(GLM-5.3-Flash) is a small sample; correlations are descriptive, not tests."]
    open(os.path.join(out, "validation.md"), "w").write("\n".join(L) + "\n")
    write_csv(os.path.join(out, "validation_clauses.csv"), scope)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("spec")
    ap.add_argument("--out", required=True)
    ap.add_argument("--top", type=int, default=25)
    ap.add_argument("--keep-index", action="store_true", help="keep section 0 and the annexes as pseudo-nodes")
    ap.add_argument("--ledger")
    ap.add_argument("--occurrences")
    ap.add_argument("--no-plot", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    g, unresolved = build(a.spec, a.keep_index)
    rows = metrics(g)
    write_csv(os.path.join(a.out, "clauses.csv"), rows)
    write_csv(os.path.join(a.out, "edges.csv"),
              [dict(source=u, target=v, mentions=w) for u, v, w in sorted(g.edges(data="weight"))],
              ["source", "target", "mentions"])
    write_csv(os.path.join(a.out, "unresolved.csv"),
              [dict(in_clause=c, mentions_id=r, times=n) for c, r, n in unresolved],
              ["in_clause", "mentions_id", "times"])
    nx.write_graphml(g, os.path.join(a.out, "graph.graphml"))
    if not a.no_plot:
        draw(g, rows, a.out, a.top)

    clauses = [r for r in rows if r["kind"] == "clause"]
    core = max(nx.strongly_connected_components(g), key=len)
    name = os.path.basename(a.spec)
    S = [f"# Clause dependency map: {name}", "",
         f"{len(clauses)} clauses, {len(rows) - len(clauses)} section-intro nodes, {g.number_of_edges()} edges "
         f"(X → Y: X mentions Y), {len(unresolved)} mentions of undefined ids (unresolved.csv).", "",
         f"Clauses mentioned by no other clause: {sum(1 for r in clauses if r['in_deg'] == 0)}; "
         f"clauses that mention no other: {sum(1 for r in clauses if r['out_deg'] == 0)}; "
         f"isolated: {sum(1 for r in clauses if r['coupling'] == 0)}.", "",
         f"Largest loop of mutual references (strongly connected component): {len(core)} nodes. Inside it "
         "every clause can reach every other by following mentions, which is why reach_down / reach_up are "
         "nearly constant; use in/out/betweenness to rank.", "",
         "Section-intro nodes (not ranked): " + ", ".join(
             f"{r['clause']} (out {r['out_deg']})" for r in rows if r["kind"] != "clause") + ".", "",
         f"## Top {a.top} by coupling (in + out)", "",
         "| rank | clause | tag | in | out | reach_down | reach_up | betweenness | words | TV ids in text |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows[:a.top]:
        S.append(f"| {r['rank']} | {r['clause']} | {r['tag']} | {r['in_deg']} | {r['out_deg']} | "
                 f"{r['reach_down']} | {r['reach_up']} | {r['betweenness']} | {r['words']} | {r['tv_ids']} |")
    S += ["", "Columns: see the docstring of tools/spec_map/clause_map.py. Figures: map.png, top.png."]
    open(os.path.join(a.out, "summary.md"), "w").write("\n".join(S) + "\n")

    if a.ledger and a.occurrences:
        validate(rows, a.ledger, a.occurrences, a.out, name)
    print("\n".join(S[:5]))
    print(f"outputs in {a.out}")


if __name__ == "__main__":
    main()
