#!/usr/bin/env python3
"""Write a copy of a SPEC_PROTOCOL file with a generated 'Depends on / Used by' line closing every clause.

The line is a reading aid built from the clause dependency map (clause_map.py, with --state-links):
  Depends on   clauses this clause names, then 'via state:' clauses it does not name but whose
               state variable it reads (writer per the section 3 glossary; the variable in brackets)
  Used by      clauses that name this clause or read a variable it writes
A short note is added after the clause template (section 0.2) saying that the line is not a rule and
that the clause text governs where they differ. The title line is set to the label given. Nothing
else in the file changes, and clause_map.py ignores the generated lines, so the map of the output
equals the map of the input.

Usage:
  python -B tools/spec_map/add_dependency_lines.py IN.md OUT.md --label "v1.11a DRAFT (...)"
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from clause_map import GENERATED, SECTION, START, build, sort_key  # noqa: E402

NOTE = ("**Depends on / Used by** (v1.11a; a reading aid, not a rule). The line that closes a clause lists "
        "the clauses it names (Depends on), then the clauses it does not name but whose state it reads "
        "(via state, with the variable in brackets, the writer as section 3 gives it), and the clauses that "
        "name it or read a variable it writes (Used by). Read the listed clauses before implementing the "
        "clause. The list is generated from the text and can miss a dependency stated in words only; where "
        "it and a clause's text differ, the text governs.")


def compress(ids):
    """['A9.1','A9.2','A9.3','A11.2'] -> 'A9.1–A9.3, A11.2' (runs of 3 or more consecutive ids)."""
    ids = sorted(ids, key=sort_key)
    out, run = [], [ids[0]]
    for x in ids[1:]:
        p, q = run[-1].split("."), x.split(".")
        if p[0] == q[0] and p[1].isdigit() and q[1].isdigit() and int(q[1]) == int(p[1]) + 1:
            run.append(x)
            continue
        out.append(f"{run[0]}–{run[-1]}" if len(run) >= 3 else ", ".join(run))
        run = [x]
    out.append(f"{run[0]}–{run[-1]}" if len(run) >= 3 else ", ".join(run))
    return ", ".join(out)


def line_for(g, cid):
    named, state = [], []
    for _, dst, d in g.out_edges(cid, data=True):
        if d["mention"]:
            named.append(dst)
        else:
            state.append((dst, d["state"]))
    used = sorted({src for src, _ in g.in_edges(cid) if g.nodes[src]["kind"] == "clause"}, key=sort_key)
    dep = ", ".join(sorted(named, key=sort_key)) or "none"
    if state:
        by_var = {}
        for c, vs in state:
            for v in vs.split():
                by_var.setdefault(v, set()).add(c)
        dep += "; via state: " + "; ".join(
            f"{compress(cs)} ({v})" for v, cs in sorted(by_var.items(), key=lambda x: sort_key(min(x[1], key=sort_key))))
    return f"**Depends on.** {dep}. **Used by.** {', '.join(used) or 'none'}."


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("inp")
    ap.add_argument("out")
    ap.add_argument("--label", required=True, help="replaces the version text of the title line")
    a = ap.parse_args()

    g, _ = build(a.inp, state=True)
    lines = [l.rstrip("\n") for l in open(a.inp, encoding="utf-8")]
    if any(GENERATED.match(l) for l in lines):
        sys.exit("input already carries generated lines")

    # clause blocks: (id, start line, last non-blank line, bullet?) in sections 1-2, 4-16
    blocks, cur, section = [], None, None

    def close(end):
        if cur:
            last = end - 1
            while last > cur[1] and not lines[last].strip():
                last -= 1
            blocks.append((cur[0], cur[1], last, cur[2]))

    for i, l in enumerate(lines):
        ms, mc = SECTION.match(l), START.match(l)
        if l.startswith("## "):
            close(i)
            cur = None
            section = int(ms.group(1)) if ms else None
        elif mc and section not in (None, 0, 3):
            close(i)
            cur = (mc.group(1), i, l.startswith("- **"))
        elif l.strip() == "---" and cur:
            close(i)
            cur = None
    close(len(lines))
    seen = set()
    inserts = {}
    for cid, _, last, bullet in blocks:
        if cid in seen or cid not in g:
            continue
        seen.add(cid)
        inserts[last] = ["", ("  " if bullet else "") + line_for(g, cid)]

    out = []
    for i, l in enumerate(lines):
        if i == 0:
            head, _, rest = l.partition("specification, ")
            l = f"{head}specification, {a.label}" if rest else l
        out.append(l)
        out.extend(inserts.get(i, []))
        if l.startswith("A point left unsettled is marked **OPEN**"):
            out.extend(["", NOTE])
    open(a.out, "w", encoding="utf-8").write("\n".join(out) + "\n")
    print(f"{len(seen)} clauses got a line; note added after section 0.2: "
          f"{any(NOTE == x for x in out)}; written {a.out}")


if __name__ == "__main__":
    main()
