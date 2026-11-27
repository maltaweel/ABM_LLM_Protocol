#!/usr/bin/env python3
"""CODE report of one rule change: what changed between two git refs, in markdown.

Usage (from anywhere inside the repository):
    python -B tools/compare/code_report.py BASE_REF HEAD_REF [-o CHANGES/<id>_code.md] [--context 3]

Sections:
  1. git diff --stat and the list of changed files (status A/M/D/R)
  2. functions changed: per changed .py file, the functions / methods (qualified, e.g. AllianceModel.season_step)
     whose AST differs between BASE and HEAD (comment-only or blank-line edits do not count; docstring edits are
     listed separately), plus functions added or removed and module-level statements changed
  3. call sites: for every changed / added / removed function, the lines at HEAD (all tracked .py files) that call
     it (`name(`) or refer to it (`name` as a value), excluding its own `def` line
  4. per-file diff (unified, --context lines)
  5. placeholder table "spec clause implemented", to be filled by the author

Standard library only; it reads the repository with git (git show / git diff / git ls-files), never the work tree,
so uncommitted edits are ignored.
"""
import argparse
import ast
import re
import subprocess
import sys


def git(*args, check=True):
    r = subprocess.run(["git", *args], capture_output=True, text=True)
    if check and r.returncode != 0:
        sys.exit(f"git {' '.join(args)} failed: {r.stderr.strip()}")
    return r.stdout


def show(ref, path):
    r = subprocess.run(["git", "show", f"{ref}:{path}"], capture_output=True, text=True)
    return r.stdout if r.returncode == 0 else None


def _blank_docstring(node):
    """Copy-free: returns (docstring or None); blanks it in place so the AST dump ignores it."""
    body = getattr(node, "body", None)
    if body and isinstance(body[0], ast.Expr) and isinstance(getattr(body[0], "value", None), ast.Constant) \
            and isinstance(body[0].value.value, str):
        doc = body[0].value.value
        body[0].value.value = ""
        return doc
    return None


def functions(src):
    """{qualified name: (ast dump without docstring, docstring, first line, last line)} and the module-level dumps."""
    if src is None:
        return {}, []
    try:
        tree = ast.parse(src)
    except SyntaxError as e:
        return {"<syntax error>": (str(e), None, 0, 0)}, []
    out = {}

    def rec(node, prefix):
        for c in ast.iter_child_nodes(node):
            if isinstance(c, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                q = prefix + c.name
                rec(c, q + ".")
                doc = _blank_docstring(c)
                if isinstance(c, ast.ClassDef):        # a class counts by its own non-def statements only
                    own = [ast.dump(s) for s in c.body if not isinstance(s, (ast.FunctionDef, ast.AsyncFunctionDef,
                                                                              ast.ClassDef))]
                    out[q] = ("\n".join(own), doc, c.lineno, c.end_lineno)
                else:
                    out[q] = (ast.dump(c), doc, c.lineno, c.end_lineno)

    rec(tree, "")
    _blank_docstring(tree)
    top = [ast.dump(s) for s in tree.body if not isinstance(s, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))]
    return out, top


_SPANS = {}


def enclosing(head, path, line):
    """Qualified name of the innermost function / class at HEAD that contains `line` of `path` ("<module>" if none)."""
    if (head, path) not in _SPANS:
        spans = []
        try:
            tree = ast.parse(show(head, path) or "")

            def rec(node, prefix):
                for c in ast.iter_child_nodes(node):
                    if isinstance(c, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                        spans.append((c.lineno, c.end_lineno, prefix + c.name))
                        rec(c, prefix + c.name + ".")
            rec(tree, "")
        except SyntaxError:
            pass
        _SPANS[(head, path)] = spans
    inside = [(b - a, q) for a, b, q in _SPANS[(head, path)] if a <= line <= b]
    return min(inside)[1] if inside else "<module>"


def call_sites(head, name, path_def, exclude_defs):
    """Uses at HEAD of the function / method `name` defined in `path_def`, over every tracked .py file, from the parsed
    syntax tree (so comments and docstrings never count):
      call       the name followed by `(`
      reference  the name used as a value (callback, attribute read)
      string     a string literal equal to the name (getattr / patching by name, e.g. in tests)
    A module-level function counts in its own file, and in another file only as `<module>.name` (or
    `<alias>.name`) or after `from <module> import ... name`. A method counts as `.name` anywhere (any object: check
    each row) and as a bare name in its own file."""
    bare = name.split(".")[-1]
    if bare.startswith("__") and bare.endswith("__"):
        return [], True                                   # dunder: called implicitly, grep is meaningless
    is_method = "." in name
    stem = path_def.rsplit("/", 1)[-1][:-3] if path_def.endswith(".py") else ""
    r = subprocess.run(["git", "grep", "-l", "-w", "-e", bare, head, "--", "*.py"], capture_output=True, text=True)
    rows = []
    for item in r.stdout.splitlines():
        path = item.split(":", 1)[1] if item.startswith(head + ":") else item
        src = show(head, path)
        if src is None:
            continue
        lines = src.splitlines()
        own = path == path_def
        imported = bool(re.search(r"^\s*from\s+[\w.]*\b" + re.escape(stem) + r"\s+import\s+[^\n]*\b" + re.escape(bare)
                                  + r"\b", src, re.M)) if stem else False
        aliases = {stem} | set(re.findall(r"^\s*import\s+[\w.]*\b" + re.escape(stem) + r"\s+as\s+(\w+)", src, re.M)) \
            if stem else set()
        try:
            tree = ast.parse(src)
        except SyntaxError:
            continue
        called = {id(n.func) for n in ast.walk(tree) if isinstance(n, ast.Call)}
        for n in ast.walk(tree):
            if isinstance(n, ast.Constant) and n.value == bare:
                kind = "string"
            elif isinstance(n, ast.Name) and n.id == bare:
                if not (own or imported):
                    continue
                kind = "call" if id(n) in called else "reference"
            elif isinstance(n, ast.Attribute) and n.attr == bare:
                if not (is_method or (isinstance(n.value, ast.Name) and n.value.id in aliases)):
                    continue
                kind = "call" if id(n) in called else "reference"
            else:
                continue
            ln = n.lineno
            if (path, ln) in exclude_defs:
                continue
            rows.append((path, ln, kind, enclosing(head, path, ln), lines[ln - 1].strip()[:160]))
    rows.sort(key=lambda r: (r[0], r[1]))
    return rows, False


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("base")
    ap.add_argument("head")
    ap.add_argument("-o", "--out", help="write the markdown here (default: stdout)")
    ap.add_argument("--context", type=int, default=3, help="diff context lines (default 3)")
    a = ap.parse_args()
    base = git("rev-parse", "--short=12", a.base).strip()
    head = git("rev-parse", "--short=12", a.head).strip()
    md = [f"# Code report: `{a.base}` ({base}) -> `{a.head}` ({head})", ""]
    subj = git("log", "--format=- %h %s", f"{base}..{head}").strip()
    if subj:
        md += ["Commits:", "", subj, ""]

    md += ["## 1. Diff stat", "", "```", git("diff", "--stat", base, head).rstrip() or "(no changes)", "```", ""]
    ns = [l.split("\t") for l in git("diff", "--name-status", "-M", base, head).splitlines() if l.strip()]
    files = []                                            # (status, old path, new path)
    for parts in ns:
        st = parts[0]
        if st.startswith("R") or st.startswith("C"):
            files.append((st[0], parts[1], parts[2]))
        else:
            files.append((st, parts[1], parts[1]))
    md += ["| status | file |", "|---|---|"] + [f"| {s} | `{o}`{' -> `' + n + '`' if n != o else ''} |"
                                              for s, o, n in files] + [""]

    md += ["## 2. Functions changed", "",
           "AST comparison per function (comments, blank lines and formatting do not count; docstring-only edits are "
           "listed as `docstring`). Lines are HEAD lines (BASE lines for removed functions).", ""]
    changed = []                                          # (file, qualified name, kind, lines)
    def_lines = set()
    for st, old, new in files:
        if not (old.endswith(".py") or new.endswith(".py")):
            continue
        fb, tb = functions(show(base, old) if st != "A" else None)
        fh, th = functions(show(head, new) if st != "D" else None)
        for q in sorted(set(fb) | set(fh)):
            if q in fh:
                def_lines.add((new, fh[q][2]))
            if q not in fb:
                changed.append((new, q, "added", f"{fh[q][2]}-{fh[q][3]}"))
            elif q not in fh:
                changed.append((old, q, "removed", f"{fb[q][2]}-{fb[q][3]} (base)"))
            elif fb[q][0] != fh[q][0]:
                changed.append((new, q, "logic", f"{fh[q][2]}-{fh[q][3]}"))
            elif fb[q][1] != fh[q][1]:
                changed.append((new, q, "docstring", f"{fh[q][2]}-{fh[q][3]}"))
        if tb != th:
            changed.append((new, "<module level>", "logic", "statements outside functions (constants, imports, ...)"))
    if changed:
        md += ["| file | function / method | change | lines |", "|---|---|---|---|"]
        md += [f"| `{f}` | `{q}` | {k} | {ln} |" for f, q, k, ln in changed]
    else:
        md += ["No function or module-level statement of any .py file changed (comments, docs or non-Python files only)."]
    md += [""]

    md += ["## 3. Call sites (at HEAD)", "",
           "Syntax-tree search over every tracked .py file at HEAD (comments and docstrings never count; own `def` "
           "excluded). `call` = name followed by `(`; `reference` = used as a value; `string` = a string literal equal "
           "to the name (getattr / patching by name). A module-level function counts in its own file and elsewhere "
           "as `module.name` (or `alias.name` after `import module as alias`) or after `from module import name`; a method counts as `.name` on any object, so "
           "another class's method of the same name can appear: check each row.", ""]
    for f, q, k, _ in changed:
        if q == "<module level>" or k == "docstring":
            continue
        rows, dunder = call_sites(head, q, f, def_lines)
        md += [f"### `{q}` ({f}, {k})", ""]
        if dunder:
            md += ["(special method: called implicitly, e.g. by construction; no grep)", ""]
            continue
        if not rows:
            md += ["no call site found", ""]
            continue
        md += ["| file:line | in function | kind | code |", "|---|---|---|---|"]
        md += [f"| `{p}:{ln}` | `{fn}` | {kind} | `{t.replace('|', '¦').replace('`', '')}` |"
               for p, ln, kind, fn, t in rows]
        md += [""]

    md += ["## 4. Per-file diff", ""]
    for st, old, new in files:
        d = git("diff", f"-U{a.context}", "-M", base, head, "--", old, new) if old != new else \
            git("diff", f"-U{a.context}", base, head, "--", new)
        md += [f"### `{new}` ({st})", "", "```diff", d.rstrip() or "(binary or mode change)", "```", ""]

    md += ["## 5. Spec clause implemented (to be filled by the author)", "",
           "| function / file | spec clause (SPEC_PROTOCOL v1.10 section) | old rule (one line) | new rule (one line) |",
           "|---|---|---|---|"]
    rows = [(f"`{q}`", f) for f, q, k, _ in changed if k != "docstring"] or [("", "")]
    md += [f"| {q} ({f}) |  |  |  |" if f else "|  |  |  |  |" for q, f in rows]
    md += [""]
    text = "\n".join(md) + "\n"
    if a.out:
        with open(a.out, "w", encoding="utf-8") as fh:
            fh.write(text)
        print(f"wrote {a.out}")
    else:
        sys.stdout.write(text)


if __name__ == "__main__":
    main()
