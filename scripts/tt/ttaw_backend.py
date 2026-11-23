#!/usr/bin/env python3
"""ttaw_backend.py - the backend-switch side of bin/autoware-tt: render the tt parameter files, print the demo screen.

Chip-free and read-only: it reads stock parameter files from a workspace (never writes there), reads the generated
count docs of the repo, and writes only where it is told to (rendered files into an --out directory outside the repo,
the committed demo snapshot). Stdlib only, Python 3.8+. PyYAML is optional and only used inside verify().

Library
  render(model, stock_text, url, timeout_ms, backend="tt") -> str
      LINE-PRESERVING text edit of a stock parameter file, never a YAML round trip: comments, blank lines, the
      'managed by sync-params' header, $(var ...) substitutions, line endings and the trailing newline stay byte for
      byte, and no '# generated' header is added. backend="tensorrt" returns the stock text unchanged.
        inject=after_ros_params (centerpoint, yolox, bevdet, bevformer): four lines are inserted right below the one
          `ros__parameters:` line, at the indent of its children:   backend: "tt" / tt: / server_url / request_timeout_ms
        inject=replace (planner): the one `backend: "tensorrt"` line below `model:` gets the value "tt" (its trailing
          comment is kept) and `tt:` / server_url / request_timeout_ms follow it at the same indent
      A layout assumption that breaks (no or several anchors, a backend:/tt: key already present) raises RenderError.
  diff_body(stock, rendered) / diff_counts(stock, rendered) / unified(stock, rendered, label)
      Expected: planner 1 removed + 4 added, every other module 0 removed + 4 added.
  stock_text(cfg, model, ws_roots=None) -> (path, text)         raises StockNotFound (a RenderError) when no workspace holds it
  verify(model, stock_text, rendered_text, notes=None, url=None, timeout_ms=None) -> [problem]
      structure (counts, first line, one contiguous change) and, with PyYAML, the semantic delta of yaml.safe_load.
      Without PyYAML that part is SKIPPED: a notice is appended to `notes` (or written to stderr), it is not a pass.
  render_all(cfg, out_dir, names=None, ws_roots=None) -> dict   writes <out_dir>/<model>.param.yaml and render.json;
      refuses an out_dir inside the repo or inside a workspace; writes nothing unless every file renders and verifies
  parse_cost_tables(cfg) -> {model: {H, T, C, B1, B2, doc, sha12}}   rows of the generated count docs, columns found BY
      HEADER NAME (Files, Added, Removed, Raw, Code), each row a dict or None; raises BackendDocError
  booth_sentence(cfg) -> str                                     the Phase 1 sentence, verbatim (Markdown markers included)
  plain_text(text) -> str                                        text without the Markdown markers ** and `
  demo_screen(cfg, ws_roots=None, width=100, color=False, models=None, parts=None) -> str
      A what you change, B what it cost, C the sentence for the booth. ASCII, at most `width` columns per line.
      The terminal screen shows the booth sentence without its Markdown markers; the snapshot keeps them.
      parts limits the screen to some of "A", "B", "C" (case does not matter; None = all three): part A alone,
      the 4-line diffs of every module, is what fits a small booth terminal. A model whose ini entry says
      timeout_draft = yes gets a note under its diff and a caveat in C, because its request_timeout_ms is an
      unmeasured draft (the snapshot carries the same note).
      Prose (the title, the intros, the legend, the booth sentence, every caveat) is wrapped at word boundaries to
      `width`, so nothing is cut. Only a line that cannot be wrapped (a diff line, a table row; the longest is
      about 75 columns) is cut with '...' when `width` is smaller than it. When no stock file can be found the
      committed snapshot is printed instead (one-line notice first, which says what the snapshot is: layout, all
      models, DOC_WIDTH columns, and which of the requested models / width it ignored); a snapshot of another layout
      than the requested one is NOT shown (SnapshotMismatch, exit 2 in the CLI); if the snapshot is missing too,
      BackendDocError. The stock files come from a built Autoware workspace (README section 3 step 5).
  write_doc(cfg, out_path, ws_roots=None, asof=None) / check_doc(cfg, path, ws_roots=None) -> bool
      docs/phase4/backend-switch-diff.md is deterministic (sha256 prefixes of the ini, the stock files and the count
      docs; no date unless asof is given), so check_doc can tell when it is stale. The snapshot is for the layout
      recorded in it (machine1 when committed); check_doc re-loads that layout.
  stock_status(cfg, names=None, ws_roots=None) -> [(model name, path or None)]   which stock files can be found

ws_roots is one directory or a list of them: either a workspace (<dir>/src/<stock>) or a src directory (<dir>/<stock>).
Default: <TTAW_HOME>/<baseline_ws>/src, then <TTAW_HOME>/<overlay_ws>/src.

Command line (a hand check of this library; bin/autoware-tt has the user-facing verbs)
  python3 -B -I scripts/tt/ttaw_backend.py {diff|verify|render|costs|demo|write-doc|check-doc} [MODEL...] [options]
    diff MODEL...          unified diff stock -> tt (the demo screen shows only the changed lines)
    verify MODEL...        render in memory and run verify() (exit 1 on a problem)
    render MODEL...        write the rendered files into --out (required, outside the repo)
    costs                  the parsed cost rows per model
    demo                   the demo screen        --width N  --color  --part a|b|c (repeatable)
    write-doc FILE         write the snapshot     --asof TEXT
    check-doc FILE         exit 1 when FILE differs from a fresh render
  options: --layout L  --config F  --ws DIR (repeatable)  --out DIR
  Exit codes: 0 ok, 1 a check failed or an error from the library, 2 usage error (also: demo with no stock file and a
  snapshot of another layout). -h/--help prints this text.
"""
import argparse
import copy
import difflib
import hashlib
import json
import os
import re
import sys
import textwrap

PREFIX = "autoware-tt:"

URL_RE = re.compile(r"https?://[A-Za-z0-9._-]+(:[0-9]+)?(/[A-Za-z0-9._/-]*)?")
_LINE_RE = re.compile(r"[^\n]*\n|[^\n]+")
_ANCHOR_RE = re.compile(r"^(\s*)ros__parameters:\s*(#.*)?$")
_BACKEND_TRT_RE = re.compile(r'^(\s*)backend:\s*"tensorrt"(.*)$')
_MODEL_KEY_RE = re.compile(r"^(\s*)model:\s*(#.*)?$")
_PRESENT_RE = re.compile(r"^\s*(backend|tt):")
_TT_KEY_RE = re.compile(r"^\s*tt:")
_BLANK_OR_COMMENT_RE = re.compile(r"^\s*(#.*)?$")
_HUNK_RE = re.compile(r"^@@ -\d+(,\d+)? \+\d+(,\d+)? @@")
_SEPARATOR_CELL_RE = re.compile(r"^:?-+:?$")
_CELL_SPLIT_RE = re.compile(r"(?<!\\)\|")

INJECT_REPLACE = "replace"
INJECT_AFTER = "after_ros_params"
COST_ROWS = ("H", "T", "C", "B1")        # required in every count doc
COST_COLUMNS = ("files", "added", "removed", "raw", "code")
BOOTH_HEADING = "## The sentence for the booth"
DEFAULT_PLANNER_DOC = "docs/phase1/backend-diff.md"
SNAPSHOT_REL = "docs/phase4/backend-switch-diff.md"
SNAPSHOT_HEADER = "generated by bin/autoware-tt demo-diff --write-doc, do not edit by hand"
SCHEMA = 1
NUMBER_WORDS = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five"}
PARTS = ("A", "B", "C")                  # the three parts of the demo screen, in the order they are printed
DOC_WIDTH = 100                          # the width the committed snapshot is wrapped at (never depends on the caller)
STOCK_HINT = ("the stock parameter files come from the built baseline workspace, aw_ws/src: build it first "
              "with scripts/autoware/build_overlay.sh, README section 3 step 5")


class RenderError(Exception):
    """A stock parameter file does not have the layout the renderer relies on, or an argument is invalid."""


class StockNotFound(RenderError):
    """No workspace holds the stock parameter file of a model."""


class BackendDocError(Exception):
    """A generated count doc (or the committed snapshot) is missing or does not have the expected table."""


class SnapshotMismatch(BackendDocError):
    """No workspace is present and the committed snapshot is for another layout than the one asked for."""


# ----------------------------------------------------------------------------------------------- text helpers
def _lines(text):
    """Lines of text with their line endings kept (a final line without a newline stays without)."""
    return _LINE_RE.findall(text)


def _body(line):
    """A line without its line ending."""
    if line.endswith("\r\n"):
        return line[:-2]
    if line.endswith("\n"):
        return line[:-1]
    return line


def _eol_of(line, fallback="\n"):
    if line.endswith("\r\n"):
        return "\r\n"
    if line.endswith("\n"):
        return "\n"
    return fallback


def _indent_of(body):
    return body[:len(body) - len(body.lstrip(" \t"))]


def _sha256(data):
    return hashlib.sha256(data).hexdigest()


def _ascii(text):
    return text.encode("ascii", "replace").decode("ascii")


def _fit(line, width):
    """line cut to at most width characters, ending in '...' when it was cut."""
    if len(line) <= width:
        return line
    if width <= 3:
        return line[:width]
    return line[:width - 3] + "..."


def _wrap(text, width, first="", hang=None, margin=0):
    """text as lines of at most width columns: `first` prefixes the first line, `hang` (default: `first`) the others.

    Words are never split (a longer token stays whole; _fit is the last resort for it). `margin` keeps that many
    columns free on the right. The text area is width - margin - len(prefix), at least 10 columns.
    """
    hang = first if hang is None else hang
    avail = max(width - margin - max(len(first), len(hang)), 10)
    words = textwrap.wrap(text, avail, break_long_words=False, break_on_hyphens=False) or [""]
    return [first + words[0]] + [hang + w for w in words[1:]]


def _flow(text, width, hang="  "):
    """One logical line: unchanged when it fits in width, else wrapped with `hang` on the continuation lines."""
    if len(text) <= width:
        return [text]
    return _wrap(text, width, "", hang)


def _flow_block(lines, width, indent=""):
    """Author-broken lines, indented. When one would not fit in width, the whole text is re-wrapped as a paragraph."""
    if all(len(indent) + len(l) <= width for l in lines):
        return [indent + l for l in lines]
    return _wrap(" ".join(lines), width, indent)


def _mode_of(model):
    """(inject mode, is planner) of a ttaw_config.Model, or of a bare inject-mode string."""
    if isinstance(model, str):
        mode = model
    else:
        mode = getattr(model, "inject", "")
    if mode not in (INJECT_REPLACE, INJECT_AFTER):
        raise RenderError("unknown inject mode '%s' (expected %s or %s)" % (mode, INJECT_REPLACE, INJECT_AFTER))
    return mode


def _check_url(url):
    if not isinstance(url, str) or not URL_RE.fullmatch(url):
        raise RenderError("server url '%s' is not http(s)://host[:port][/path]" % (url,))


def _check_timeout(timeout_ms):
    if isinstance(timeout_ms, bool):
        raise RenderError("timeout_ms must be a positive integer, got %r" % (timeout_ms,))
    try:
        value = int(timeout_ms)
    except (TypeError, ValueError):
        raise RenderError("timeout_ms must be a positive integer, got %r" % (timeout_ms,))
    if value <= 0:
        raise RenderError("timeout_ms must be a positive integer, got %d" % value)
    return value


# ----------------------------------------------------------------------------------------------- renderer
def _insert_block(lines, at, indent_text, with_backend_line, url, timeout_ms, first_eol):
    """New lines list: lines[:at+1] + the tt block + lines[at+1:] (the anchor line is lines[at])."""
    anchor = lines[at]
    eol = _eol_of(anchor, first_eol)
    block = []
    if with_backend_line:
        block.append('%sbackend: "tt"' % indent_text)
    block.append("%stt:" % indent_text)
    block.append('%s  server_url: "%s"' % (indent_text, url))
    block.append("%s  request_timeout_ms: %d" % (indent_text, timeout_ms))
    new = list(lines[:at])
    if anchor.endswith("\n"):
        new.append(anchor)
        new.extend(b + eol for b in block)
    else:                                   # the anchor was the last line and had no newline: keep that property
        new.append(anchor + eol)
        new.extend(b + eol for b in block[:-1])
        new.append(block[-1])
    new.extend(lines[at + 1:])
    return new


def _render_after_ros_params(text, url, timeout_ms):
    lines = _lines(text)
    bodies = [_body(l) for l in lines]
    for i, b in enumerate(bodies):
        if _PRESENT_RE.match(b):
            raise RenderError("stock file already has a line '%s' (line %d): refusing to add backend:/tt: twice"
                              % (b.strip(), i + 1))
    anchors = [i for i, b in enumerate(bodies) if _ANCHOR_RE.match(b)]
    if len(anchors) != 1:
        raise RenderError("expected exactly one 'ros__parameters:' line, found %d (the stock file layout changed)"
                          % len(anchors))
    at = anchors[0]
    anchor_indent = _indent_of(bodies[at])
    child = None
    for b in bodies[at + 1:]:
        if _BLANK_OR_COMMENT_RE.match(b):
            continue
        child = _indent_of(b)
        break
    if child is None:
        raise RenderError("'ros__parameters:' (line %d) has no parameters below it" % (at + 1))
    if "\t" in child or "\t" in anchor_indent:
        raise RenderError("tab indentation below 'ros__parameters:' (YAML does not allow it)")
    if len(child) <= len(anchor_indent):
        raise RenderError("the first parameter below 'ros__parameters:' (line %d) is not indented deeper than it"
                          % (at + 1))
    first_eol = _eol_of(lines[0]) if lines else "\n"
    return "".join(_insert_block(lines, at, child, True, url, timeout_ms, first_eol))


def _render_replace(text, url, timeout_ms):
    lines = _lines(text)
    bodies = [_body(l) for l in lines]
    for i, b in enumerate(bodies):
        if _TT_KEY_RE.match(b):
            raise RenderError("stock file already has a 'tt:' key (line %d): refusing to add it twice" % (i + 1))
    hits = [i for i, b in enumerate(bodies) if _BACKEND_TRT_RE.match(b)]
    if len(hits) != 1:
        raise RenderError('expected exactly one line `backend: "tensorrt"`, found %d (the stock file layout changed)'
                          % len(hits))
    at = hits[0]
    match = _BACKEND_TRT_RE.match(bodies[at])
    indent_text = match.group(1)
    parent = None
    for b in reversed(bodies[:at]):
        if _BLANK_OR_COMMENT_RE.match(b):
            continue
        if len(_indent_of(b)) < len(indent_text):
            parent = b
            break
    if parent is None or not _MODEL_KEY_RE.match(parent):
        raise RenderError('the `backend: "tensorrt"` line (line %d) is not directly under `model:` (found %r)'
                          % (at + 1, parent.strip() if parent else None))
    eol = _eol_of(lines[at], _eol_of(lines[0]) if lines else "\n")
    had_newline = lines[at].endswith("\n")
    new_backend = '%sbackend: "tt"%s' % (indent_text, match.group(2)) + (eol if had_newline else "")
    replaced = list(lines)
    replaced[at] = new_backend
    # the three lines after the backend line: tt: / server_url / request_timeout_ms (no extra backend line)
    block = _insert_block(replaced, at, indent_text, False, url, timeout_ms, eol)
    return "".join(block)


def render(model, stock_text, url, timeout_ms, backend="tt"):
    """The stock parameter file switched to the given backend. See the module docstring for the exact edit."""
    if backend == "tensorrt":
        return stock_text
    if backend != "tt":
        raise RenderError("backend must be 'tt' or 'tensorrt', got %r" % (backend,))
    mode = _mode_of(model)
    _check_url(url)
    timeout = _check_timeout(timeout_ms)
    if mode == INJECT_REPLACE:
        return _render_replace(stock_text, url, timeout)
    return _render_after_ros_params(stock_text, url, timeout)


# ----------------------------------------------------------------------------------------------- diff helpers
def _diff_lines(stock, rendered, fromfile="stock", tofile="tt", n=0):
    a = _lines(stock)
    b = _lines(rendered)
    return [_body(l) for l in difflib.unified_diff(a, b, fromfile=fromfile, tofile=tofile, n=n, lineterm="")]


def diff_body(stock, rendered):
    """Only the '+' and '-' lines of the diff (no ---/+++ headers, no @@ hunk headers)."""
    out = _diff_lines(stock, rendered)[2:]          # the two file header lines are always first
    return [l for l in out if not _HUNK_RE.match(l)]


def diff_counts(stock, rendered):
    """(removed, added) line counts of the diff."""
    removed = added = 0
    for l in diff_body(stock, rendered):
        if l.startswith("-"):
            removed += 1
        elif l.startswith("+"):
            added += 1
    return removed, added


def unified(stock, rendered, label, n=3):
    """Ordinary unified diff (n lines of context) with stock/<label> and tt/<label> as file names."""
    return _diff_lines(stock, rendered, "stock/%s" % label, "tt/%s" % label, n)


# ----------------------------------------------------------------------------------------------- stock files
def _roots(cfg, ws_roots):
    if ws_roots is None:
        return [cfg.ws_src("baseline"), cfg.ws_src("overlay")]
    if isinstance(ws_roots, str):
        return [ws_roots]
    return list(ws_roots)


def _read_stock(cfg, model, ws_roots=None):
    """(path, text, sha256 hex of the bytes). Read-only. model is a Model or a model name or alias."""
    if isinstance(model, str):
        model = cfg.find(model)
    tried = []
    for root in _roots(cfg, ws_roots):
        for cand in (os.path.join(root, model.stock), os.path.join(root, "src", model.stock)):
            tried.append(cand)
            if os.path.isfile(cand):
                with open(cand, "rb") as fh:
                    data = fh.read()
                try:
                    return cand, data.decode("utf-8"), _sha256(data)
                except UnicodeDecodeError:
                    raise RenderError("%s is not valid UTF-8" % cand)
    raise StockNotFound("stock parameter file of %s not found (looked for %s under %s); %s"
                        % (model.name, model.stock, ", ".join(_roots(cfg, ws_roots)) or "no workspace", STOCK_HINT))


def stock_text(cfg, model, ws_roots=None):
    """(path, text) of the stock parameter file of a model: the baseline workspace first, then the overlay one."""
    path, text, _ = _read_stock(cfg, model, ws_roots)
    return path, text


def stock_status(cfg, names=None, ws_roots=None):
    """[(model name, path or None)] for the selected models (default all), in ini order."""
    out = []
    for m in _select(cfg, names):
        try:
            path = _read_stock(cfg, m, ws_roots)[0]
        except StockNotFound:
            path = None
        out.append((m.name, path))
    return out


def _select(cfg, names):
    if not names:
        return list(cfg.models.values())
    picked = []
    for n in names:
        m = cfg.find(n)
        if m not in picked:
            picked.append(m)
    order = list(cfg.models)
    picked.sort(key=lambda m: order.index(m.name))
    return picked


# ----------------------------------------------------------------------------------------------- verify
def _yaml_module():
    try:
        import yaml
        return yaml
    except ImportError:
        return None


def verify(model, stock_text, rendered_text, notes=None, url=None, timeout_ms=None):
    """Problems of a rendered file against its stock file (empty list = fine). See the module docstring."""
    problems = []
    mode = _mode_of(model)
    want = (1, 4) if mode == INJECT_REPLACE else (0, 4)
    got = diff_counts(stock_text, rendered_text)
    if got != want:
        problems.append("diff is %d removed + %d added lines, expected %d removed + %d added" % (got + want))
    a = _lines(stock_text)
    b = _lines(rendered_text)
    if a and b and _body(a[0]) != _body(b[0]):
        problems.append("the first line differs from the stock file (a header was added?)")
    ops = difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes()
    changed = [k for k, op in enumerate(ops) if op[0] != "equal"]
    if not changed:
        problems.append("rendered text equals the stock text (nothing was switched)")
    elif changed != list(range(changed[0], changed[-1] + 1)):
        problems.append("the change is not one contiguous block")
    else:
        old = [_body(l) for k in changed for l in a[ops[k][1]:ops[k][2]]]
        new = [_body(l) for k in changed for l in b[ops[k][3]:ops[k][4]]]
        problems.extend(_verify_block(mode, old, new))
    problems.extend(_verify_yaml(mode, stock_text, rendered_text, notes, url, timeout_ms))
    return problems


def _verify_block(mode, old, new):
    out = []
    if len(new) != 4:
        return ["the inserted block has %d lines, expected 4" % len(new)]
    if mode == INJECT_REPLACE:
        if len(old) != 1 or not _BACKEND_TRT_RE.match(old[0]):
            return ['the removed lines are not exactly one `backend: "tensorrt"` line']
        m = _BACKEND_TRT_RE.match(old[0])
        if new[0] != '%sbackend: "tt"%s' % (m.group(1), m.group(2)):
            out.append("the switched backend line does not keep the original indent and trailing comment")
        base = m.group(1)
    else:
        if old:
            return ["lines were removed from the stock file, none may be"]
        base = _indent_of(new[0])
        if new[0] != base + 'backend: "tt"':
            out.append('first inserted line is not `backend: "tt"`')
    if new[1] != base + "tt:":
        out.append("second inserted line is not `tt:` at the indent of backend")
    if not re.fullmatch(re.escape(base) + r'  server_url: "[^"]+"', new[2]):
        out.append("third inserted line is not `server_url: \"...\"` two spaces below tt:")
    if not re.fullmatch(re.escape(base) + r"  request_timeout_ms: [0-9]+", new[3]):
        out.append("fourth inserted line is not `request_timeout_ms: N` two spaces below tt:")
    return out


def _verify_yaml(mode, stock_text, rendered_text, notes, url, timeout_ms):
    yaml = _yaml_module()
    if yaml is None:
        msg = "SKIP semantic check: PyYAML is not importable (only the structural checks ran)"
        if notes is not None:
            notes.append(msg)
        else:
            sys.stderr.write("%s %s\n" % (PREFIX, msg))
        return []
    try:
        sdoc = yaml.safe_load(stock_text)
        rdoc = yaml.safe_load(rendered_text)
        s_params = sdoc["/**"]["ros__parameters"]
        r_params = rdoc["/**"]["ros__parameters"]
        r_node = r_params["model"] if mode == INJECT_REPLACE else r_params
    except Exception as exc:                          # yaml errors and missing keys alike
        return ["yaml.safe_load / structure check failed: %s" % exc]
    out = []
    tt = r_node.get("tt")
    if r_node.get("backend") != "tt":
        out.append('rendered backend is %r, expected "tt"' % (r_node.get("backend"),))
    if not isinstance(tt, dict) or sorted(tt) != ["request_timeout_ms", "server_url"]:
        out.append("rendered tt section is %r, expected exactly server_url and request_timeout_ms" % (tt,))
        return out
    if not (isinstance(tt["server_url"], str) and URL_RE.fullmatch(tt["server_url"])):
        out.append("tt.server_url %r is not http(s)://host[:port][/path]" % (tt["server_url"],))
    if not (isinstance(tt["request_timeout_ms"], int) and not isinstance(tt["request_timeout_ms"], bool)
            and tt["request_timeout_ms"] > 0):
        out.append("tt.request_timeout_ms %r is not a positive integer" % (tt["request_timeout_ms"],))
    if url is not None and tt["server_url"] != url:
        out.append("tt.server_url is %r, expected %r" % (tt["server_url"], url))
    if timeout_ms is not None and tt["request_timeout_ms"] != timeout_ms:
        out.append("tt.request_timeout_ms is %r, expected %r" % (tt["request_timeout_ms"], timeout_ms))
    expected = copy.deepcopy(sdoc)
    e_params = expected["/**"]["ros__parameters"]
    e_node = e_params["model"] if mode == INJECT_REPLACE else e_params
    e_node["backend"] = "tt"
    e_node["tt"] = dict(tt)
    if expected != rdoc:
        out.append("the parsed rendered file differs from the parsed stock file by more than "
                   "{backend, tt.server_url, tt.request_timeout_ms}")
    return out


# ----------------------------------------------------------------------------------------------- render_all
def _inside(path, root):
    rp = os.path.realpath(path)
    rr = os.path.realpath(root)
    try:
        return os.path.commonpath([rp, rr]) == rr
    except ValueError:
        return False


def _write_atomic(path, data):
    tmp = "%s.tmp%d" % (path, os.getpid())
    with open(tmp, "wb") as fh:
        fh.write(data)
    os.replace(tmp, path)


def _gather_one(cfg, model, ws_roots):
    t = cfg.target(model.name)
    path, text, sha = _read_stock(cfg, model, ws_roots)
    rendered = render(model, text, t.url, model.timeout_ms)
    return {"model": model, "url": t.url, "path": path, "stock": text, "sha": sha, "rendered": rendered}


def render_all(cfg, out_dir, names=None, ws_roots=None):
    """Write <out_dir>/<model name>.param.yaml for the selected models plus render.json; returns render.json as a dict."""
    out_dir = os.path.abspath(out_dir)
    if _inside(out_dir, cfg.repo_root()):
        raise RenderError("refusing to write rendered parameter files inside the repository (%s)" % out_dir)
    for which in ("baseline", "overlay"):
        ws = os.path.join(cfg.ttaw_home, cfg.host[which + "_ws"])
        if _inside(out_dir, ws):
            raise RenderError("refusing to write rendered parameter files inside the %s workspace %s" % (which, ws))
    items = []
    for m in _select(cfg, names):
        item = _gather_one(cfg, m, ws_roots)
        found = verify(m, item["stock"], item["rendered"], notes=[], url=item["url"], timeout_ms=m.timeout_ms)
        if found:
            raise RenderError("%s: rendered file failed verification: %s" % (m.name, "; ".join(found)))
        items.append(item)
    with open(cfg.path, "rb") as fh:
        ini_sha = _sha256(fh.read())
    meta = {"schema": SCHEMA, "layout": cfg.layout, "config_sha256": ini_sha, "models": {}}
    os.makedirs(out_dir, exist_ok=True)
    for item in items:
        m = item["model"]
        out_path = os.path.join(out_dir, "%s.param.yaml" % m.name)
        data = item["rendered"].encode("utf-8")
        _write_atomic(out_path, data)
        meta["models"][m.name] = {
            "stock": item["path"], "stock_sha256": item["sha"], "output": out_path, "output_sha256": _sha256(data),
            "url": item["url"], "timeout_ms": m.timeout_ms, "launch_arg": m.launch_arg,
        }
    _write_atomic(os.path.join(out_dir, "render.json"),
                  (json.dumps(meta, indent=2, sort_keys=True) + "\n").encode("utf-8"))
    return meta


# ----------------------------------------------------------------------------------------------- cost tables
def _cells(line):
    s = line.strip()
    if s.startswith("|"):
        s = s[1:]
    if s.endswith("|") and not s.endswith("\\|"):
        s = s[:-1]
    return [c.strip() for c in _CELL_SPLIT_RE.split(s)]


def _number(cell, what):
    s = cell.replace("*", "").replace(",", "").strip()
    if s in ("", "-"):
        return None
    if not re.fullmatch(r"[0-9]+", s):
        raise BackendDocError("%s: '%s' is not a number" % (what, cell))
    return int(s)


def _read_text(path, what):
    try:
        with open(path, "rb") as fh:
            data = fh.read()
    except OSError as exc:
        raise BackendDocError("%s not readable: %s" % (what, exc))
    return data, data.decode("utf-8", "replace")


def _parse_doc(path, rel):
    data, text = _read_text(path, rel)
    lines = text.splitlines()
    start = None
    for i, l in enumerate(lines):
        if l.lstrip().startswith("| Row"):
            start = i
            break
    if start is None:
        raise BackendDocError("%s has no table whose header starts with '| Row'" % rel)
    header = [c.replace("*", "").strip().lower() for c in _cells(lines[start])]
    cols = {}
    for k, name in enumerate(header):
        cols.setdefault(name, k)
    for need in COST_COLUMNS:
        if need not in cols:
            raise BackendDocError("%s: table has no column '%s' (columns: %s)" % (rel, need, ", ".join(header)))
    rows = {}
    for l in lines[start + 1:]:
        if not l.lstrip().startswith("|"):
            break
        cells = _cells(l)
        if all(_SEPARATOR_CELL_RE.match(c) for c in cells if c):
            continue
        label = cells[0].replace("*", "").strip()
        if label in rows:
            raise BackendDocError("%s: row '%s' appears twice in the table" % (rel, label))
        rows[label] = cells
    result = {"doc": rel, "sha12": _sha256(data)[:12]}
    for label in ("H", "T", "C", "B1", "B2"):
        cells = rows.get(label)
        if cells is None:
            if label in COST_ROWS:
                raise BackendDocError("%s: table has no row '%s'" % (rel, label))
            result[label] = None
            continue
        entry = {}
        for col in COST_COLUMNS:
            k = cols[col]
            if k >= len(cells):
                raise BackendDocError("%s: row '%s' has no cell for column '%s'" % (rel, label, col))
            entry[col] = _number(cells[k], "%s row %s column %s" % (rel, label, col))
        if label in ("H", "T") and entry["raw"] is None:
            raise BackendDocError("%s: row '%s' has no Raw number" % (rel, label))
        result[label] = entry
    return result


def parse_cost_tables(cfg):
    """{model name: {H, T, C, B1, B2, doc, sha12}} from the generated count docs named by the ini (diff_doc)."""
    cache = {}
    out = {}
    for name, m in cfg.models.items():
        if m.diff_doc not in cache:
            cache[m.diff_doc] = _parse_doc(os.path.join(cfg.repo_root(), m.diff_doc), m.diff_doc)
        out[name] = dict(cache[m.diff_doc])
    return out


def _planner(cfg):
    for m in cfg.models.values():
        if m.module == "planner":
            return m
    return None


def booth_sentence(cfg):
    """The one-sentence claim of the Phase 1 count doc, verbatim (without the '> ' marker)."""
    planner = _planner(cfg)
    rel = planner.diff_doc if planner else DEFAULT_PLANNER_DOC
    _, text = _read_text(os.path.join(cfg.repo_root(), rel), rel)
    lines = text.splitlines()
    for i, l in enumerate(lines):
        if l.strip() == BOOTH_HEADING:
            quote = []
            for nxt in lines[i + 1:]:
                if nxt.startswith(">"):
                    quote.append(nxt[1:].lstrip(" "))
                elif quote:
                    break
                elif nxt.strip():
                    break
            if not quote:
                raise BackendDocError("%s: no '>' blockquote under '%s'" % (rel, BOOTH_HEADING))
            return " ".join(quote)
    raise BackendDocError("%s: no '%s' heading" % (rel, BOOTH_HEADING))


def plain_text(text):
    """text without the Markdown emphasis and code markers (** and `): a terminal shows them literally."""
    return text.replace("**", "").replace("`", "")


# ----------------------------------------------------------------------------------------------- demo screen
def _num(n):
    return "-" if n is None else str(n)


def _rc(entry):
    if entry is None or entry["raw"] is None:
        return "-"
    if entry["code"] is None:
        return str(entry["raw"])
    return "%s/%s" % (str(entry["raw"]), str(entry["code"]))


def _gather(cfg, ws_roots, names):
    items = []
    for m in _select(cfg, names):
        t = cfg.target(m.name)
        item = {"model": m, "url": t.url, "path": None, "stock": None, "sha": None, "rendered": None,
                "body": None, "counts": None, "error": None}
        try:
            path, text, sha = _read_stock(cfg, m, ws_roots)
        except StockNotFound as exc:
            item["error"] = str(exc)
        else:
            rendered = render(m, text, t.url, m.timeout_ms)
            item.update(path=path, stock=text, sha=sha, rendered=rendered,
                        body=diff_body(text, rendered), counts=diff_counts(text, rendered))
        items.append(item)
    return items


A_INTRO = ["Each module's stock parameter file gets the lines below. Every other line (comments, blank lines,",
           "$(var ...) substitutions) stays byte for byte. backend tensorrt = the stock file, unchanged."]


def _section_a_blocks(items, width=None):
    """The per-module blocks of section A (module header, diff lines, counts); blocks are separated by a blank line.

    width=None (the snapshot doc) leaves every line as it is; a width wraps the header and the error line at word
    boundaries. The diff lines are never wrapped: they are code, and a wrapped line would read as an extra line.
    """
    out = []
    for n, item in enumerate(items):
        m = item["model"]
        if n:
            out.append("")
        header = ("%s  handed over by: %s  integrated launch: %s"
                  % (m.name, m.launch_arg, "yes" if m.integrated else "replay only"))
        out.extend([header] if width is None else _flow(header, width, "    "))
        if item["error"]:
            err = "  (%s)" % item["error"]
            out.extend([err] if width is None else _flow(err, width, "    "))
            continue
        out.extend(item["body"])
        out.append("(%d removed, %d added)" % item["counts"])
        if m.timeout_draft:
            note = ("note: request_timeout_ms %d is an UNMEASURED DRAFT, a placeholder deadline that no measurement "
                    "session settled" % m.timeout_ms)
            out.extend([note] if width is None else _flow(note, width, "      "))
    return out


def _section_a(items, width=DOC_WIDTH):
    return (["A. WHAT YOU CHANGE TO SWITCH"] + _flow_block(A_INTRO, width, "   ") + [""]
            + _section_a_blocks(items, width))


def _section_b(items, costs, width=DOC_WIDTH):
    """Section B. The table rows are never wrapped; the legend and the sum lines are wrapped to width."""
    head = ["module", "H raw/code", "T tests", "B1 kept", "B2 ONNX RT"]
    rows = [head]
    for item in items:
        m = item["model"]
        c = costs[m.name]
        b2 = _num(c["B2"]["raw"]) if (c["B2"] and m.module == "planner") else "-"
        rows.append([m.name, _rc(c["H"]), _num(c["T"]["raw"]), _num(c["B1"]["raw"]) if c["B1"] else "-", b2])
    widths = [max(len(r[k]) for r in rows) for k in range(len(head))]
    table = []
    for n, r in enumerate(rows):
        cells = [r[0].ljust(widths[0])] + [r[k].rjust(widths[k]) for k in range(1, len(head))]
        table.append("  ".join(cells))
        if n == 0:
            table.append("  ".join("-" * w for w in widths))
    out = ["B. WHAT IT COST TO ADD THE tt BACKEND (one time, per node)"]
    out.extend(table)
    legend = ("H = node production code, raw lines / code lines (code drops blank and comment-only lines). "
              "T = tests and README section. B1 = TensorRT code of the node, NOT removed. "
              "B2 = the ONNX Runtime backend (planner only), the honest comparison for H.")
    if any(i["model"].module == "bevdet" for i in items):
        legend += (" The bevdet B1 is the package's own ROS glue; it has no TensorRT or CUDA code of its own"
                   " (docs/phase3/bevdet-backend-diff.md).")
    out.extend(_wrap(legend, width, "  ", margin=2))
    planner = _planner_name(items)
    shown = [costs[i["model"].name] for i in items]
    c_source = costs[planner] if planner else None
    c_raw = c_source["C"]["raw"] if c_source and c_source["C"] else None
    if c_raw is None:
        c_raw = max([c["C"]["raw"] or 0 for c in costs.values()] or [0])
    out.extend(_flow("C shared client autoware_tt_client: %s raw lines, written once" % str(c_raw), width))
    h_raw = sum(c["H"]["raw"] for c in shown)
    h_code = sum(c["H"]["code"] or 0 for c in shown)
    n = len(shown)
    if n == 1:
        sum_line = ("H of the module shown: %s / %s (raw / code; from the generated row above)"
                    % (str(h_raw), str(h_code)))
    else:
        sum_line = ("H over the %s modules: %s / %s (raw / code; arithmetic of the generated rows above)"
                    % (NUMBER_WORDS.get(n, str(n)), str(h_raw), str(h_code)))
    out.extend(_flow(sum_line, width))
    return out


def _planner_name(items):
    for item in items:
        if item["model"].module == "planner":
            return item["model"].name
    return None


def _caveats(cfg, items, costs):
    shown = [costs[i["model"].name] for i in items]
    out = ["The TensorRT code is not removed: B1 stays in place and still compiles.",
           "The server's Python (solver, postprocessing) is not counted."]
    p = _planner(cfg)
    pc = costs[p.name] if p else None
    if pc and pc["B2"] and pc["B2"]["raw"] is not None:
        out.append("Compare H with the ONNX Runtime backend (planner: %s vs %s raw lines), not with TensorRT."
                   % (str(pc["H"]["raw"]), str(pc["B2"]["raw"])))
    else:
        out.append("Compare H with the ONNX Runtime backend, not with TensorRT.")
    added = sorted(set(i["counts"][1] for i in items if i["counts"]))
    removed = sorted(set(i["counts"][0] for i in items if i["counts"]))
    if added:
        switch = "%d" % added[0] if len(added) == 1 else "%d to %d" % (added[0], added[-1])
        extra = ""
        if removed and removed[-1] > 0:
            extra = " (the planner also replaces %d)" % removed[-1]
        switch_text = "The switch is %s added lines per module%s" % (switch, extra)
    else:
        switch_text = "The switch is a handful of added lines per module"
    h_raws = [c["H"]["raw"] for c in shown]
    if min(h_raws) == max(h_raws):
        port = "the port is %s raw lines of production code for the module shown" % str(h_raws[0])
    else:
        port = "the port is %s to %s raw lines of production code per module" % (str(min(h_raws)), str(max(h_raws)))
    out.append("%s and %s. Both numbers belong on the same screen." % (switch_text, port))
    out.append("The CenterPoint and BEVDet verdicts rest on owner-revised acceptance criteria (PLAN.md:107).")
    drafts = ["%s %d ms" % (i["model"].name, i["model"].timeout_ms) for i in items if i["model"].timeout_draft]
    if drafts:
        out.append("The request deadline of %s is an unmeasured draft (placeholder), not a measured value."
                   % ", ".join(drafts))
    return out


def _section_c(cfg, items, costs, width=DOC_WIDTH):
    """Section C, wrapped at word boundaries to width: the sentence and every caveat are shown in full. The
    sentence is shown without its Markdown markers (this is a terminal); the snapshot doc keeps them."""
    out = ["C. THE SENTENCE FOR THE BOOTH"]
    planner = _planner_name(items)
    if planner is None and _planner(cfg) is not None:
        out.extend(_wrap("(This sentence is about the %s, which is not among the modules shown above.)"
                         % _planner(cfg).name, width, "  ", margin=2))
    out.extend(_wrap(plain_text(booth_sentence(cfg)), width, "  ", margin=2))
    out.append("")
    out.append("Read it with these caveats:")
    for c in _caveats(cfg, items, costs):
        out.extend(_wrap(c, width, "  - ", "    ", margin=4))
    return out


def snapshot_path(cfg):
    return os.path.join(cfg.repo_root(), *SNAPSHOT_REL.split("/"))


def _colorize(line, on):
    if not on:
        return line
    if line.startswith("+"):
        return "\x1b[32m%s\x1b[0m" % line
    if line.startswith("-"):
        return "\x1b[31m%s\x1b[0m" % line
    if line[:3] in ("A. ", "B. ", "C. ") or line.startswith("tt-autoware:") or re.match(r"^[a-z0-9-]+  handed over", line):
        return "\x1b[1m%s\x1b[0m" % line
    return line


def _parts(parts):
    """The requested parts as a tuple of "A", "B", "C" in screen order; ValueError for anything else."""
    if not parts:
        return PARTS
    want = set()
    for p in parts:
        key = str(p).strip().upper()
        if key not in PARTS:
            raise ValueError("unknown part '%s' (use a, b or c)" % p)
        want.add(key)
    return tuple(p for p in PARTS if p in want)


def demo_screen(cfg, ws_roots=None, width=100, color=False, models=None, parts=None):
    """The demo screen (see the module docstring). Returns text ending in a newline."""
    width = max(int(width), 20)
    shown = _parts(parts)
    items = _gather(cfg, ws_roots, models)
    if not any(i["path"] for i in items):
        snap = snapshot_path(cfg)
        if not os.path.isfile(snap):
            raise BackendDocError("no stock parameter file found under %s and the committed snapshot %s is missing"
                                  % (", ".join(_roots(cfg, ws_roots)), SNAPSHOT_REL))
        _, text = _read_text(snap, SNAPSHOT_REL)
        where = ", ".join(_roots(cfg, ws_roots))
        found = re.search(r"^Layout: (\S+)$", text, re.M)
        snap_layout = found.group(1) if found else None
        if snap_layout and snap_layout != cfg.layout:
            raise SnapshotMismatch(
                "no stock parameter file found under %s, and the committed snapshot %s is for layout %s, not %s: "
                "nothing to show for layout %s (%s; or write a snapshot of this layout with `demo-diff --layout %s "
                "--write-doc --out FILE` on a machine that has the workspace)"
                % (where, SNAPSHOT_REL, snap_layout, cfg.layout, cfg.layout, STOCK_HINT, cfg.layout))
        ignored = []
        if models:
            ignored.append("MODEL %s" % " ".join(models))
        if width != DOC_WIDTH:
            ignored.append("--width %d" % width)
        if shown != PARTS:
            ignored.append("--part %s" % ",".join(p.lower() for p in shown))
        note = ("%s SKIP live diff: no stock parameter file found under %s; showing the committed snapshot %s as it "
                "is (layout %s, all models, wrapped at %d columns)%s"
                % (PREFIX, where, SNAPSHOT_REL, snap_layout or "unknown", DOC_WIDTH,
                   ("; IGNORED: " + ", ".join(ignored)) if ignored else ""))
        return note + "\n" + text
    costs = parse_cost_tables(cfg)
    lines = _flow("tt-autoware: switching a module from TensorRT to the tt backend   (layout %s)" % cfg.layout, width)
    lines.extend(_flow(cfg.description, width, "") if cfg.description else [""])
    lines.extend(["=" * width, ""])
    builders = {"A": lambda: _section_a(items, width), "B": lambda: _section_b(items, costs, width),
                "C": lambda: _section_c(cfg, items, costs, width)}
    for n, part in enumerate(shown):
        if n:
            lines.extend(["", "-" * width])
        lines.extend(builders[part]())
    # last resort only: a line that cannot be wrapped (a diff line, a table row) is cut and ends in '...'
    lines = [_fit(_ascii(l), width) for l in lines]
    return "\n".join(_colorize(l, color) for l in lines) + "\n"


# ----------------------------------------------------------------------------------------------- snapshot doc
def _doc_text(cfg, ws_roots, asof):
    items = _gather(cfg, ws_roots, None)
    missing = [i["model"].name for i in items if i["error"]]
    if missing:
        raise StockNotFound("cannot render the snapshot: no stock parameter file for %s under %s; %s"
                            % (", ".join(missing), ", ".join(_roots(cfg, ws_roots)), STOCK_HINT))
    costs = parse_cost_tables(cfg)
    with open(cfg.path, "rb") as fh:
        ini_sha = _sha256(fh.read())[:12]
    try:
        ini_rel = os.path.relpath(cfg.path, cfg.repo_root())
        if ini_rel.startswith(".."):
            ini_rel = os.path.basename(cfg.path)
    except ValueError:
        ini_rel = os.path.basename(cfg.path)
    out = ["# Phase 4: backend switch diff (demo screen snapshot)", "",
           "This page is %s." % SNAPSHOT_HEADER, "",
           "It freezes the screen of `bin/autoware-tt demo-diff` for one layout, so the demo has something to show "
           "when no Autoware workspace is present. `bin/autoware-tt demo-diff --check %s` says whether it is stale."
           % SNAPSHOT_REL, "",
           "Layout: %s" % cfg.layout]
    if asof:
        out.append("As of: %s" % asof)
    out.extend(["", "## Inputs", "",
                "A change in any of these files changes the digests below and makes the check fail.", "",
                "| Input | Path | sha256 (first 12) |", "| --- | --- | --- |",
                "| layout and pins | `%s` | `%s` |" % (ini_rel, ini_sha)])
    for item in items:
        out.append("| stock parameter file, %s | `%s` | `%s` |" % (item["model"].name, item["model"].stock,
                                                                  item["sha"][:12]))
    seen = set()
    for item in items:
        c = costs[item["model"].name]
        if c["doc"] not in seen:
            seen.add(c["doc"])
            out.append("| count doc | `%s` | `%s` |" % (c["doc"], c["sha12"]))
    out.extend(["", "## A. What you change to switch", ""])
    out.append(" ".join(A_INTRO))
    out.extend(["", "```diff"])
    out.extend(_ascii(l) for l in _section_a_blocks(items))
    out.extend(["```", "", "## B. What it cost to add the tt backend", "", "```text"])
    out.extend(_ascii(l) for l in _section_b(items, costs, DOC_WIDTH)[1:])
    out.extend(["```", "", "## C. The sentence for the booth", ""])
    out.append("> " + _ascii(booth_sentence(cfg)))
    out.extend(["", "Read it with these caveats:", ""])
    out.extend("- " + _ascii(c) for c in _caveats(cfg, items, costs))
    return "\n".join(out) + "\n"


def write_doc(cfg, out_path, ws_roots=None, asof=None):
    """Write the deterministic snapshot to out_path (atomically); returns the text written."""
    text = _doc_text(cfg, ws_roots, asof)
    parent = os.path.dirname(os.path.abspath(out_path))
    os.makedirs(parent, exist_ok=True)
    _write_atomic(out_path, text.encode("utf-8"))
    return text


def check_doc(cfg, path, ws_roots=None):
    """True when the file at path equals a fresh render (for the layout and date recorded in it)."""
    try:
        with open(path, "rb") as fh:
            current = fh.read().decode("utf-8")
    except (OSError, UnicodeDecodeError):
        return False
    layout = re.search(r"^Layout: (\S+)$", current, re.M)
    asof = re.search(r"^As of: (.+)$", current, re.M)
    use = cfg
    if layout and layout.group(1) != cfg.layout:
        ttaw_config = _config_module()
        try:
            use = ttaw_config.load(config_path=cfg.path, layout=layout.group(1), environ=cfg.environ)
        except ttaw_config.ConfigError:
            return False
    return _doc_text(use, ws_roots, asof.group(1) if asof else None) == current


# ----------------------------------------------------------------------------------------------- command line
def _config_module():
    here = os.path.dirname(os.path.abspath(__file__))
    if here not in sys.path:
        sys.path.insert(0, here)
    import ttaw_config
    return ttaw_config


def _main(argv):
    ap = argparse.ArgumentParser(prog="ttaw_backend.py", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=("diff", "verify", "render", "costs", "demo", "write-doc", "check-doc"))
    ap.add_argument("args", nargs="*", help="MODEL names, or FILE for write-doc / check-doc")
    ap.add_argument("--layout")
    ap.add_argument("--config")
    ap.add_argument("--ws", action="append")
    ap.add_argument("--out")
    ap.add_argument("--width", type=int, default=100)
    ap.add_argument("--color", action="store_true")
    ap.add_argument("--part", action="append", choices=("a", "b", "c"), type=str.lower,
                    help="demo: show only this part of the screen (a = the 4-line diffs, b = what it cost, "
                         "c = the sentence for the booth); repeatable")
    ap.add_argument("--asof")
    opts = ap.parse_args(argv)
    ttaw_config = _config_module()
    try:
        cfg = ttaw_config.load(config_path=opts.config, layout=opts.layout)
        if opts.cmd in ("write-doc", "check-doc"):
            if len(opts.args) != 1:
                ap.error("%s needs exactly one FILE" % opts.cmd)
            if opts.cmd == "write-doc":
                write_doc(cfg, opts.args[0], opts.ws, opts.asof)
                print("%s wrote %s" % (PREFIX, opts.args[0]))
                return 0
            ok = check_doc(cfg, opts.args[0], opts.ws)
            print("%s %s %s" % (PREFIX, "PASS" if ok else "FAIL", "snapshot is current" if ok else "snapshot is stale"))
            return 0 if ok else 1
        if opts.cmd == "demo":
            sys.stdout.write(demo_screen(cfg, opts.ws, opts.width, opts.color, opts.args or None, opts.part))
            return 0
        if opts.cmd == "costs":
            for name, c in parse_cost_tables(cfg).items():
                print("%s doc=%s sha12=%s" % (name, c["doc"], c["sha12"]))
                for label in ("H", "T", "C", "B1", "B2"):
                    print("  %-2s %s" % (label, c[label]))
            return 0
        failed = 0
        names = opts.args or None
        if opts.cmd == "render":
            if not opts.out:
                ap.error("render needs --out DIR")
            meta = render_all(cfg, opts.out, names, opts.ws)
            for name, entry in meta["models"].items():
                print("%s wrote %s" % (PREFIX, entry["output"]))
            return 0
        for m in _select(cfg, names):
            item = _gather_one(cfg, m, opts.ws)
            if opts.cmd == "diff":
                print("\n".join(unified(item["stock"], item["rendered"], m.name)))
                continue
            notes = []
            found = verify(m, item["stock"], item["rendered"], notes=notes, url=item["url"], timeout_ms=m.timeout_ms)
            for n in notes:
                print("%s %s" % (PREFIX, n))
            for p in found:
                print("%s FAIL %s: %s" % (PREFIX, m.name, p))
            if not found:
                print("%s PASS %s: %d removed, %d added" % ((PREFIX, m.name) + diff_counts(item["stock"], item["rendered"])))
            failed += bool(found)
        return 1 if failed else 0
    except SnapshotMismatch as exc:
        print("%s ERROR %s" % (PREFIX, exc), file=sys.stderr)
        return 2
    except (RenderError, BackendDocError, ttaw_config.ConfigError) as exc:
        print("%s ERROR %s" % (PREFIX, exc), file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    sys.exit(_main(sys.argv[1:]))
