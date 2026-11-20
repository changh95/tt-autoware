#!/usr/bin/env bash
# count_backend_diff.sh - the changed-lines table of Phase 1 (docs/phase1/design.md 5.4, work item P1-8), computed from real diffs.
#
# The question it answers: what does it cost to give the Autoware Diffusion Planner node a server-backed `backend: tt`? The headline is row H,
# the node-side production code: a REAL diff of the patched planner package against the pinned one. Every other row is shown next to it so the
# number cannot be quoted without its context.
#
# USAGE
#   scripts/autoware/count_backend_diff.sh [--ws DIR] [--patch FILE] [--overlay DIR] [--base REF] [--out FILE|-] [--json FILE]
#     --ws DIR       staging workspace with the patched planner (default $TTAW_HOME/aw_ws_tt, see overlay_sync.sh); read only
#     --patch FILE   the tracked patch (default overlay/patches/0001-diffusion-planner-tt-backend.patch)
#     --overlay DIR  overlay directory (default overlay/ in this repository): the client package autoware_tt_client lives in overlay/src
#     --base REF     commit that holds the repository state BEFORE Phase 1 (default 482590a, "Phase 0: pin and verify ..."): rows G are the
#                    difference of the scripts against it
#     --out FILE     write the markdown report there (default docs/phase1/backend-diff.md); '-' = standard output only
#     --json FILE    also write every number as JSON
#   The report is also printed on standard output. Exit 0 only when every route agreement check passed; otherwise nothing is written.
#
# WHAT IS COUNTED
#   changed lines = lines added + lines removed in a real diff. Every figure comes in two kinds: RAW (every added or removed line) and CODE (blank
#   lines and comment-only lines dropped; C/C++ comments by a small lexer over the whole file, '#' comments for Python, shell, CMake, YAML and
#   Dockerfiles, XML comments for package.xml; Markdown and JSON only lose blank lines; a Python docstring counts as code), and each is shown with
#   and without `git diff -w` (whitespace-insensitive) so formatting churn is visible.
#   H1  new adapter files of the planner (tt_inference.hpp/.cpp)        H2  edits in existing production files (core, node, CMake, package.xml, schema)
#   H   = H1 + H2: the Autoware node, production code (the headline)    T   planner tests (test/**) and the planner README
#   C   the shared client package autoware_tt_client: source, tests, package files (its README is listed but not counted, as in design 5.4)
#   G   repository glue (not Autoware code): G1 staging workspace, build, provenance, simulator flags, derived image, this script;
#       G2 outage rehearsal and chip-window measurement helpers. Only the files named in G1_FILES / G2_FILES below are counted; the other scripts
#       that changed since --base (RViz, obstacle scenarios, logging simulator, ...) are listed in the report as NOT counted.
#   F   = H + T + C + G, the unabridged figure.
#   B1  baseline, NOT removed: the TensorRT backend files of the pinned planner (wc -l). B2 baseline: the ONNX Runtime backend files, the existing
#       precedent for "a second backend" (not compiled in this overlay). Shown for scale only: the honest comparison is H next to B2.
#   Not counted anywhere: the server's Python (solver, postprocessing), docs (docs/, PLAN.md, READMEs other than the planner's), build products.
#
# TWO ROUTES THAT MUST AGREE (else the script fails)
#   planner  route 1: `git diff --no-index` of the pinned package (git archive of the staging checkout's HEAD) against the staging checkout's
#            package directory, plus its --numstat;  route 2: `git apply --numstat` of the tracked patch, and the same diff for the pinned package
#            with the patch applied to a copy. Per file: added/removed (raw and -w) and code counts must be equal, and the file sets too.
#   client   overlay/src/autoware_tt_client against the copy synced into the staging checkout (overlay_sync.sh apply): the trees must be equal.
#   glue     `git diff --no-index` of the files at --base (git archive) against the working tree, against `git diff --numstat BASE` (tracked files)
#            or a line count (files not in the repository yet).
#   No git add / index change is used (new files are shown by diffing against /dev/null); the staging checkout and the repository are only read.
#
# REGENERATING   rows G1 include this script and the markdown report is derived data: run it again after any edit of a counted file, and
#   paste the table into docs/phase1/README.md ("Changed lines (P1-8)") together with the date.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=../env.sh
source "$SCRIPT_DIR/../env.sh"

usage() { sed -n '2,/^set -euo/p' "${BASH_SOURCE[0]}" | sed '$d' | sed 's/^# \{0,1\}//'; }
for a in "$@"; do case "$a" in -h|--help) usage; exit 0 ;; esac; done

export TTAW_HOME TTAW_REPO SCRIPT_DIR
exec python3 -I - "$@" <<'PYEOF'
import argparse, hashlib, io, json, os, re, shutil, subprocess, sys, tarfile, tempfile

REPO = os.environ["TTAW_REPO"]
TTAW_HOME = os.environ["TTAW_HOME"]
SCRIPT_DIR = os.environ["SCRIPT_DIR"]
PKG = "planning/autoware_diffusion_planner"
CLIENT = "autoware_tt_client"
IGNORED_PARTS = ("__pycache__",)
IGNORED_SUFFIX = (".pyc",)

# glue files (paths relative to the repository root); everything else that changed since --base is reported as "not counted"
G1_FILES = [
    "scripts/autoware/overlay_sync.sh", "scripts/autoware/build_overlay.sh", "scripts/autoware/overlay_check.py",
    "scripts/autoware/sim_common.sh", "scripts/autoware/run_planning_sim.sh", "scripts/autoware/make_tt_param.py",
    "scripts/autoware/test_sim_baseline_verdict.sh", "scripts/autoware/count_backend_diff.sh",
    "scripts/autoware/Dockerfile.derived", "scripts/autoware/build_derived_image.sh",
]
G2_FILES = [
    "scripts/autoware/outage_rehearsal.sh", "scripts/autoware/outage_recorder.py", "scripts/autoware/outage_analyze.py",
    "scripts/tt/dp_make_fixture_inputs.py", "scripts/tt/dp_wire_contract.py", "scripts/tt/dp_probe_latency_stats.py",
]
B1_FILES = [  # the TensorRT backend of the pinned planner (design 5.4 row B1)
    "src/inference/single_step_inference.cpp", "src/inference/multi_step_inference.cpp", "src/inference/utils.cpp",
    "include/autoware/diffusion_planner/inference/single_step_inference.hpp",
    "include/autoware/diffusion_planner/inference/multi_step_inference.hpp",
    "include/autoware/diffusion_planner/inference/utils.hpp",
]
B2_FILES = [  # the ONNX Runtime backend (row B2)
    "src/inference/onnxruntime_inference.cpp", "include/autoware/diffusion_planner/inference/onnxruntime_inference.hpp",
]


class Fail(Exception):
    pass


def git(args, cwd=None, ok=(0,), binary=False):
    p = subprocess.run(["git", "--no-pager"] + args, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if p.returncode not in ok:
        raise Fail("git %s failed (rc %d): %s" % (" ".join(args), p.returncode, p.stderr.decode(errors="replace").strip()))
    return p.stdout if binary else p.stdout.decode("utf-8", errors="replace")


def git_archive(repo, rev, paths, dest):
    """extract `git archive rev -- paths` of repo into dest (the repository itself is only read)"""
    os.makedirs(dest, exist_ok=True)
    data = git(["-C", repo, "archive", "--format=tar", rev, "--"] + paths, binary=True)
    with tarfile.open(fileobj=io.BytesIO(data)) as tf:
        for m in tf.getmembers():       # own repository, but never trust a path to leave dest
            if m.name.startswith("/") or ".." in m.name.split("/"):
                raise Fail("unsafe path in git archive: " + m.name)
        tf.extractall(dest)


# ------------------------------------------------------------------------------------------------ comment classification
def _ident(ch):
    return ch.isalnum() or ch == "_"


def lex_cpp(lines):
    """per line: 'b' blank, 'c' comment-only, 'k' code. State carries across lines (block comments, raw strings)."""
    res, state, raw_end = [], "N", ""
    for ln in lines:
        code = comment = False
        i, n = 0, len(ln)
        while i < n:
            if state == "B":
                comment = True
                j = ln.find("*/", i)
                if j < 0:
                    i = n
                else:
                    i, state = j + 2, "N"
                continue
            if state == "R":
                code = True
                j = ln.find(raw_end, i)
                if j < 0:
                    i = n
                else:
                    i, state = j + len(raw_end), "N"
                continue
            c = ln[i]
            if c.isspace():
                i += 1
                continue
            if ln.startswith("//", i):
                comment = True
                break
            if ln.startswith("/*", i):
                comment, state, i = True, "B", i + 2
                continue
            code = True
            if c == '"':
                k = i
                while k > 0 and _ident(ln[k - 1]):
                    k -= 1
                if ln[k:i] in ("R", "LR", "uR", "UR", "u8R"):
                    m = re.match(r'"([^()\\ \t]{0,16})\(', ln[i:])
                    if m:
                        raw_end, state, i = ")" + m.group(1) + '"', "R", i + m.end()
                        continue
                j = i + 1
                while j < n and ln[j] != '"':
                    j += 2 if ln[j] == "\\" else 1
                i = j + 1
            elif c == "'":
                k = i
                while k > 0 and (_ident(ln[k - 1]) or ln[k - 1] == "'"):
                    k -= 1
                if k < i and ln[k].isdigit():        # digit separator inside a numeric literal (1'000)
                    i += 1
                    continue
                j = i + 1
                while j < n and ln[j] != "'":
                    j += 2 if ln[j] == "\\" else 1
                i = j + 1
            else:
                i += 1
        res.append("b" if not ln.strip() else ("k" if code else "c"))
    return res


def lex_xml(lines):
    res, inc = [], False
    for ln in lines:
        code = False
        i, n = 0, len(ln)
        while i < n:
            if inc:
                j = ln.find("-->", i)
                if j < 0:
                    i = n
                else:
                    i, inc = j + 3, False
                continue
            if ln.startswith("<!--", i):
                inc, i = True, i + 4
                continue
            if not ln[i].isspace():
                code = True
            i += 1
        res.append("b" if not ln.strip() else ("k" if code else "c"))
    return res


def kind_of(path):
    b = os.path.basename(path)
    if b.endswith((".cpp", ".hpp", ".h", ".cc", ".cxx")):
        return "cpp"
    if b == "CMakeLists.txt" or b.endswith((".cmake", ".py", ".sh", ".yaml", ".yml")) or b.startswith("Dockerfile"):
        return "hash"
    if b.endswith(".xml"):
        return "xml"
    return "plain"


def split_lines(text):
    lines = text.split("\n")
    if lines and lines[-1] == "":
        lines.pop()
    return lines


def classify(path, text):
    lines = split_lines(text)
    k = kind_of(path)
    if k == "cpp":
        return lex_cpp(lines)
    if k == "xml":
        return lex_xml(lines)
    if k == "hash":
        return ["b" if not l.strip() else ("c" if l.strip().startswith("#") else "k") for l in lines]
    return ["b" if not l.strip() else "k" for l in lines]


def read_text(path):
    if path is None:
        return ""
    with open(path, "rb") as f:
        return f.read().decode("utf-8", errors="replace")


# ------------------------------------------------------------------------------------------------ diff measurement
HUNK = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")


def _diff_args(a, b, w, extra):
    return (["diff", "--no-index", "--no-ext-diff", "--no-textconv", "--no-color", "--no-renames"] + extra +
            (["-w"] if w else []) + ["--", a or "/dev/null", b or "/dev/null"])


def numstat(a, b, w=False):
    out = git(_diff_args(a, b, w, ["--numstat"]), ok=(0, 1)).strip()
    if not out:
        return (0, 0)
    ad, de = out.split("\n")[0].split("\t")[:2]
    if ad == "-":
        raise Fail("binary file in a counted diff: %s vs %s" % (a, b))
    return (int(ad), int(de))


def measure_pair(a, b, rel):
    """a, b = file paths (None = absent). returns {variant: (added, removed, code_added, code_removed)} for raw and -w"""
    old_cls = classify(rel, read_text(a))
    new_cls = classify(rel, read_text(b))
    res = {}
    for w in (False, True):
        ns = numstat(a, b, w)
        out = git(_diff_args(a, b, w, ["-U0"]), ok=(0, 1))
        adds, rems = [], []
        for line in out.split("\n"):
            m = HUNK.match(line)
            if not m:
                continue
            os_, oc = int(m.group(1)), int(m.group(2)) if m.group(2) is not None else 1
            nn, nc = int(m.group(3)), int(m.group(4)) if m.group(4) is not None else 1
            rems += range(os_, os_ + oc)
            adds += range(nn, nn + nc)
        if (len(adds), len(rems)) != ns:
            raise Fail("%s: hunk lines (+%d -%d) disagree with git --numstat (+%d -%d)%s" % (rel, len(adds), len(rems), ns[0], ns[1], " (-w)" if w else ""))
        if adds and max(adds) > len(new_cls) or rems and max(rems) > len(old_cls):
            raise Fail("%s: a hunk points beyond the end of the file" % rel)
        ca = sum(1 for n in adds if new_cls[n - 1] == "k")
        cr = sum(1 for n in rems if old_cls[n - 1] == "k")
        res["raw_w" if w else "raw"] = (ns[0], ns[1], ca, cr)
    return res


def list_files(root):
    out = []
    for d, dirs, names in os.walk(root):
        dirs[:] = sorted(x for x in dirs if x not in IGNORED_PARTS)
        for nme in sorted(names):
            if nme.endswith(IGNORED_SUFFIX):
                continue
            out.append(os.path.relpath(os.path.join(d, nme), root))
    return sorted(out)


def same_bytes(a, b):
    if a is None or b is None:
        return False
    with open(a, "rb") as fa, open(b, "rb") as fb:
        return fa.read() == fb.read()


class Rec:
    """one file: measured numbers"""
    def __init__(self, rel, group, status, m):
        self.rel, self.group, self.status = rel, group, status
        self.add, self.rem, self.cadd, self.crem = m["raw"]
        self.add_w, self.rem_w, self.cadd_w, self.crem_w = m["raw_w"]

    def key(self):
        return (self.add, self.rem, self.cadd, self.crem, self.add_w, self.rem_w, self.cadd_w, self.crem_w)


def agg(recs):
    r = dict(files=len(recs), add=0, rem=0, raw=0, raw_w=0, code=0, code_w=0)
    for x in recs:
        r["add"] += x.add
        r["rem"] += x.rem
        r["raw"] += x.add + x.rem
        r["raw_w"] += x.add_w + x.rem_w
        r["code"] += x.cadd + x.crem
        r["code_w"] += x.cadd_w + x.crem_w
    return r


def add_rows(*rows):
    out = dict(files=0, add=0, rem=0, raw=0, raw_w=0, code=0, code_w=0)
    for r in rows:
        for k in out:
            out[k] += r[k]
    return out


# ------------------------------------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser(prog="count_backend_diff.sh", add_help=False)
    ap.add_argument("--ws", default=os.path.join(TTAW_HOME, "aw_ws_tt"))
    ap.add_argument("--patch", default=None)
    ap.add_argument("--overlay", default=os.path.join(REPO, "overlay"))
    ap.add_argument("--base", default="482590a")
    ap.add_argument("--out", default=os.path.join(REPO, "docs", "phase1", "backend-diff.md"))
    ap.add_argument("--json", default=None)
    args = ap.parse_args()
    ws = os.path.realpath(args.ws)
    overlay = os.path.realpath(args.overlay)
    patch = os.path.realpath(args.patch or os.path.join(overlay, "patches", "0001-diffusion-planner-tt-backend.patch"))
    uni = os.path.join(ws, "src", "universe", "autoware_universe")
    if os.path.realpath(ws) == os.path.realpath(os.path.join(TTAW_HOME, "aw_ws")):
        raise Fail("--ws is the TensorRT baseline workspace: this script reads the staging workspace only")
    for p, what in ((uni + "/.git", "the staging checkout (run overlay_sync.sh init and apply)"), (patch, "the tracked patch")):
        if not os.path.exists(p):
            raise Fail("missing %s: %s" % (p, what))
    checks = []        # (name, detail) of every agreement check that passed

    def ok(name, detail=""):
        checks.append((name, detail))

    # ---- the pin
    head = git(["-C", uni, "rev-parse", "HEAD"]).strip()
    pin = ""
    with open(os.path.join(SCRIPT_DIR, "phase0.repos")) as f:
        flag = False
        for line in f:
            if line.startswith("  universe/autoware_universe:"):
                flag = True
            elif flag and "version:" in line:
                pin = line.split()[1]
                break
    if head != pin:
        raise Fail("the staging checkout is at %s, not at the pin %s" % (head, pin))
    patch_sha = hashlib.sha256(open(patch, "rb").read()).hexdigest()
    tmp = tempfile.mkdtemp(prefix="count_backend_diff.")
    try:
        if subprocess.run(["git", "-C", tmp, "rev-parse", "--git-dir"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode == 0:
            raise Fail("TMPDIR %s is inside a git repository: git apply would resolve paths against it; set TMPDIR elsewhere" % tmp)
        # ---------------------------------------------------------------------------------- planner: two routes
        pin_root, pat_root = os.path.join(tmp, "pin"), os.path.join(tmp, "patched")
        git_archive(uni, "HEAD", [PKG], pin_root)
        shutil.copytree(pin_root, pat_root, symlinks=True)
        r = subprocess.run(["git", "apply", "--binary", patch], cwd=pat_root, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        if r.returncode != 0:
            raise Fail("the tracked patch does not apply to the pinned package: " + r.stderr.decode(errors="replace").strip())
        ok("the tracked patch applies to the pristine pinned package", "git apply --binary on a copy of `git archive HEAD`")
        pin_d, co_d, pat_d = (os.path.join(pin_root, PKG), os.path.join(uni, PKG), os.path.join(pat_root, PKG))
        names = sorted(set(list_files(pin_d)) | set(list_files(co_d)) | set(list_files(pat_d)))

        def p(root, rel):
            f = os.path.join(root, rel)
            return f if os.path.isfile(f) else None

        def eq(x, y):          # None = absent file; two absent files are equal
            return (x is None and y is None) or (x is not None and y is not None and same_bytes(x, y))

        route1, route2, statuses = {}, {}, {}
        for rel in names:
            a, c, t = p(pin_d, rel), p(co_d, rel), p(pat_d, rel)
            if not eq(c, t):
                raise Fail("route disagreement on %s: the staging checkout and the pinned package with the patch applied differ; "
                           "run overlay_sync.sh export (or apply) so that the tracked patch equals the worktree" % rel)
            if eq(a, c):
                continue
            statuses[rel] = "new" if a is None else ("deleted" if c is None else "modified")
            route1[rel] = measure_pair(a, c, rel)
            route2[rel] = measure_pair(a, t, rel)
        ok("the staging checkout's package directory equals the pinned package with the patch applied", "%d files differ from the pin, same set and same bytes" % len(route1))
        ns_patch = {}
        for line in git(["apply", "--numstat", patch]).strip().split("\n"):
            ad, de, path = line.split("\t")
            if ad == "-":
                raise Fail("binary file in the patch: " + path)
            if not path.startswith(PKG + "/"):
                raise Fail("the patch touches a path outside %s: %s" % (PKG, path))
            ns_patch[path[len(PKG) + 1:]] = (int(ad), int(de))
        if set(ns_patch) != set(route1):
            raise Fail("file sets differ: patch %s, diff %s" % (sorted(set(ns_patch) ^ set(route1)), sorted(route1)))
        for rel in sorted(route1):
            m1, m2 = route1[rel], route2[rel]
            if m1 != m2:
                raise Fail("route 1 and route 2 disagree on %s: %s vs %s" % (rel, m1, m2))
            if tuple(m1["raw"][:2]) != ns_patch[rel]:
                raise Fail("git diff --numstat (+%d -%d) and git apply --numstat (+%d -%d) disagree on %s" % (m1["raw"][0], m1["raw"][1], ns_patch[rel][0], ns_patch[rel][1], rel))
        tot = [sum(v[0] for v in ns_patch.values()), sum(v[1] for v in ns_patch.values())]
        ok("route 1 (git diff --no-index, pin vs staging checkout) = route 2 (git apply --numstat of the patch; pin vs patched copy), raw, -w and code, per file",
           "%d files, +%d -%d = %d lines raw" % (len(ns_patch), tot[0], tot[1], tot[0] + tot[1]))
        recs_pl = []
        for rel in sorted(route1):
            prod = (rel.startswith(("src/", "include/")) or (rel.startswith("schema/") and rel.endswith(".json") and rel.count("/") == 1) or rel in ("CMakeLists.txt", "package.xml"))
            if prod:
                g = "H1" if statuses[rel] == "new" else "H2"
            elif rel.startswith("test/data/"):
                g = "T-data"
            elif rel.startswith("test/"):
                g = "T-tests"
            elif rel == "README.md":
                g = "T-readme"
            else:
                raise Fail("the patch changes %s, which is in no row of the table (production code, tests, README): extend count_backend_diff.sh or fix the patch" % rel)
            recs_pl.append(Rec(rel, g, statuses[rel], route1[rel]))

        # ---------------------------------------------------------------------------------- client: overlay/src vs the synced copy
        c_src, c_stage = os.path.join(overlay, "src", CLIENT), os.path.join(uni, "ttaw", CLIENT)
        if not os.path.isdir(c_src):
            raise Fail("missing " + c_src)
        if not os.path.isdir(c_stage):
            raise Fail("the client is not synced into the staging checkout (%s): run overlay_sync.sh apply" % c_stage)
        fa, fb = list_files(c_src), list_files(c_stage)
        if fa != fb:
            raise Fail("file sets of overlay/src/%s and the staging copy differ: %s" % (CLIENT, sorted(set(fa) ^ set(fb))))
        for rel in fa:
            if not same_bytes(os.path.join(c_src, rel), os.path.join(c_stage, rel)):
                raise Fail("%s differs between overlay/src and the staging copy: run overlay_sync.sh apply (overlay/src is the source of truth)" % rel)
        ok("overlay/src/%s equals the copy synced into the staging checkout" % CLIENT, "%d files, same bytes" % len(fa))
        recs_c = []
        for rel in fa:
            if rel.startswith(("src/", "include/")):
                g = "C-source"
            elif rel.startswith("test/"):
                g = "C-tests"
            elif rel in ("CMakeLists.txt", "package.xml"):
                g = "C-package"
            elif rel == "README.md":
                g = "C-readme"
            else:
                raise Fail("client file %s is in no row (source, tests, package files, README): extend count_backend_diff.sh" % rel)
            m1 = measure_pair(None, os.path.join(c_src, rel), rel)
            m2 = measure_pair(None, os.path.join(c_stage, rel), rel)
            if m1 != m2:
                raise Fail("client route disagreement on " + rel)
            wc = len(split_lines(read_text(os.path.join(c_src, rel))))
            if m1["raw"][0] != wc or m1["raw"][1] != 0:
                raise Fail("%s: git diff says +%d -%d, a line count says %d" % (rel, m1["raw"][0], m1["raw"][1], wc))
            recs_c.append(Rec(rel, g, "new", m1))
        ok("client: git diff against /dev/null = line count, for overlay/src and for the staging copy", "%d files" % len(recs_c))

        # ---------------------------------------------------------------------------------- glue: working tree vs --base
        base = git(["-C", REPO, "rev-parse", "--verify", "--quiet", args.base + "^{commit}"], ok=(0, 1)).strip()
        if not base:
            raise Fail("--base %s is not a commit of this repository" % args.base)
        base_subject = git(["-C", REPO, "log", "-1", "--format=%s", base]).strip()
        gfiles = G1_FILES + G2_FILES
        for rel in gfiles:
            if not os.path.isfile(os.path.join(REPO, rel)):
                raise Fail("glue file %s does not exist" % rel)
        at_base = set(git(["-C", REPO, "ls-tree", "-r", "--name-only", base, "--", "scripts"]).split("\n")) - {""}
        base_root = os.path.join(tmp, "base")
        if at_base:
            git_archive(REPO, base, ["scripts"], base_root)
        tracked = set(git(["-C", REPO, "ls-files", "--", "scripts"]).split("\n")) - {""}

        def glue_route_b(rel):
            if rel in tracked:
                out = git(["-C", REPO, "diff", "--numstat", "--no-renames", base, "--", rel]).strip()
                if not out:
                    return (0, 0)
                ad, de = out.split("\t")[:2]
                return (int(ad), int(de))
            return (len(split_lines(read_text(os.path.join(REPO, rel)))), 0)        # not in the repository yet: all lines are new

        recs_g = []
        for rel in gfiles:
            a = os.path.join(base_root, rel) if rel in at_base else None
            b = os.path.join(REPO, rel)
            m = measure_pair(a, b, rel)
            if tuple(m["raw"][:2]) != glue_route_b(rel):
                raise Fail("glue route disagreement on %s: git diff --no-index +%d -%d, git diff --numstat/line count +%d -%d" % (rel, m["raw"][0], m["raw"][1], *glue_route_b(rel)))
            recs_g.append(Rec(rel, "G1" if rel in G1_FILES else "G2", "new" if a is None else "modified", m))
        ok("glue: git diff --no-index (files at %s vs the working tree) = git diff --numstat %s / line count" % (base[:7], base[:7]), "%d files" % len(recs_g))
        # every other script that differs from --base: listed, not counted
        others = sorted((set(tracked) | set(os.path.relpath(os.path.join(d, n), REPO) for d, _, ns in os.walk(os.path.join(REPO, "scripts")) for n in ns
                                           if not n.endswith(IGNORED_SUFFIX) and not any(x in d for x in IGNORED_PARTS))) - set(gfiles))
        not_counted = []
        for rel in others:
            a = os.path.join(base_root, rel) if rel in at_base else None
            b = os.path.join(REPO, rel)
            if not os.path.isfile(b) or same_bytes(a, b):
                continue
            m = measure_pair(a, b, rel)
            not_counted.append((rel, "new" if a is None else "modified", m["raw"][0], m["raw"][1]))

        # ---------------------------------------------------------------------------------- baselines B1 / B2 (pinned files)
        def baseline(files):
            r = dict(files=len(files), raw=0, code=0, per={})
            for rel in files:
                text = read_text(os.path.join(pin_d, rel))
                n = len(split_lines(text))
                cd = sum(1 for x in classify(rel, text) if x == "k")
                r["raw"] += n
                r["code"] += cd
                r["per"][rel] = (n, cd)
            return r
        b1, b2 = baseline(B1_FILES), baseline(B2_FILES)

        # ---------------------------------------------------------------------------------- rows
        by = lambda recs, *groups: [x for x in recs if x.group in groups]
        H1, H2 = agg(by(recs_pl, "H1")), agg(by(recs_pl, "H2"))
        H = add_rows(H1, H2)
        T = agg(by(recs_pl, "T-tests", "T-data", "T-readme"))
        C = agg(by(recs_c, "C-source", "C-tests", "C-package"))
        C_readme = agg(by(recs_c, "C-readme"))
        G1, G2 = agg(by(recs_g, "G1")), agg(by(recs_g, "G2"))
        G = add_rows(G1, G2)
        F = add_rows(H, T, C, G)
        rows = {"H": H, "H1": H1, "H2": H2, "T": T, "C": C, "G": G, "G1": G1, "G2": G2, "F": F, "B1": b1, "B2": b2}

        write_report(args, rows, recs_pl, recs_c, recs_g, not_counted, C_readme, checks, dict(
            pin=pin, patch=patch, patch_sha=patch_sha, patch_lines=len(split_lines(read_text(patch))), uni=uni, base=base, base_subject=base_subject,
            c_src=c_src, b1=b1, b2=b2))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


# ------------------------------------------------------------------------------------------------ report
def fmt(n):
    return "{:,}".format(n)


def table_row(label, content, r, bold=False, baseline=False):
    b = "**" if bold else ""
    if baseline:
        return "| %s%s%s | %s | %d | - | - | %s%s%s | - | %s%s%s | - |" % (b, label, b, content, r["files"], b, fmt(r["raw"]), b, b, fmt(r["code"]), b)
    return "| %s%s%s | %s | %d | %s | %s | %s%s%s | %s | %s%s%s | %s |" % (
        b, label, b, content, r["files"], fmt(r["add"]), fmt(r["rem"]), b, fmt(r["raw"]), b, fmt(r["raw_w"]), b, fmt(r["code"]), b, fmt(r["code_w"]))


def write_report(args, rows, recs_pl, recs_c, recs_g, not_counted, c_readme, checks, meta):
    H, H1, H2, T, C, G, G1, G2, F, B1, B2 = (rows[k] for k in ("H", "H1", "H2", "T", "C", "G", "G1", "G2", "F", "B1", "B2"))
    out = []
    w = out.append
    w("# Phase 1: changed lines of the `tt` backend (generated)")
    w("")
    w("Generated by `scripts/autoware/count_backend_diff.sh` (design 5.4, work item P1-8); do not edit by hand, run the script again. Counts are real diffs:")
    w("added + removed lines. RAW counts every line, CODE drops blank and comment-only lines; `-w` columns ignore whitespace (`git diff -w`).")
    w("")
    w("| Input | Value |")
    w("| --- | --- |")
    w("| pinned `autoware_universe` (staging checkout HEAD, = `scripts/autoware/phase0.repos`) | `%s` |" % meta["pin"])
    w("| tracked patch | `overlay/patches/%s`, %s lines, sha256 `%s` |" % (os.path.basename(meta["patch"]), fmt(meta["patch_lines"]), meta["patch_sha"][:12]))
    w("| client package | `overlay/src/%s` (equal to the copy synced into the staging checkout) |" % CLIENT)
    w("| repository state before Phase 1 (rows G) | `%s` %s |" % (meta["base"][:7], meta["base_subject"]))
    w("")
    w("## Table")
    w("")
    w("| Row | Content | Files | Added | Removed | Raw | Raw -w | Code | Code -w |")
    w("| --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    w(table_row("H", "**Autoware node, production code** (adapter + edits to existing planner files)", H, bold=True))
    w(table_row("H1", "new adapter files (`tt_inference.hpp`, `tt_inference.cpp`)", H1))
    w(table_row("H2", "edits in existing files (core, node, CMake, package.xml, schema)", H2))
    w(table_row("T", "planner tests (`test/**`) and the planner README section", T))
    w(table_row("C", "shared client `autoware_tt_client`: source, tests, package files (reusable by later modules)", C))
    w(table_row("G", "repository glue, not Autoware code (G1 + G2)", G))
    w(table_row("G1", "staging workspace, build, provenance, simulator flags, derived image, this script", G1))
    w(table_row("G2", "outage rehearsal and chip-window measurement helpers", G2))
    w(table_row("F", "full count: H + T + C + G", F, bold=True))
    w(table_row("B1", "baseline, **NOT removed**: TensorRT backend files of the pinned planner (`wc -l`)", B1, baseline=True))
    w(table_row("B2", "baseline: ONNX Runtime backend files (`wc -l`), the precedent for a second backend; not compiled in this overlay", B2, baseline=True))
    w("")
    w("Rows C, G and the new files of H1 and T are all-new files, so their `-w` columns equal the raw ones. The two client JSON fixtures are one line each.")
    w("The client README (%s raw lines, %s code) is listed in the per-file table and is not part of C (design 5.4 names source, tests and package files); the planner README section is part of T." %
       (fmt(c_readme["raw"]), fmt(c_readme["code"])))
    w("")
    w("## The sentence for the booth")
    w("")
    w("> **In the Autoware node, giving the Diffusion Planner a server-backed `backend: tt` took %s changed lines of production code** (%s added, %s removed; %s without blank and comment-only lines): "
      "%s lines in one new adapter file pair and %s lines of edits to existing planner files. **The TensorRT backend code is not removed** (%s lines of it stay in place and still compile). "
      "**The server's Python (solver, postprocessing) is not counted.** Tests (%s), the shared client library (%s) and repository glue (%s) are listed next to it, full count %s." %
      (fmt(H["raw"]), fmt(H["add"]), fmt(H["rem"]), fmt(H["code"]), fmt(H1["raw"]), fmt(H2["raw"]), fmt(B1["raw"]), fmt(T["raw"]), fmt(C["raw"]), fmt(G["raw"]), fmt(F["raw"])))
    w("")
    w("The comparison that is honest is H next to B2: %s lines (%s code) for the server-backed `tt` backend in this node against %s lines (%s code) for the existing ONNX Runtime backend. "
      "H is not a fraction of B1: B1 is shown for scale and nothing was deleted from it." % (fmt(H["raw"]), fmt(H["code"]), fmt(B2["raw"]), fmt(B2["code"])))
    w("")
    w("## Route agreement (the script fails and writes nothing unless all of these hold)")
    w("")
    for name, detail in checks:
        w("- PASS: %s%s" % (name, " (%s)" % detail if detail else ""))
    w("")

    def per_file(title, recs, extra=""):
        w("## " + title)
        w("")
        if extra:
            w(extra)
            w("")
        w("| File | Row | Status | Added | Removed | Raw | Raw -w | Code | Code -w |")
        w("| --- | --- | --- | --- | --- | --- | --- | --- | --- |")
        for x in recs:
            w("| `%s` | %s | %s | %s | %s | %s | %s | %s | %s |" % (x.rel, x.group, x.status, fmt(x.add), fmt(x.rem), fmt(x.add + x.rem), fmt(x.add_w + x.rem_w),
                                                                    fmt(x.cadd + x.crem), fmt(x.cadd_w + x.crem_w)))
        w("")

    per_file("Per file: planner patch (paths below `%s/`)" % PKG, recs_pl)
    per_file("Per file: client package (all new, paths below `overlay/src/%s/`)" % CLIENT, recs_c)
    per_file("Per file: glue (working tree against `%s`)" % meta["base"][:7], recs_g,
             "Only the files named in the script are counted. G1 = %s. G2 = %s." % (", ".join("`%s`" % os.path.basename(x) for x in G1_FILES), ", ".join("`%s`" % os.path.basename(x) for x in G2_FILES)))
    w("## Scripts that differ from `%s` and are NOT counted" % meta["base"][:7])
    w("")
    w("Changed since the base commit but not named in the script's G1/G2 lists, so in no row (at the time of writing: the RViz session, obstacle scenarios, the logging simulator, map helpers). "
      "A new script that belongs to the backend work has to be added to G1_FILES or G2_FILES.")
    w("")
    if not_counted:
        w("| File | Status | Added | Removed |")
        w("| --- | --- | --- | --- |")
        for rel, st, ad, de in not_counted:
            w("| `%s` | %s | %s | %s |" % (rel, st, fmt(ad), fmt(de)))
    else:
        w("(none)")
    w("")
    w("## Baseline files (rows B1 and B2, pinned planner, `wc -l` and code lines)")
    w("")
    w("| File | Row | Lines | Code |")
    w("| --- | --- | --- | --- |")
    for row, r in (("B1", B1), ("B2", B2)):
        for rel, (n, cd) in r["per"].items():
            w("| `%s` | %s | %s | %s |" % (rel, row, fmt(n), fmt(cd)))
    w("")
    w("## Method and limits")
    w("")
    w("- Raw and -w counts are git's own (`--numstat`); CODE classifies each added line in the patched file and each removed line in the pinned file (a lexer for C/C++, see the script header). "
      "A Python docstring counts as code. Both are conventions, not facts about the code.")
    w("- H counts only what the patch changes in `%s` (the `schema`, `CMakeLists.txt` and `package.xml` edits are in H2); nothing outside it is in H." % PKG)
    w("- G counts the glue files named in the script; the script itself is in G1, so any edit of it changes the table: regenerate after the last edit.")
    w("- The count is lines changed in this repository. It says nothing about whether the TT trajectory equals the TensorRT one (Phase 2) or about the effort of the server's Python.")
    w("")
    text = "\n".join(out)
    sys.stdout.write(text)
    if args.out != "-":
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w") as f:
            f.write(text)
        sys.stderr.write("[count_backend_diff] wrote %s\n" % args.out)
    if args.json:
        with open(args.json, "w") as f:
            json.dump({"rows": rows, "pin": meta["pin"], "patch_sha256": meta["patch_sha"], "base": meta["base"],
                       "files": {"planner": [vars(x) for x in recs_pl], "client": [vars(x) for x in recs_c], "glue": [vars(x) for x in recs_g]}}, f, indent=1)
        sys.stderr.write("[count_backend_diff] wrote %s\n" % args.json)


try:
    main()
except Fail as e:
    sys.stderr.write("count_backend_diff.sh: %s\n" % e)
    sys.exit(1)
PYEOF
