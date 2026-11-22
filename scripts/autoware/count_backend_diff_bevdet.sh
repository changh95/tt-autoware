#!/usr/bin/env bash
# count_backend_diff_bevdet.sh - the changed-lines table of the BEVDet `backend: tt` (Phase 3c), computed from real diffs, the way count_backend_diff_yolox.sh counted
# YOLOX. A NEW file (a copy of the YOLOX script with the package, the file lists and the texts changed): the older scripts stay as they are.
#
# The question: what does it cost to give the Autoware BEVDet node a server-backed `backend: tt`? The headline is row H, the node-side production
# code: a REAL diff of the patched package against the pinned one (universe 9ceaccf). Row B1 is the scale of what is NOT removed: the BEVDet package itself has NO TensorRT/CUDA
# code of its own (856 lines of ROS glue in src/ + include/ of the pinned package, all of it kept); the TensorRT/CUDA code is in the external vendor library bevdet_vendor 0.2.1,
# which the TT backend leaves in place and does not call. Row B1 therefore counts the vendor source (labelled as such: the booth sentence needs the qualifier) when a checkout of
# tag 0.2.1 is at --vendor-src, plus the package's own glue.
#
# USAGE
#   scripts/autoware/count_backend_diff_bevdet.sh [--ws DIR] [--patch FILE] [--base REF] [--vendor-src DIR] [--out FILE|-] [--json FILE]
#     --ws DIR      staging workspace with the patched BEVDet package (default $TTAW_HOME/aw_ws_tt); read only
#     --patch FILE  the tracked patch (default overlay/patches/0004-bevdet-tt-backend.patch)
#     --base REF    commit of THIS repository that holds the glue scripts BEFORE Phase 3c (default 1939d2e, the Phase 3c recon commit: the Phase 3c work was committed in e42f72a, so
#                   a default of HEAD would count every glue file as unchanged; the script fails when a named glue file has no diff against the base)
#     --vendor-src DIR   checkout of bevdet_vendor tag 0.2.1 for row B1 (default $TTAW_HOME/tmp/p3c/vendor_src/bevdet_vendor-0.2.1; the row is left out when it is missing)
#     --out FILE    markdown report (default docs/phase3/bevdet-backend-diff.md); '-' = standard output only
#     --json FILE   also write every number as JSON
#   Exit 0 only when both routes agree for every file; otherwise nothing is written.
#
# ROWS (changed lines = added + removed, RAW and CODE = without blank and comment-only lines; both also with git diff -w)
#   H1 new adapter files tt_backend.hpp/.cpp      H2 edits in existing production files (bevdet_node.cpp/.hpp, CMakeLists.txt, package.xml)
#   H  = H1 + H2: the Autoware node, production code (the headline)       T  tests (test/**: gtest, fake server, fixtures, generator) and the README
#   C  autoware_tt_client: unchanged by Phase 3c (overlay/src/autoware_tt_client against --base)
#   G  repository glue, not Autoware code: G1 build / patch tooling (overlay_sync.sh edit, build_bevdet_node.sh, make_tt_bevdet_param.py and its test, bevdet_abi_check.sh, this script);
#      G2 the plumbing harness (bevdet_stub_server.py, bevdet_node_plumbing.sh). Only the files named below are counted (the comparison harness of the later lanes is theirs).
#   F  = H + T + C + G.       B1 baseline, NOT removed: the package's own ROS glue (wc -l) and, labelled as the vendor's, the TensorRT/CUDA source of bevdet_vendor 0.2.1
# TWO ROUTES THAT MUST AGREE: per file, `git diff --no-index --numstat` of the pinned package (git archive of the staging checkout's HEAD) against the
#   worktree, and `git apply --numstat` of the tracked patch; the file sets must be equal. The staging checkout and the repository are only read.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=../env.sh
source "$SCRIPT_DIR/../env.sh"
for a in "$@"; do case "$a" in -h|--help) sed -n '2,/^set -euo/p' "${BASH_SOURCE[0]}" | sed '$d' | sed 's/^# \{0,1\}//'; exit 0 ;; esac; done
export TTAW_HOME TTAW_REPO SCRIPT_DIR
exec python3 -I - "$@" <<'PYEOF'
import argparse, io, json, os, re, subprocess, sys, tarfile, tempfile

REPO, HOME, SD = os.environ["TTAW_REPO"], os.environ["TTAW_HOME"], os.environ["SCRIPT_DIR"]
PKG = "perception/autoware_tensorrt_bevdet"
H1 = ["include/autoware/tensorrt_bevdet/tt_backend.hpp", "src/tt_backend.cpp"]
H2 = ["src/bevdet_node.cpp", "include/autoware/tensorrt_bevdet/bevdet_node.hpp", "CMakeLists.txt", "package.xml"]
T_PREFIX, T_FILES = "test/", ["README.md"]
G1 = ["scripts/autoware/overlay_sync.sh", "scripts/autoware/build_bevdet_node.sh", "scripts/autoware/make_tt_bevdet_param.py", "scripts/autoware/test_make_tt_bevdet_param.py", "scripts/autoware/bevdet_abi_check.sh",
      "scripts/autoware/count_backend_diff_bevdet.sh"]
G2 = ["scripts/autoware/bevdet_stub_server.py", "scripts/autoware/bevdet_node_plumbing.sh"]
# B1: the package's own files (ROS glue, no TensorRT/CUDA code of its own) and, from --vendor-src, the vendor's TensorRT/CUDA source
B1 = ["src/bevdet_node.cpp", "src/ros_utils.cpp", "src/marker_utils.cpp", "include/autoware/tensorrt_bevdet/bevdet_node.hpp", "include/autoware/tensorrt_bevdet/ros_utils.hpp",
      "include/autoware/tensorrt_bevdet/marker_utils.hpp"]
VENDOR_FILES = ["src/bevdet.cpp", "src/postprocess.cu", "src/preprocess.cu", "src/iou3d_nms.cu", "src/data.cpp"]
SHARED = ["src/bevdet_node.cpp", "include/autoware/tensorrt_bevdet/bevdet_node.hpp", "CMakeLists.txt", "package.xml"]
IGNORED = ("__pycache__",)
PHASE3C_BASE = "1939d2e"  # the last commit before the Phase 3c glue (e42f72a); review finding F9 of the F1 fix pass: the default used to be HEAD


class Fail(Exception):
    pass


def git(args, cwd=None, ok=(0,), binary=False):
    p = subprocess.run(["git", "--no-pager"] + args, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if p.returncode not in ok:
        raise Fail("git %s failed (rc %d): %s" % (" ".join(args), p.returncode, p.stderr.decode(errors="replace").strip()))
    return p.stdout if binary else p.stdout.decode("utf-8", errors="replace")


def lex_cpp(lines):
    """per line 'b' blank, 'c' comment only, 'k' code; comments, strings, char literals and raw strings carry across lines"""
    res, state, raw_end = [], "N", ""
    for ln in lines:
        code = comment = False
        i, n = 0, len(ln)
        while i < n:
            if state == "B":
                comment = True
                j = ln.find("*/", i)
                i, state = (n, "B") if j < 0 else (j + 2, "N")
                continue
            if state == "R":
                code = True
                j = ln.find(raw_end, i)
                i, state = (n, "R") if j < 0 else (j + len(raw_end), "N")
                continue
            c = ln[i]
            if c.isspace():
                i += 1
            elif ln.startswith("//", i):
                comment, i = True, n
            elif ln.startswith("/*", i):
                comment, state, i = True, "B", i + 2
            elif c == "R" and ln.startswith('R"', i) and "(" in ln[i:]:
                d = ln[i + 2:ln.index("(", i)]
                code, state, raw_end, i = True, "R", ")" + d + '"', ln.index("(", i) + 1
            elif c in "\"'":
                code, j = True, i + 1
                while j < n and ln[j] != c:
                    j += 2 if ln[j] == "\\" else 1
                i = j + 1
            else:
                code, i = True, i + 1
        res.append("k" if code else ("c" if comment else "b"))
    return res


def lex_hash(lines):
    return ["b" if not l.strip() else ("c" if l.lstrip().startswith("#") else "k") for l in lines]


def lex_xml(lines):
    return ["b" if not l.strip() else ("c" if l.strip().startswith("<!--") and l.strip().endswith("-->") else "k") for l in lines]


def lex_plain(lines):
    return ["b" if not l.strip() else "k" for l in lines]


def classify(path, lines):
    base = os.path.basename(path)
    if base.endswith((".cpp", ".hpp", ".cu", ".h")):
        return lex_cpp(lines)
    if base.endswith((".py", ".sh", ".yaml", ".yml", ".txt")) or base == "CMakeLists.txt":
        return lex_hash(lines)
    if base.endswith(".xml"):
        return lex_xml(lines)
    return lex_plain(lines)        # json, markdown


def read_lines(path):
    if not path or not os.path.exists(path):
        return []
    with open(path, encoding="utf-8", errors="replace") as f:
        text = f.read()
    return text.split("\n")[:-1] if text.endswith("\n") else text.split("\n")


def diff_counts(old, new, rel, w=False):
    """added, removed (raw), added/removed code lines of one file pair, from `git diff --no-index -U0` (old or new may be None)"""
    a, b = old or "/dev/null", new or "/dev/null"
    args = ["diff", "--no-index", "--no-color", "-U0"] + (["-w"] if w else []) + ["--", a, b]
    out = git(args, ok=(0, 1))
    ol, nl = read_lines(old), read_lines(new)
    oc, nc = classify(rel, ol), classify(rel, nl)
    add = rem = addc = remc = 0
    for m in re.finditer(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@", out, re.M):
        o0, on, n0, nn = int(m.group(1)), int(m.group(2) or 1), int(m.group(3)), int(m.group(4) or 1)
        rem += on
        add += nn
        remc += sum(1 for k in range(on) if 0 <= o0 - 1 + k < len(oc) and oc[o0 - 1 + k] == "k")
        addc += sum(1 for k in range(nn) if 0 <= n0 - 1 + k < len(nc) and nc[n0 - 1 + k] == "k")
    return add, rem, addc, remc


def main():
    ap = argparse.ArgumentParser(description="BEVDet backend tt changed lines")
    ap.add_argument("--ws", default=os.path.join(HOME, "aw_ws_tt"))
    ap.add_argument("--patch", default=os.path.join(REPO, "overlay/patches/0004-bevdet-tt-backend.patch"))
    ap.add_argument("--base", default=PHASE3C_BASE)
    ap.add_argument("--out", default=os.path.join(REPO, "docs/phase3/bevdet-backend-diff.md"))
    ap.add_argument("--vendor-src", default=os.path.join(HOME, "tmp/p3c/vendor_src/bevdet_vendor-0.2.1"))
    ap.add_argument("--json")
    args = ap.parse_args()
    uni = os.path.join(args.ws, "src/universe/autoware_universe")
    work = os.path.join(uni, PKG)
    if not os.path.isdir(work) or not os.path.isfile(args.patch):
        raise Fail("need %s and %s" % (work, args.patch))
    tmp = tempfile.mkdtemp(prefix="bevdet_count_")
    pin = os.path.join(tmp, "pin")
    os.makedirs(pin)
    data = git(["-C", uni, "archive", "--format=tar", "HEAD", "--", PKG], binary=True)
    with tarfile.open(fileobj=io.BytesIO(data)) as tf:
        for m in tf.getmembers():
            if m.name.startswith("/") or ".." in m.name.split("/"):
                raise Fail("unsafe path in git archive: " + m.name)
        tf.extractall(pin)
    head = git(["-C", uni, "rev-parse", "HEAD"]).strip()

    def files(root):
        out = set()
        for d, _, fs in os.walk(root):
            for f in fs:
                rel = os.path.relpath(os.path.join(d, f), root)
                if not any(p in rel.split(os.sep) for p in IGNORED) and not rel.endswith(".pyc"):
                    out.add(rel)
        return out

    pin_files, work_files = files(os.path.join(pin, PKG)), files(work)
    changed = {}
    for rel in sorted(pin_files | work_files):
        o = os.path.join(pin, PKG, rel) if rel in pin_files else None
        n = os.path.join(work, rel) if rel in work_files else None
        if o and n and open(o, "rb").read() == open(n, "rb").read():
            continue
        raw = diff_counts(o, n, rel)
        w = diff_counts(o, n, rel, w=True)
        changed[rel] = {"added": raw[0], "removed": raw[1], "code": raw[2] + raw[3], "w_raw": w[0] + w[1], "w_code": w[2] + w[3], "new": o is None}
    # route 2: git apply --numstat of the tracked patch
    r2 = {}
    for ln in git(["-C", uni, "apply", "--numstat", args.patch]).splitlines():
        a, r, p = ln.split("\t")
        r2[p[len(PKG) + 1:] if p.startswith(PKG + "/") else p] = (int(a), int(r))
    r1 = {k: (v["added"], v["removed"]) for k, v in changed.items()}
    if r1 != r2:
        raise Fail("the two routes disagree:\nroute 1 (git diff --no-index): %s\nroute 2 (git apply --numstat of the patch): %s" % (sorted(r1.items()), sorted(r2.items())))

    def row(names, prefix=None):
        sel = [k for k in changed if k in names or (prefix and k.startswith(prefix))]
        agg = lambda key: sum(changed[k][key] for k in sel)
        return {"files": len(sel), "added": agg("added"), "removed": agg("removed"), "raw": agg("added") + agg("removed"), "code": agg("code"),
                "w_raw": agg("w_raw"), "w_code": agg("w_code"), "names": sorted(sel)}

    rows = {"H1": row(H1), "H2": row(H2), "T": row(T_FILES, T_PREFIX)}
    seen = set(rows["H1"]["names"]) | set(rows["H2"]["names"]) | set(rows["T"]["names"])
    if seen != set(changed):
        raise Fail("changed files that no row counts: %s" % sorted(set(changed) - seen))
    rows["H"] = {k: rows["H1"][k] + rows["H2"][k] for k in ("files", "added", "removed", "raw", "code", "w_raw", "w_code")}

    # C: the client is untouched by Phase 3 (the working tree against --base)
    cd = git(["-C", REPO, "diff", "--numstat", args.base, "--", "overlay/src/autoware_tt_client"]).strip()
    rows["C"] = {"raw": sum(int(a) + int(r) for a, r, _ in (l.split("\t") for l in cd.splitlines())) if cd else 0, "files": len(cd.splitlines()) if cd else 0}

    def glue(names):
        tot = {"files": 0, "raw": 0, "code": 0, "detail": []}
        for rel in names:
            p = os.path.join(REPO, rel)
            if not os.path.exists(p):
                raise Fail("the glue file %s named in this script does not exist" % rel)
            tracked = subprocess.run(["git", "-C", REPO, "cat-file", "-e", args.base + ":" + rel], stderr=subprocess.DEVNULL).returncode == 0
            if tracked:
                old = os.path.join(tmp, "old_" + rel.replace("/", "_"))
                with open(old, "wb") as f:
                    f.write(git(["-C", REPO, "show", args.base + ":" + rel], binary=True))
                a, r, ac, rc = diff_counts(old, p, rel)
                kind = "edited"
            else:
                a, r, ac, rc = diff_counts(None, p, rel)
                kind = "new"
            if a + r == 0:
                raise Fail("the glue file %s has no diff against --base %s (a base that already holds the Phase 3c work?)" % (rel, args.base))
            if a + r:
                tot["files"] += 1
                tot["raw"] += a + r
                tot["code"] += ac + rc
                tot["detail"].append((rel, kind, a + r, ac + rc))
        return tot

    rows["G1"], rows["G2"] = glue(G1), glue(G2)
    rows["F"] = {"raw": rows["H"]["raw"] + rows["T"]["raw"] + rows["C"]["raw"] + rows["G1"]["raw"] + rows["G2"]["raw"],
                 "code": rows["H"]["code"] + rows["T"]["code"] + rows["G1"]["code"] + rows["G2"]["code"]}
    wc = lambda names: {n: len(read_lines(os.path.join(pin, PKG, n))) for n in names}
    b1, shared = wc(B1), wc(SHARED)
    rows["B1"] = {"files": len(b1), "raw": sum(b1.values()), "detail": b1}
    # the vendor's TensorRT / CUDA source (not part of the package, not removed by the patch, not called under tt)
    vend = {}
    vsrc = args.vendor_src
    if os.path.isdir(os.path.join(vsrc, "src")):
        for d in ("src", "include"):
            for dp, _, fs in os.walk(os.path.join(vsrc, d)):
                for f in fs:
                    p = os.path.join(dp, f)
                    vend[os.path.relpath(p, vsrc)] = len(read_lines(p))
    rows["V"] = {"files": len(vend), "raw": sum(vend.values()),
                 "engine_files": {k: vend.get(k, 0) for k in VENDOR_FILES}, "engine_raw": sum(vend.get(k, 0) for k in VENDOR_FILES)}
    rows["shared"] = shared

    def cell(r, key="raw"):
        return "%d" % r[key]

    lines = ["# BEVDet `backend: tt`: changed lines (generated by `scripts/autoware/count_backend_diff_bevdet.sh`)", "",
             "Pinned universe `%s`; patch `%s` (%d files); worktree `%s`; glue base `%s`. Changed lines = added + removed in a real diff, "
             "RAW or CODE (blank and comment-only lines dropped); `-w` = `git diff -w`. Two routes agree for every file: "
             "`git diff --no-index --numstat` of the pinned package against the worktree, and `git apply --numstat` of the tracked patch." % (
                 head[:12], os.path.basename(args.patch), len(changed), work, args.base), "",
             "| Row | Content | Files | Added | Removed | Raw | Code | Raw -w | Code -w |", "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    desc = {"H1": "new adapter files (`tt_backend.hpp`, `src/tt_backend.cpp`)",
            "H2": "edits in existing production files (`bevdet_node.cpp`/`.hpp`, CMakeLists.txt, package.xml)",
            "T": "tests (gtest, fake server, fixtures, generator) and README section"}
    # (the package has no schema/ directory and no parameter file is shipped: nothing of either kind is edited)
    for k in ("H1", "H2"):
        r = rows[k]
        lines.append("| %s | %s | %d | %d | %d | %d | %d | %d | %d |" % (k, desc[k], r["files"], r["added"], r["removed"], r["raw"], r["code"], r["w_raw"], r["w_code"]))
    r = rows["H"]
    lines.append("| **H** | **Autoware node, production code (H1 + H2)** | %d | %d | %d | **%d** | **%d** | %d | %d |" % (r["files"], r["added"], r["removed"], r["raw"], r["code"], r["w_raw"], r["w_code"]))
    r = rows["T"]
    lines.append("| T | %s | %d | %d | %d | %d | %d | %d | %d |" % (desc["T"], r["files"], r["added"], r["removed"], r["raw"], r["code"], r["w_raw"], r["w_code"]))
    lines.append("| C | `autoware_tt_client` (unchanged by Phase 3c) | %d | | | %d | | | |" % (rows["C"]["files"], rows["C"]["raw"]))
    for k, label in (("G1", "glue: build / patch tooling (overlay_sync.sh, build_bevdet_node.sh, make_tt_bevdet_param.py + test, bevdet_abi_check.sh, this script)"),
                     ("G2", "glue: the plumbing harness (the stub server, bevdet_node_plumbing.sh); the comparison harness of the later lanes is not counted here")):
        r = rows[k]
        lines.append("| %s | %s | %d | | | %d | %d | | |" % (k, label, r["files"], r["raw"], r["code"]))
    lines.append("| F | H + T + C + G | | | | %d | %d | | |" % (rows["F"]["raw"], rows["F"]["code"]))
    lines.append("| B1 | baseline, NOT removed: the pinned package's own source (`wc -l`, %d files): **ROS glue only, no TensorRT/CUDA code of its own** | %d | | | %d | | | |" % (rows["B1"]["files"], rows["B1"]["files"], rows["B1"]["raw"]))
    if rows["V"]["files"]:
        lines.append("| V | the VENDOR's TensorRT/CUDA source (`bevdet_vendor` 0.2.1, `src/` + `include/`, `wc -l`, %d files; %d lines in `bevdet.cpp`, `postprocess.cu`, `preprocess.cu`, `iou3d_nms.cu`, `data.cpp`): kept, not called under tt | %d | | | %d | | | |" % (
            rows["V"]["files"], rows["V"]["engine_raw"], rows["V"]["files"], rows["V"]["raw"]))
    lines += ["", "Per file (patch 0004):", "", "| File | Added | Removed | Code |", "| --- | --- | --- | --- |"]
    for k in sorted(changed):
        c = changed[k]
        lines.append("| `%s` | %d | %d | %d |" % (k, c["added"], c["removed"], c["code"]))
    lines += ["", "Glue files counted (against `%s`):" % args.base, ""]
    for k in ("G1", "G2"):
        for rel, kind, raw, code in rows[k]["detail"]:
            lines.append("- `%s` (%s): %s raw, %s code" % (rel, kind, raw, code))
    lines += ["", "Shared files of the pinned package that the patch edits (`wc -l` before): " + ", ".join("`%s` %d" % kv for kv in rows["shared"].items()) + ".",
              "", "The booth sentence needs the qualifiers: the number is the Autoware node (H); the package had no TensorRT/CUDA code of its own to replace (B1: ROS glue), the TensorRT/CUDA "
              "implementation lives in the vendor library (V), which is kept and not called under tt; the server's Python is not counted. The tests (T) and the fake server are listed apart from H on purpose."]
    text = "\n".join(lines) + "\n"
    sys.stdout.write(text)
    if args.out != "-":
        os.makedirs(os.path.dirname(args.out), exist_ok=True)
        with open(args.out, "w") as f:
            f.write(text)
        print("wrote %s" % args.out)
    if args.json:
        with open(args.json, "w") as f:
            json.dump({"rows": rows, "files": changed}, f, indent=1, default=list)


try:
    main()
except Fail as e:
    sys.exit("count_backend_diff_bevdet.sh: " + str(e))
PYEOF
