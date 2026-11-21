#!/usr/bin/env bash
# count_backend_diff_yolox.sh - the changed-lines table of the YOLOX `backend: tt` (Phase 3b), computed from real diffs, the way count_backend_diff_cp.sh counted
# CenterPoint (746 raw / 616 code production lines) and count_backend_diff.sh the Diffusion Planner (439). A NEW file (a copy of the CenterPoint script with the
# package, the file lists and the texts changed): the two older scripts stay as they are.
#
# The question: what does it cost to give the Autoware YOLOX node a server-backed `backend: tt`? The headline is row H, the node-side production
# code: a REAL diff of the patched package against the pinned one (universe 9ceaccf). The TensorRT/CUDA code is NOT removed and is shown as row B1.
#
# USAGE
#   scripts/autoware/count_backend_diff_yolox.sh [--ws DIR] [--patch FILE] [--base REF] [--out FILE|-] [--json FILE]
#     --ws DIR      staging workspace with the patched YOLOX package (default $TTAW_HOME/aw_ws_tt); read only
#     --patch FILE  the tracked patch (default overlay/patches/0003-yolox-tt-backend.patch)
#     --base REF    commit of THIS repository that holds the glue scripts BEFORE Phase 3b (default HEAD: the Phase 3b work is not committed yet)
#     --out FILE    markdown report (default docs/phase3/yolox-backend-diff.md); '-' = standard output only
#     --json FILE   also write every number as JSON
#   Exit 0 only when both routes agree for every file; otherwise nothing is written.
#
# ROWS (changed lines = added + removed, RAW and CODE = without blank and comment-only lines; both also with git diff -w)
#   H1 new adapter files tt_backend.hpp/.cpp      H2 edits in existing production files (detector .cpp/.hpp, node .cpp/.hpp, CMakeLists.txt, package.xml, schema)
#   H  = H1 + H2: the Autoware node, production code (the headline)       T  tests (test/**: gtest, fake server, fixtures, generator) and the README
#   C  autoware_tt_client: unchanged by Phase 3b (overlay/src/autoware_tt_client against --base)
#   G  repository glue, not Autoware code: G1 build / patch tooling (overlay_sync.sh edit, build_yolox_node.sh, make_tt_yolox_param.py and its test, yolox_abi_check.sh, this script,
#      the converter edit pandaset_to_bag.py); G2 the comparison harness (replay_yolox*.sh/.launch.xml, p3b_common.sh, compare_yolox.py, ref_yolox_cpu.py, yolox_stub_server.py,
#      yolox_node_plumbing.sh, yolox_contract_check.sh/.py, phase3b_matrix.sh, phase3b_report.py, pandaset_yolox_bag_check.py). Only the files named below are counted.
#   F  = H + T + C + G.       B1 baseline, NOT removed: the TensorRT/CUDA files of the pinned package (wc -l), for scale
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
PKG = "perception/autoware_tensorrt_yolox"
H1 = ["include/autoware/tensorrt_yolox/tt_backend.hpp", "src/tt_backend.cpp"]
H2 = ["src/tensorrt_yolox_detector.cpp", "include/autoware/tensorrt_yolox/tensorrt_yolox_detector.hpp", "src/tensorrt_yolox_node.cpp",
      "include/autoware/tensorrt_yolox/tensorrt_yolox_node.hpp", "CMakeLists.txt", "package.xml", "schema/yolox_s_plus_opt.schema.json"]
T_PREFIX, T_FILES = "test/", ["README.md"]
G1 = ["scripts/autoware/overlay_sync.sh", "scripts/autoware/build_yolox_node.sh", "scripts/autoware/make_tt_yolox_param.py", "scripts/autoware/test_make_tt_yolox_param.py", "scripts/autoware/yolox_abi_check.sh",
      "scripts/autoware/count_backend_diff_yolox.sh", "scripts/autoware/pandaset_to_bag.py"]
G2 = ["scripts/autoware/replay_yolox.sh", "scripts/autoware/replay_yolox_inside.sh", "scripts/autoware/replay_yolox.launch.xml", "scripts/autoware/p3b_common.sh",
      "scripts/autoware/compare_yolox.py", "scripts/autoware/ref_yolox_cpu.py", "scripts/autoware/yolox_stub_server.py", "scripts/autoware/yolox_node_plumbing.sh",
      "scripts/autoware/yolox_contract_check.sh", "scripts/autoware/yolox_contract_check.py", "scripts/autoware/phase3b_matrix.sh", "scripts/autoware/phase3b_report.py",
      "scripts/autoware/pandaset_yolox_bag_check.py"]
B1 = ["src/tensorrt_yolox.cpp", "include/autoware/tensorrt_yolox/tensorrt_yolox.hpp", "src/preprocess.cu", "include/autoware/tensorrt_yolox/preprocess.hpp",
      "include/autoware/tensorrt_yolox/calibrator.hpp"]
SHARED = ["src/tensorrt_yolox_detector.cpp", "include/autoware/tensorrt_yolox/tensorrt_yolox_detector.hpp", "src/tensorrt_yolox_node.cpp",
          "include/autoware/tensorrt_yolox/tensorrt_yolox_node.hpp", "CMakeLists.txt", "package.xml"]
IGNORED = ("__pycache__",)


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
    ap = argparse.ArgumentParser(description="YOLOX backend tt changed lines")
    ap.add_argument("--ws", default=os.path.join(HOME, "aw_ws_tt"))
    ap.add_argument("--patch", default=os.path.join(REPO, "overlay/patches/0003-yolox-tt-backend.patch"))
    ap.add_argument("--base", default="HEAD")
    ap.add_argument("--out", default=os.path.join(REPO, "docs/phase3/yolox-backend-diff.md"))
    ap.add_argument("--json")
    args = ap.parse_args()
    uni = os.path.join(args.ws, "src/universe/autoware_universe")
    work = os.path.join(uni, PKG)
    if not os.path.isdir(work) or not os.path.isfile(args.patch):
        raise Fail("need %s and %s" % (work, args.patch))
    tmp = tempfile.mkdtemp(prefix="yolox_count_")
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
                tot["detail"].append((rel, "missing", 0, 0))
                continue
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
    rows["shared"] = shared

    def cell(r, key="raw"):
        return "%d" % r[key]

    lines = ["# YOLOX `backend: tt`: changed lines (generated by `scripts/autoware/count_backend_diff_yolox.sh`)", "",
             "Pinned universe `%s`; patch `%s` (%d files); worktree `%s`; glue base `%s`. Changed lines = added + removed in a real diff, "
             "RAW or CODE (blank and comment-only lines dropped); `-w` = `git diff -w`. Two routes agree for every file: "
             "`git diff --no-index --numstat` of the pinned package against the worktree, and `git apply --numstat` of the tracked patch." % (
                 head[:12], os.path.basename(args.patch), len(changed), work, args.base), "",
             "| Row | Content | Files | Added | Removed | Raw | Code | Raw -w | Code -w |", "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    desc = {"H1": "new adapter files (`tt_backend.hpp`, `src/tt_backend.cpp`)",
            "H2": "edits in existing production files (detector .cpp/.hpp, node .cpp/.hpp, CMakeLists.txt, package.xml, schema)",
            "T": "tests (gtest, fake server, fixtures, generator) and README section"}
    for k in ("H1", "H2"):
        r = rows[k]
        lines.append("| %s | %s | %d | %d | %d | %d | %d | %d | %d |" % (k, desc[k], r["files"], r["added"], r["removed"], r["raw"], r["code"], r["w_raw"], r["w_code"]))
    r = rows["H"]
    lines.append("| **H** | **Autoware node, production code (H1 + H2)** | %d | %d | %d | **%d** | **%d** | %d | %d |" % (r["files"], r["added"], r["removed"], r["raw"], r["code"], r["w_raw"], r["w_code"]))
    r = rows["T"]
    lines.append("| T | %s | %d | %d | %d | %d | %d | %d | %d |" % (desc["T"], r["files"], r["added"], r["removed"], r["raw"], r["code"], r["w_raw"], r["w_code"]))
    lines.append("| C | `autoware_tt_client` (unchanged by Phase 3b) | %d | | | %d | | | |" % (rows["C"]["files"], rows["C"]["raw"]))
    for k, label in (("G1", "glue: build / patch tooling (overlay_sync.sh, build_yolox_node.sh, make_tt_yolox_param.py + test, yolox_abi_check.sh, this script, the converter edit)"),
                     ("G2", "glue: the comparison harness (replay_yolox*, p3b_common.sh, compare_yolox.py, ref_yolox_cpu.py, the stub server, plumbing, contract check, matrix, report, bag check)")):
        r = rows[k]
        lines.append("| %s | %s | %d | | | %d | %d | | |" % (k, label, r["files"], r["raw"], r["code"]))
    lines.append("| F | H + T + C + G | | | | %d | %d | | |" % (rows["F"]["raw"], rows["F"]["code"]))
    lines.append("| B1 | baseline, NOT removed: TensorRT/CUDA files of the pinned package (`wc -l`, %d files) | %d | | | %d | | | |" % (rows["B1"]["files"], rows["B1"]["files"], rows["B1"]["raw"]))
    lines += ["", "Per file (patch 0003):", "", "| File | Added | Removed | Code |", "| --- | --- | --- | --- |"]
    for k in sorted(changed):
        c = changed[k]
        lines.append("| `%s` | %d | %d | %d |" % (k, c["added"], c["removed"], c["code"]))
    lines += ["", "Glue files counted (against `%s`):" % args.base, ""]
    for k in ("G1", "G2"):
        for rel, kind, raw, code in rows[k]["detail"]:
            lines.append("- `%s` (%s): %s raw, %s code" % (rel, kind, raw, code))
    lines += ["", "Shared files of the pinned package that the patch edits (`wc -l` before): " + ", ".join("`%s` %d" % kv for kv in rows["shared"].items()) + ".",
              "", "The booth sentence needs both qualifiers: the number is the Autoware node (H), the TensorRT/CUDA code (B1) is not removed, and the server's Python "
              "is not counted. The tests (T) and the fake server are listed apart from H on purpose."]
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
    sys.exit("count_backend_diff_yolox.sh: " + str(e))
PYEOF
