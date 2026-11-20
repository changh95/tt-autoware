#!/usr/bin/env python3
"""Static scan of PandaSet *.pkl.gz files. NOTHING IS EVER UNPICKLED: this program only gunzips the bytes
and walks the pickle opcode stream (pickletools.genops, picklescan, fickling's static analysis).
Do not add pickle.load / pickle.loads / pandas.read_pickle / numpy.load(allow_pickle=True) here.

Run it through scripts/data/scan_pickles.sh (which creates the isolated venv with picklescan + fickling):
  ~/ttaw-phase0/venv/scan/bin/python -I scripts/data/scan_pickles.py --root "$TTAW_DATA/pandaset" [--report FILE]

Why this is more than `picklescan -p <dir>`: picklescan's directory walk only looks at the extensions
.pkl .pickle .joblib .dat .data .bin .pt .pth .ckpt .zip .npz .7z .npy, so it silently skips every *.pkl.gz and
reports zero files. This tool gunzips each file (bounded) and feeds the bytes to picklescan's API.

Three independent views of every file, and the verdict is the strictest:
  1. own stdlib pass: every GLOBAL / STACK_GLOBAL / INST target (STACK_GLOBAL arguments resolved through the memo,
     fail-closed to UNRESOLVED), plus EXT*/PERSID opcodes, trailing data, parse errors. Each (module, name) must be
     in ALLOWED below (default-deny, exact pairs, no wildcards).
  2. picklescan (API): any 'dangerous' global, any parse error, and its set of globals must equal view 1's.
  3. fickling (API): its interpreter reports every call; the callables it names must all be allowlisted names.
     Its severity is always LIKELY_UNSAFE here because pandas/numpy are not stdlib: that is expected and ignored.

Exit status 0 only if every file is clean in all three views and the count matches the extractor manifest.
"""
import argparse
import collections
import gzip
import io
import json
import os
import pickletools
import re
import sys
import time

# Reviewed allowlist: the callables a pickled pandas DataFrame of numeric columns legitimately needs.
# Every entry was checked by hand against what it does (all are constructors/reconstructors, none imports, evals,
# opens files or spawns processes). Add an entry only after the same review.
ALLOWED = {
    ("pandas.core.frame", "DataFrame"),                       # empty DataFrame via __new__, then BUILD state
    ("pandas.core.internals.managers", "BlockManager"),       # block container, state via BUILD
    ("pandas.core.indexes.base", "_new_Index"),               # Index reconstructor (cls, state dict)
    ("pandas.core.indexes.base", "Index"),                    # class object passed to _new_Index
    ("pandas.core.indexes.range", "RangeIndex"),              # row index
    ("numpy.core.multiarray", "_reconstruct"),                # ndarray reconstructor (numpy < 2 module path)
    ("numpy._core.multiarray", "_reconstruct"),               # same, numpy >= 2 module path
    ("numpy", "ndarray"),
    ("numpy", "dtype"),
    ("builtins", "slice"),                                    # BlockPlacement slices
}
ALLOWED_CALL_NAMES = {n for _m, n in ALLOWED}

STR_PUSH = {"SHORT_BINUNICODE", "BINUNICODE", "BINUNICODE8", "UNICODE", "STRING", "BINSTRING", "SHORT_BINSTRING"}
MEMO_PUT = {"PUT", "BINPUT", "LONG_BINPUT"}
MEMO_GET = {"GET", "BINGET", "LONG_BINGET"}
UNSAFE_OPS = {"EXT1", "EXT2", "EXT4", "PERSID", "BINPERSID"}  # indirections a static scan cannot resolve
UNKNOWN = object()
MAX_UNCOMPRESSED = 256 << 20                                  # per file; a lidar frame is about 8 MB


def gunzip_bounded(path):
    with open(path, "rb") as raw:
        if raw.read(2) != b"\x1f\x8b":
            raise ValueError("not a gzip file")
        raw.seek(0)
        with gzip.GzipFile(fileobj=raw) as g:
            data = g.read(MAX_UNCOMPRESSED + 1)
    if len(data) > MAX_UNCOMPRESSED:
        raise ValueError(f"decompressed size exceeds {MAX_UNCOMPRESSED} bytes (gzip bomb?)")
    return data


def own_scan(data):
    """-> (globals:set[(module,name)], opcode_counter, problems:list[str], protocol:int|None)"""
    bio = io.BytesIO(data)
    globs, counts, problems = set(), collections.Counter(), []
    protocol, n_pickles = None, 0
    while bio.tell() < len(data):
        n_pickles += 1
        memo, recent, n_memo = {}, [], 0
        try:
            for op, arg, _pos in pickletools.genops(bio):
                name = op.name
                counts[name] += 1
                if name == "PROTO" and protocol is None:
                    protocol = arg
                if name in UNSAFE_OPS:
                    problems.append(f"opcode {name} (unresolvable indirection)")
                if name == "MEMOIZE":
                    memo[n_memo] = recent[-1] if recent else UNKNOWN
                    n_memo += 1
                    continue
                if name in MEMO_PUT:
                    memo[arg] = recent[-1] if recent else UNKNOWN
                    continue
                if name in ("GLOBAL", "INST"):
                    mod, _, nm = str(arg).partition(" ")
                    globs.add((mod, nm))
                elif name == "STACK_GLOBAL":
                    if len(recent) >= 2 and isinstance(recent[-1], str) and isinstance(recent[-2], str):
                        globs.add((recent[-2], recent[-1]))
                    else:
                        globs.add(("UNRESOLVED", "STACK_GLOBAL"))
                if name in STR_PUSH:
                    recent.append(arg)
                elif name in MEMO_GET:
                    recent.append(memo.get(arg, UNKNOWN))
                else:
                    recent.append(UNKNOWN)
                del recent[:-3]
        except Exception as e:                                # truncated stream, bad opcode, trailing garbage
            problems.append(f"pickle parse error in stream #{n_pickles}: {type(e).__name__}: {e}")
            break
    if n_pickles != 1:
        problems.append(f"{n_pickles} concatenated pickle streams (expected 1)")
    return globs, counts, problems, protocol


def picklescan_view(data, file_id, ps):
    res = ps.scan_pickle_bytes(io.BytesIO(data), file_id, multiple_pickles=True, strict=False)
    gl = {(g.module, g.name) for g in res.globals}
    bad = sorted(f"{g.module}.{g.name}" for g in res.globals if g.safety == ps.SafetyLevel.Dangerous)
    return gl, bad, res.scan_err, res.infected_files


_CALL_RE = re.compile(r"Call to `([A-Za-z_][A-Za-z_0-9.]*?)(?:\.__new__)?\(")


def fickling_view(data, fk_an, fk_pickled):
    res = fk_an.check_safety(fk_pickled.load(io.BytesIO(data)))
    calls = set()
    other = collections.Counter()
    for r in res.results:
        kind = getattr(r, "analysis_name", None) or type(r).__name__
        m = _CALL_RE.search(str(r)) if kind == "OvertlyBadEval" else None
        if m:
            calls.add(m.group(1).split(".")[-1])
        elif kind != "NonStandardImports":
            other[kind] += 1
    return calls, other, str(res.severity)


def scan_one(path, rel, tools):
    """All three views of one file. Returns a dict; r['why'] is empty iff the file is clean."""
    ps, fk_an, fk_pickled = tools
    r = {"why": [], "raw": None, "gz": 0, "proto": None, "counts": {}, "globals": set(), "ps_dangerous": 0,
         "ps_err": 0, "fk_other": {}, "fk_sev": None}
    try:
        data = gunzip_bounded(path) if path.endswith(".gz") else open(path, "rb").read()
    except Exception as e:
        r["why"].append(f"cannot read: {type(e).__name__}: {e}")
        return r
    r["gz"], r["raw"] = os.path.getsize(path), len(data)
    g1, counts, problems, r["proto"] = own_scan(data)
    r["counts"], r["globals"] = counts, g1
    r["why"] += problems
    for g in sorted(g1):
        if g not in ALLOWED:
            r["why"].append(f"global not allowlisted: {g[0]}.{g[1]}")
    g2, bad, scan_err, infected = picklescan_view(data, rel, ps)
    if bad or infected:
        r["ps_dangerous"] = 1
        r["why"].append(f"picklescan dangerous: {bad}")
    if scan_err:
        r["ps_err"] = 1
        r["why"].append("picklescan reported a scan error")
    if g2 != g1:
        r["why"].append(f"scanners disagree: own-only={sorted(g1 - g2)} picklescan-only={sorted(g2 - g1)}")
    try:
        calls, other, r["fk_sev"] = fickling_view(data, fk_an, fk_pickled)
        r["fk_other"] = other
        for n in sorted(calls - ALLOWED_CALL_NAMES):
            r["why"].append(f"fickling sees a call to non-allowlisted callable: {n}")
    except Exception as e:
        r["why"].append(f"fickling failed: {type(e).__name__}: {e}")
    return r


# Negative controls for --selftest: hand-written opcode bytes (never loaded) that a correct scanner must flag,
# plus one benign control it must pass. Without this a 'CLEAN' verdict would prove nothing.
SELFTEST = {
    "benign_slice": (b"\x80\x03cbuiltins\nslice\nK\x00K\x05K\x01\x87R.", False),
    "evil_global_os_system": (b"\x80\x03cos\nsystem\nX\x04\x00\x00\x00echo\x85R.", True),
    "evil_stack_global_eval": (b"\x80\x04\x8c\x08builtins\x94\x8c\x04eval\x94\x93\x8c\x031+1\x94\x85\x94R.", True),
    "evil_stack_global_via_memo_get": (b"\x80\x04\x8c\x02os\x94\x8c\x06system\x94h\x00h\x01\x93\x8c\x04echo\x85R.", True),
    "evil_stack_global_unresolved": (b"\x80\x04\x8c\x02osN\x93.", True),
    "evil_ext_opcode": (b"\x80\x02\x82\x01.", True),
    "evil_second_stream": (b"\x80\x03N.\x80\x03cos\nsystem\nX\x04\x00\x00\x00echo\x85R.", True),
    "evil_wrong_name_in_good_module": (b"\x80\x03cpandas\nread_pickle\nX\x01\x00\x00\x00x\x85R.", True),
    "evil_numpy_load": (b"\x80\x03cnumpy\nload\nX\x01\x00\x00\x00x\x85R.", True),
    "truncated_no_stop": (b"\x80\x03cpandas.core.frame\nDataFrame\n", True),
}


def selftest(tools):
    import tempfile
    bad = 0
    with tempfile.TemporaryDirectory(prefix="ttaw-scan-selftest-") as d:
        for name, (payload, must_flag) in SELFTEST.items():
            p = os.path.join(d, name + ".pkl.gz")
            with gzip.open(p, "wb") as f:
                f.write(payload)
            r = scan_one(p, name, tools)
            flagged = bool(r["why"])
            ok = flagged == must_flag
            bad += not ok
            print(f"  {'ok  ' if ok else 'FAIL'} {name:<34} flagged={flagged} expected={must_flag}"
                  + (f"  ({r['why'][0][:70]})" if r["why"] else ""))
        p = os.path.join(d, "not_gzip.pkl.gz")
        with open(p, "wb") as f:
            f.write(b"this is not gzip")
        r = scan_one(p, "not_gzip", tools)
        ok = bool(r["why"])
        bad += not ok
        print(f"  {'ok  ' if ok else 'FAIL'} {'not_gzip':<34} flagged={ok} expected=True")
    print("selftest: " + ("PASS" if not bad else f"FAIL ({bad} wrong verdicts)"))
    return 1 if bad else 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", help="dataset directory (contains <seq>/...)")
    ap.add_argument("--selftest", action="store_true", help="run the negative-control payloads and exit")
    ap.add_argument("--report", help="write a JSON report here")
    ap.add_argument("-v", "--verbose", action="store_true", help="one line per file")
    a = ap.parse_args()
    import picklescan
    import picklescan.scanner as ps
    import fickling
    import fickling.analysis as fk_an
    from fickling.fickle import Pickled as fk_pickled
    from importlib.metadata import version
    vers = {"picklescan": version("picklescan"), "fickling": version("fickling"), "python": sys.version.split()[0]}
    del picklescan, fickling

    if a.selftest:
        return selftest((ps, fk_an, fk_pickled))
    if not a.root:
        ap.error("--root is required (or use --selftest)")
    root = os.path.abspath(a.root)
    files = []
    for dp, _dn, fn in os.walk(root):
        for f in fn:
            if f.endswith((".pkl.gz", ".pkl", ".pickle")):
                files.append(os.path.join(dp, f))
    files.sort()
    if not files:
        print(f"ERROR: no pickle files under {root}", file=sys.stderr)
        return 2

    t0 = time.time()
    seen = collections.defaultdict(set)                       # (module,name) -> files
    cats = collections.defaultdict(lambda: [0, 0, 0])         # category -> files, gz bytes, raw bytes
    flagged, ops_total, protocols = [], collections.Counter(), collections.Counter()
    fk_other, fk_sev, ps_dangerous, ps_err = collections.Counter(), collections.Counter(), 0, 0
    tools = (ps, fk_an, fk_pickled)
    for path in files:
        rel = os.path.relpath(path, root)
        r = scan_one(path, rel, tools)
        if r["why"]:
            flagged.append({"file": rel, "why": r["why"]})
        if r["raw"] is None:
            continue
        parts = rel.split("/")
        cat = (parts[1] + ("/" + parts[2] if parts[1] == "annotations" and len(parts) > 3 else "")) if len(parts) > 1 else "?"
        c = cats[cat]
        c[0] += 1
        c[1] += r["gz"]
        c[2] += r["raw"]
        protocols[r["proto"]] += 1
        ops_total.update(r["counts"])
        for g in r["globals"]:
            seen[g].add(rel)
        ps_dangerous += r["ps_dangerous"]
        ps_err += r["ps_err"]
        fk_other.update(r["fk_other"])
        if r["fk_sev"]:
            fk_sev[r["fk_sev"]] += 1
        if a.verbose:
            print(f"{'FLAG' if r['why'] else 'ok  '} {rel} proto={r['proto']} gz={r['gz']} raw={r['raw']} globals={len(r['globals'])}")

    print(f"scanned {len(files)} pickle files in {time.time() - t0:.1f}s under {root}")
    print(f"tools: {vers}")
    print("by category (files, gz MB, raw MB):")
    for k, (n, gz, raw) in sorted(cats.items()):
        print(f"  {k:<22} {n:5d} {gz / 1e6:9.1f} {raw / 1e6:9.1f}")
    print(f"pickle protocols: {dict(protocols)}")
    print("distinct globals (module.name, files containing it, verdict):")
    for (m, n), fs in sorted(seen.items()):
        print(f"  {m + '.' + n:<58} {len(fs):5d}  {'allowlisted' if (m, n) in ALLOWED else 'NOT ALLOWED'}")
    print(f"picklescan: {ps_dangerous} files with dangerous globals, {ps_err} scan errors")
    print(f"fickling: severities {dict(fk_sev)} (LIKELY_UNSAFE = 'imports a non-stdlib module', expected); "
          f"analyses other than imports/calls: {dict(fk_other) or 'none'}")
    risky_ops = {k: v for k, v in ops_total.items() if k in ("GLOBAL", "STACK_GLOBAL", "INST", "OBJ", "REDUCE", "BUILD", "NEWOBJ", "NEWOBJ_EX") or k in UNSAFE_OPS}
    print(f"callable-related opcode totals: {risky_ops}")

    # cross-check with the extractor's manifest: every pickle that was extracted must have been scanned
    manifest = os.path.join(root.rstrip("/") + ".provenance", "manifest.json")
    expect = None
    if os.path.isfile(manifest):
        with open(manifest) as f:
            expect = sum(1 for k in json.load(f)["files"] if k.endswith(".pkl.gz"))
        n_gz = sum(1 for p in files if p.endswith(".pkl.gz"))
        ok = expect == n_gz
        print(f"manifest cross-check: {expect} *.pkl.gz in manifest, {n_gz} scanned -> {'OK' if ok else 'MISMATCH'}")
        if not ok:
            flagged.append({"file": manifest, "why": [f"manifest lists {expect} pickles, scanned {n_gz}"]})

    verdict = "CLEAN" if not flagged else "FLAGGED"
    print(f"verdict: {verdict} ({len(flagged)} files flagged)")
    for fl in flagged[:20]:
        print(f"  {fl['file']}: {'; '.join(fl['why'])[:300]}")
    if a.report:
        os.makedirs(os.path.dirname(os.path.abspath(a.report)), exist_ok=True)
        rep = {"verdict": verdict, "root_name": os.path.basename(root), "tools": vers, "files_scanned": len(files),
               "by_category": {k: {"files": v[0], "gz_bytes": v[1], "raw_bytes": v[2]} for k, v in cats.items()},
               "protocols": {str(k): v for k, v in protocols.items()},
               "globals": {f"{m}.{n}": {"files": len(fs), "allowlisted": (m, n) in ALLOWED} for (m, n), fs in sorted(seen.items())},
               "allowlist": sorted(f"{m}.{n}" for m, n in ALLOWED), "opcode_totals": dict(ops_total),
               "picklescan": {"dangerous_files": ps_dangerous, "scan_errors": ps_err},
               "fickling": {"severities": dict(fk_sev), "other_analyses": dict(fk_other)},
               "manifest_pickles": expect, "flagged": flagged,
               "scanned_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
        with open(a.report + ".tmp", "w") as f:
            json.dump(rep, f, indent=2, sort_keys=True)
            f.write("\n")
        os.replace(a.report + ".tmp", a.report)
        print(f"report: {a.report}")
    return 0 if not flagged else 1


if __name__ == "__main__":
    sys.exit(main())
