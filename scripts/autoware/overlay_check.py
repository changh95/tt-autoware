#!/usr/bin/env python3
"""overlay_check.py - fingerprint and verify the Autoware overlay workspace (runs inside the container).

  overlay_check.py fingerprint --ws /ws --plan /ws/overlay_plan.json --repos phase0.repos \
                   --underlay-repos underlay-2.0.0.repos --out /ws/overlay_fingerprint.txt
  overlay_check.py verify      --ws /ws --plan /ws/overlay_plan.json --repos phase0.repos --fingerprint ...

`fingerprint` lists every overlay package with version, repo, git revision of the repo, whether the package
directory has local modifications, why it is in the overlay (changed / reverse dependency / pinned) and its
install prefix.  `verify` must run in a shell that has sourced /opt/ros, /opt/autoware and /ws/install; it checks

  1. every imported repo is at the revision pinned in the manifest (full sha, or the commit a tag peels to);
  2. the fingerprint lists exactly the packages the plan selected, with those revisions;
  3. every selected package resolves (ament index) to /ws/install; no stale package (installed, but neither planned nor
     present in src/) shadows the underlay; packages you added to src/ yourself are only reported;
  4. the plan was closed under reverse dependencies (no changed package depended on by a source-less package).
It exits non-zero on the first failing category and prints one line per check.
"""
import argparse
import datetime
import hashlib
import json
import os
import re
import subprocess
import sys

import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import overlay_plan as op  # noqa: E402


def sha256(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def repo_of(pkgdir, repos):
    best = None
    for key, info in repos.items():
        root = info["path"]
        if os.path.realpath(pkgdir).startswith(os.path.realpath(root) + os.sep):
            if best is None or len(root) > len(repos[best]["path"]):
                best = key
    return best


def load(args):
    plan = json.load(open(args.plan))
    manifest = yaml.safe_load(open(args.repos))["repositories"]
    for key, info in plan["repos"].items():
        info["path"] = os.path.join(args.ws, "src", key)
    return plan, manifest


def fingerprint(args):
    plan, manifest = load(args)
    src_pk = op.discover_source(os.path.join(args.ws, "src"))
    changed, rdep, pinned = set(plan["changed"]), set(plan["closure_added_by_reverse_dependencies"]), set(plan["pinned"])
    rows = []
    for name in plan["select"]:
        pkgdir, pkg = src_pk[name]
        key = repo_of(pkgdir, plan["repos"])
        if key is None:  # a clear error instead of a KeyError; a repo-less branch is deferred (design 5.2, Phase 4)
            sys.exit(f"overlay_check: package {name} ({pkgdir}) is in none of the imported repos {sorted(plan['repos'])}: "
                     "place it below an imported repo (overlay_sync.sh apply puts autoware_tt_client under universe/autoware_universe/ttaw)")
        repo = plan["repos"][key]["path"]
        head = op.git(repo, "rev-parse", "HEAD").strip()
        dirty = bool(op.git(repo, "status", "--porcelain", "--", pkgdir).strip())
        why = [w for w, s in (("changed", changed), ("rdep", rdep), ("pinned", pinned)) if name in s] or ["full-mode"]
        rows.append((name, pkg.version, key, head, "dirty" if dirty else "clean", "+".join(why), f"/ws/install/{name}"))
    lines = [
        "# tt-autoware overlay fingerprint (written by build_overlay.sh / overlay_check.py)",
        f"# generated      {datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')}",
        f"# image          {os.environ.get('TTAW_IMAGE_REF', '?')} {os.environ.get('TTAW_IMAGE_ID', '')}".rstrip(),
        f"# manifest       {os.path.basename(args.repos)} sha256={sha256(args.repos)}",
        f"# underlay       {os.path.basename(args.underlay_repos)} sha256={sha256(args.underlay_repos)}",
        f"# mode           {plan['mode']}; select={len(plan['select'])} changed={len(plan['changed'])} "
        f"rdep={len(plan['closure_added_by_reverse_dependencies'])} pinned={len(plan['pinned'])}",
        f"# build history  {os.path.join(args.ws, 'overlay_build_history.log')}",
        "#",
        "# repos: key  manifest-version  commit  underlay-version(commit)",
    ]
    for key, info in sorted(plan["repos"].items()):
        lines.append(f"repo\t{key}\t{manifest[key]['version']}\t{info['head']}\t{info['underlay_version']}({info.get('base', '-')})")
    lines.append("#")
    lines.append("# packages: name  version  repo  repo-commit  worktree  why  prefix")
    for r in rows:
        lines.append("pkg\t" + "\t".join(r))
    with open(args.out, "w") as fh:
        fh.write("\n".join(lines) + "\n")
    print(f"overlay_check: fingerprint {args.out}: {len(plan['repos'])} repos, {len(rows)} packages")
    return 0


def resolve_pin(repo, version):
    if re.fullmatch(r"[0-9a-f]{40}", version):
        return version
    return op.git(repo, "rev-parse", f"refs/tags/{version}^{{commit}}", check=False).strip() or \
        op.git(repo, "rev-parse", f"{version}^{{commit}}", check=False).strip()


def verify(args):
    plan, manifest = load(args)
    failures = []

    def check(ok, text):
        print(("PASS  " if ok else "FAIL  ") + text)
        if not ok:
            failures.append(text)

    # 1. repos at the pinned revisions
    for key, info in sorted(plan["repos"].items()):
        want = resolve_pin(info["path"], manifest[key]["version"])
        have = op.git(info["path"], "rev-parse", "HEAD").strip()
        check(bool(want) and want == have, f"repo {key}: HEAD {have[:12]} == pin {manifest[key]['version'][:12]} ({want[:12] or 'unresolved'})")

    # 2. fingerprint matches the plan
    fp = {}
    for line in open(args.fingerprint):
        if line.startswith("pkg\t"):
            f = line.rstrip("\n").split("\t")
            fp[f[1]] = f
    check(set(fp) == set(plan["select"]), f"fingerprint lists {len(fp)} packages == plan selection {len(plan['select'])}")
    for name, f in sorted(fp.items()):
        key = f[3]
        head = op.git(plan["repos"][key]["path"], "rev-parse", "HEAD").strip()
        if f[4] != head:
            check(False, f"fingerprint revision of {name} is {f[4][:12]}, repo is at {head[:12]}")

    # 3. ament resolution
    from ament_index_python.packages import get_packages_with_prefixes
    prefixes = get_packages_with_prefixes()
    wrong = [n for n in plan["select"] if not prefixes.get(n, "").startswith("/ws/install")]
    check(not wrong, f"all {len(plan['select'])} overlay packages resolve to /ws/install" + (f" (not: {wrong[:8]})" if wrong else ""))
    extra = sorted(n for n, p in prefixes.items() if p.startswith("/ws/install") and n not in set(plan["select"]))
    src_now = op.discover_source(os.path.join(args.ws, "src"))
    stale = [n for n in extra if n not in src_now]
    check(not stale, "no stale package in /ws/install (installed, but neither in the plan nor in src/: it would shadow the underlay)"
          + (f" (found: {stale}; fix: rm -rf install/<pkg> build/<pkg> for each)" if stale else ""))
    if extra and not stale:
        print(f"NOTE  {len(extra)} installed packages are not part of the plan but have a source in src/ (built by hand?): {extra[:8]}")
    under = [n for n, p in prefixes.items() if p.startswith("/opt/autoware")]
    check(len(under) > 400, f"{len(under)} packages still resolve to the underlay /opt/autoware")
    for n in args.key:
        p = prefixes.get(n)
        check(bool(p) and p.startswith("/ws/install"), f"ros2 pkg prefix {n} -> {p}")

    # 4. closure
    check(not plan["closure_members_without_source"], "reverse-dependency closure is closed (no source-less dependents)")
    return 1 if failures else 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("fingerprint", "verify"):
        p = sub.add_parser(name)
        p.add_argument("--ws", default="/ws")
        p.add_argument("--plan", required=True)
        p.add_argument("--repos", required=True)
        p.add_argument("--underlay-repos")
        if name == "fingerprint":
            p.add_argument("--out", required=True)
        else:
            p.add_argument("--fingerprint", required=True)
            p.add_argument("--key", action="append", default=[], help="package that must resolve to /ws/install")
    args = ap.parse_args()
    return fingerprint(args) if args.cmd == "fingerprint" else verify(args)


if __name__ == "__main__":
    sys.exit(main())
