#!/usr/bin/env python3
"""overlay_plan.py - decide which packages the Autoware overlay workspace has to build.

Runs INSIDE the Autoware container (needs python3, git and catkin_pkg, all present in the image); it is
called by build_overlay.sh and does not touch the network except for one `git fetch --depth 1` per
imported repo that has a different revision in the underlay.

Idea (strategy "delta build"):
  underlay  = the prebuilt packages under /opt/autoware (built from the revisions in underlay.repos)
  overlay   = the sources in <src> (imported from phase0.repos)
  changed   = packages whose CONTENT differs between the underlay revision and the overlay revision
              (git diff of the two commits mapped to packages; CHANGELOG.rst, *.md, docs/ and a
              package.xml that differs only in <version> do not count), plus packages that are new
  closure   = changed + everything that depends (build/build_export/exec, transitively) on a changed
              package, over the union of the overlay sources and the underlay packages
  pinned    = packages that must resolve to the overlay although they are unchanged (the packages
              the TT port builds on), plus every package of the "whole repos" (the launch repo: tiny)
  select    = closure + pinned.  If a package of the closure exists only in the underlay (its source
              is not imported) the plan FAILS: the closure would not be closed.

Output: a JSON plan (--out) and, optionally, one package name per line (--select-file).

  overlay_plan.py --src /ws/src --repos phase0.repos --underlay-repos underlay.repos \
      --pin autoware_diffusion_planner --pin autoware_lidar_centerpoint \
      --whole-repo launcher/autoware_launch --out /ws/overlay_plan.json --select-file /ws/overlay_packages.txt
"""
import argparse
import collections
import json
import os
import re
import subprocess
import sys

try:
    import yaml  # python3-yaml is a dependency of vcstool/rosdep, present in the image
    from catkin_pkg.package import parse_package_string
except ImportError as exc:  # pragma: no cover
    sys.exit(f"overlay_plan.py: {exc}; run it inside the Autoware container (build_overlay.sh does)")

ROS_ENV = {"ROS_VERSION": "2", "ROS_DISTRO": os.environ.get("ROS_DISTRO", "humble"), "ROS_PYTHON_VERSION": "3"}
IGNORABLE = re.compile(r"(^|/)CHANGELOG\.rst$|\.md$|(^|/)docs?/")
VERSION_TAG = re.compile(r"<version[^>]*>[^<]*</version>")


def run(cmd, cwd=None, check=True):
    res = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True)
    if check and res.returncode != 0:
        raise RuntimeError(f"{' '.join(cmd)} (cwd={cwd}) failed: {res.stderr.strip()}")
    return res.stdout


def git(repo, *args, check=True):
    return run(["git", "-C", repo, *args], check=check)


def parse_pkg(xml):
    pkg = parse_package_string(xml, warnings=[])
    pkg.evaluate_conditions(ROS_ENV)
    return pkg


def dep_names(pkg):
    """names of build / build_export / exec dependencies whose condition holds (test/doc deps ignored)."""
    out = set()
    for group in (pkg.build_depends, pkg.build_export_depends, pkg.buildtool_depends,
                  pkg.buildtool_export_depends, pkg.exec_depends):
        for d in group:
            if d.evaluated_condition is None or d.evaluated_condition:
                out.add(d.name)
    return out


def packages_at_rev(repo, rev):
    """{package dir (relative to the repo root, '.' for the root): package name} at a git revision."""
    out = {}
    for path in git(repo, "ls-tree", "-r", "--name-only", rev).splitlines():
        if os.path.basename(path) != "package.xml":
            continue
        xml = git(repo, "show", f"{rev}:{path}")
        m = re.search(r"<name>\s*([^<\s]+)\s*</name>", xml)
        if m:
            out[os.path.dirname(path) or "."] = m.group(1)
    return out


def owner(path, pkgdirs):
    best = None
    for d in pkgdirs:
        if d == "." or path == d or path.startswith(d + "/"):
            if best is None or len(d) > len(best):
                best = d
    return best


def discover_source(src):
    """{name: (abs dir, parsed package)} for every package below src (COLCON_IGNORE respected)."""
    found = {}
    for root, dirs, files in os.walk(src):
        dirs[:] = [d for d in dirs if d != ".git"]
        if "COLCON_IGNORE" in files:
            dirs[:] = []
            continue
        if "package.xml" in files:
            with open(os.path.join(root, "package.xml"), encoding="utf-8") as fh:
                pkg = parse_pkg(fh.read())
            if pkg.name in found:
                sys.exit(f"overlay_plan.py: duplicate package {pkg.name}: {found[pkg.name][0]} and {root}")
            found[pkg.name] = (root, pkg)
            dirs[:] = []
    return found


def discover_underlay(prefix):
    """{name: parsed package} from <prefix>/*/share/*/package.xml (one install prefix per package)."""
    found = {}
    if not os.path.isdir(prefix):
        return found
    for p in sorted(os.listdir(prefix)):
        sharedir = os.path.join(prefix, p, "share")
        if not os.path.isdir(sharedir):
            continue
        for n in os.listdir(sharedir):
            f = os.path.join(sharedir, n, "package.xml")
            if os.path.isfile(f):
                try:
                    with open(f, encoding="utf-8") as fh:
                        found[n] = (os.path.join(prefix, p), parse_pkg(fh.read()))
                except Exception as exc:  # a broken package.xml in the underlay must not kill the plan
                    print(f"overlay_plan.py: WARN cannot parse {f}: {exc}", file=sys.stderr)
    return found


def ensure_base_ref(repo, version):
    """Make the underlay revision of this repo available as refs/ttaw/underlay (shallow, idempotent)."""
    ref = "refs/ttaw/underlay"
    have = git(repo, "rev-parse", "-q", "--verify", ref + "^{commit}", check=False).strip()
    tag = git(repo, "config", "--get", "ttaw.underlay-version", check=False).strip()
    if have and tag == version:
        return have
    git(repo, "fetch", "--quiet", "--depth", "1", "origin", version)
    sha = git(repo, "rev-parse", "FETCH_HEAD^{commit}").strip()
    git(repo, "update-ref", ref, sha)
    git(repo, "config", "ttaw.underlay-version", version)
    return sha


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True, help="overlay workspace src directory")
    ap.add_argument("--repos", required=True, help="manifest the overlay was imported from")
    ap.add_argument("--underlay-repos", required=True, help="manifest the prebuilt underlay was built from")
    ap.add_argument("--underlay-prefix", default="/opt/autoware")
    ap.add_argument("--pin", action="append", default=[], help="package that must resolve to the overlay")
    ap.add_argument("--whole-repo", action="append", default=[], help="repo key (manifest path) built completely")
    ap.add_argument("--mode", choices=["delta", "full"], default="delta")
    ap.add_argument("--out", required=True)
    ap.add_argument("--select-file")
    args = ap.parse_args()

    overlay_repos = yaml.safe_load(open(args.repos))["repositories"]
    underlay_repos = yaml.safe_load(open(args.underlay_repos))["repositories"]

    # --- which imported repos have a different revision than the underlay? -----------------------------------
    repo_info = {}
    for key, spec in sorted(overlay_repos.items()):
        repo = os.path.join(args.src, key)
        if not os.path.isdir(os.path.join(repo, ".git")):
            continue  # not imported (e.g. core/*): it comes from the underlay
        head = git(repo, "rev-parse", "HEAD").strip()
        base_ver = underlay_repos.get(key, {}).get("version")
        repo_info[key] = {"path": repo, "version": spec["version"], "head": head, "underlay_version": base_ver}

    changed, removed, notes = {}, {}, []
    for key, info in repo_info.items():
        if info["underlay_version"] is None:
            notes.append(f"{key}: not in the underlay manifest, every package of it counts as new")
            base = None
        elif info["underlay_version"] == info["version"]:
            info["base"] = info["head"]
            continue  # identical revision: nothing changed
        else:
            base = ensure_base_ref(info["path"], info["underlay_version"])
            info["base"] = base
        repo, head = info["path"], info["head"]
        pk_head = packages_at_rev(repo, head)
        if base is None:
            for d, n in pk_head.items():
                changed[n] = {"repo": key, "why": "new repo", "files": []}
            continue
        pk_base = packages_at_rev(repo, base)
        files = collections.defaultdict(list)
        for line in git(repo, "diff", "--no-renames", "--name-status", base, head).splitlines():
            st, path = line.split("\t", 1)
            side_pk, side_rev = (pk_head, head) if st in ("A", "M") else (pk_base, base)
            d = owner(path, side_pk)
            if d is None:
                continue
            name = side_pk[d]
            if IGNORABLE.search(path):
                continue
            if st == "M" and os.path.basename(path) == "package.xml":
                a = VERSION_TAG.sub("", git(repo, "show", f"{base}:{path}"))
                b = VERSION_TAG.sub("", git(repo, "show", f"{head}:{path}"))
                if a == b:
                    continue  # version bump only
            files[name].append(f"{st} {path}")
        for n in set(pk_base.values()) - set(pk_head.values()):
            removed[n] = {"repo": key, "why": "package exists in the underlay revision but not in the overlay revision"}
        for n in set(pk_head.values()) - set(pk_base.values()):
            changed[n] = {"repo": key, "why": "new package (not in the underlay revision)", "files": files.get(n, [])}
        for n, fl in files.items():
            if n in removed or n in changed:
                continue
            if n in pk_head.values():
                changed[n] = {"repo": key, "why": "content differs from the underlay revision", "files": fl}

    # --- dependency graph over overlay sources + underlay ---------------------------------------------------------
    src_pk = discover_source(args.src)
    under_pk = discover_underlay(args.underlay_prefix)
    graph = {n: dep_names(p) for n, (_, p) in under_pk.items()}
    graph.update({n: dep_names(p) for n, (_, p) in src_pk.items()})  # overlay wins over underlay
    rdeps = collections.defaultdict(set)
    for n, deps in graph.items():
        for d in deps:
            rdeps[d].add(n)

    def closure(seed):
        seen, todo = set(seed), list(seed)
        while todo:
            for r in rdeps.get(todo.pop(), ()):
                if r not in seen:
                    seen.add(r)
                    todo.append(r)
        return seen

    missing = [n for n in changed if n not in src_pk]
    if missing:
        sys.exit(f"overlay_plan.py: changed packages without imported source: {missing}")
    clos = closure(changed)
    only_underlay = sorted(n for n in clos if n not in src_pk)
    removed_deps = sorted(n for n in closure(removed) if n not in removed)

    whole = {}
    for key in args.whole_repo:
        if key not in repo_info:
            sys.exit(f"overlay_plan.py: --whole-repo {key} was not imported")
        whole[key] = sorted(n for n, (d, _) in src_pk.items() if os.path.realpath(d).startswith(os.path.realpath(repo_info[key]["path"]) + os.sep))
    pins = sorted(set(args.pin) | {n for v in whole.values() for n in v})
    bad_pins = [n for n in pins if n not in src_pk]
    if bad_pins:
        sys.exit(f"overlay_plan.py: pinned packages not found in the overlay sources: {bad_pins}")

    if args.mode == "full":
        select = sorted(src_pk)
    else:
        select = sorted((clos & set(src_pk)) | set(pins))
    plan = {
        "mode": args.mode,
        "repos": {k: {kk: vv for kk, vv in v.items() if kk != "path"} for k, v in repo_info.items()},
        "changed": changed,
        "removed_from_overlay_revision": removed,
        "closure_added_by_reverse_dependencies": sorted((clos & set(src_pk)) - set(changed)),
        "pinned": pins,
        "whole_repos": whole,
        "select": select,
        "closure_members_without_source": only_underlay,
        "underlay_packages_that_depend_on_removed_packages": removed_deps,
        "source_packages": len(src_pk),
        "underlay_packages": len(under_pk),
        "notes": notes,
    }
    with open(args.out, "w") as fh:
        json.dump(plan, fh, indent=2, sort_keys=True)
    if args.select_file:
        with open(args.select_file, "w") as fh:
            fh.write("\n".join(select) + "\n")

    print(f"overlay_plan: {len(src_pk)} source packages, {len(under_pk)} underlay packages")
    print(f"overlay_plan: changed={len(changed)} removed={len(removed)} closure(src)={len(clos & set(src_pk))} "
          f"pinned={len(pins)} -> select={len(select)} ({args.mode})")
    for n in sorted(changed):
        print(f"  changed  {n}: {changed[n]['why']} ({len(changed[n].get('files', []))} files)")
    for n in plan["closure_added_by_reverse_dependencies"]:
        print(f"  rdep     {n}")
    for n in sorted(removed):
        print(f"  removed  {n}: stays in the underlay, not part of the overlay revision")
    if only_underlay:
        print("overlay_plan: ERROR closure is not closed: changed packages are depended on by underlay-only packages "
              f"whose source is not imported: {only_underlay}", file=sys.stderr)
        return 3
    return 0


if __name__ == "__main__":
    sys.exit(main())
