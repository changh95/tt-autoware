#!/usr/bin/env python3
"""check_ml_model_paths.py - verify the ML model layout against what Autoware's launch/param files ask for.

Scans the launch (*.xml), param (*.yaml) and node-design (design/*.node.yaml) files of a source
checkout of autoware_universe and of autoware_launch for every path rooted at Autoware's `data_path`
(`$(var data_path)/...` or `$(env HOME)/autoware_data/ml_models/...`), resolves `$(var X)` aliases
from the <arg default=...>/<let value=...> definitions it finds, and checks that each model file or
directory that belongs to one of the five bundles fetched by fetch_ml_models.sh exists below
<data-path>. It also checks the files named INSIDE the bundles (CenterPoint ml_package.param.yaml,
diffusion planner base_model_directory + *_onnx_model_filename). TensorRT *.engine files are build
products (written next to the ONNX on first run) and are reported, not required.

Usage:
  scripts/data/check_ml_model_paths.py --universe DIR --launch DIR [--data-path DIR] [--markdown]

  --universe   checkout of autowarefoundation/autoware_universe (e.g. the Phase 0 pin 9ceaccf)
  --launch     checkout of autowarefoundation/autoware_launch (e.g. the Phase 0 pin f8385426)
  --data-path  Autoware `data_path` (default: $AUTOWARE_DATA/ml_models, else $HOME/autoware_data/ml_models)
  --markdown   print the resolved mapping as a markdown table instead of plain text

Exit status: 0 when every in-scope required path exists, 1 otherwise. Needs only the stdlib.
"""
import argparse
import itertools
import os
import re
import sys
from pathlib import Path

BUNDLES = {  # data_path sub-directory -> role for the Phase 0 exit criterion
    "diffusion_planner": "core",
    "lidar_centerpoint": "core",
    "tensorrt_yolox": "core",
    "traffic_light_fine_detector": "optional",
    "traffic_light_classifier": "optional",
}
FILE_SUFFIXES = (".onnx", ".txt", ".csv", ".yaml", ".json", ".engine")
UNIVERSE_SCOPE = [  # (package dir, subdirs scanned)
    ("planning/autoware_diffusion_planner", ("launch", "config", "design")),
    ("perception/autoware_lidar_centerpoint", ("launch", "config", "design")),
    ("perception/autoware_tensorrt_yolox", ("launch", "config", "design")),
    ("perception/autoware_traffic_light_classifier", ("launch", "config", "design")),
    ("perception/autoware_traffic_light_fine_detector", ("launch", "config", "design")),
]
LAUNCH_SCOPE = [
    "autoware_launch/launch",
    "autoware_universe_launch/autoware_planning_launch/launch",
    "autoware_universe_launch/autoware_perception_launch/launch",
    "autoware_universe_launch/autoware_planning_config/config/neural_net_planner",
]
ROOT_RE = r"(?:\$\(var data_path\)|\$\(env HOME\)/autoware_data/ml_models)"
TOKEN_RE = re.compile(ROOT_RE + r"/[^\s\"'<>]*")
DEF_RE = re.compile(r"<(?:arg|let)\s+name=\"([^\"]+)\"[^>]*?\b(?:default|value)=\"([^\"]*)\"", re.S)
VAR_RE = re.compile(r"\$\(var ([^)]+)\)")


def scan_files(universe: Path, launch: Path):
    out = []  # (path, package label)
    for pkg, subs in UNIVERSE_SCOPE:
        for sub in subs:
            for p in sorted((universe / pkg / sub).rglob("*")) if (universe / pkg / sub).is_dir() else []:
                if p.is_file() and p.suffix in (".xml", ".yaml", ".py"):
                    out.append((p, "universe:" + Path(pkg).name))
    for rel in LAUNCH_SCOPE:
        base = launch / rel
        for p in sorted(base.rglob("*")) if base.is_dir() else []:
            if p.is_file() and p.suffix in (".xml", ".yaml", ".py"):
                parts = Path(rel).parts
                label = parts[1] if parts[0] == "autoware_universe_launch" else parts[0]
                out.append((p, "launch:" + label))
    return out


def collect_defs(files):
    defs = {}
    for p, _ in files:
        if p.suffix != ".xml":
            continue
        for name, val in DEF_RE.findall(p.read_text(errors="replace")):
            defs.setdefault(name, [])
            if val not in defs[name]:
                defs[name].append(val)
    return defs


def resolve(token, data_path, defs, depth=0):
    """Return a list of fully resolved strings (alias expansion), or [] if something stays unresolved."""
    token = re.sub(ROOT_RE, str(data_path), token)
    if not VAR_RE.search(token):
        return [token]
    if depth > 6:
        return []
    m = VAR_RE.search(token)
    name = m.group(1)
    if name == "data_path":
        return resolve(token.replace(m.group(0), str(data_path), 1), data_path, defs, depth + 1)
    out = []
    for val in defs.get(name, [])[:6]:
        out += resolve(token.replace(m.group(0), val, 1), data_path, defs, depth + 1)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--universe", required=True, type=Path)
    ap.add_argument("--launch", required=True, type=Path)
    default_dp = Path(os.environ.get("AUTOWARE_DATA", str(Path.home() / "autoware_data"))) / "ml_models"
    ap.add_argument("--data-path", type=Path, default=default_dp)
    ap.add_argument("--markdown", action="store_true")
    a = ap.parse_args()
    dp = a.data_path.resolve()

    files = scan_files(a.universe, a.launch)
    if not files:
        sys.exit("no launch/param files found: check --universe / --launch")
    defs = collect_defs(files)

    rows = {}  # resolved path -> dict(role, refs[list of "label file:line"], required)
    out_of_scope = {}
    notes = []

    def add(path, ref, required=True):
        p = Path(path)
        try:
            top = p.relative_to(dp).parts[0]
        except ValueError:
            return
        if top not in BUNDLES:
            out_of_scope.setdefault(top, set()).add(ref.split(" ")[0])
            return
        r = rows.setdefault(str(p), {"role": BUNDLES[top], "refs": [], "required": required})
        if ref not in r["refs"]:
            r["refs"].append(ref)
        r["required"] = r["required"] or required

    for p, label in files:
        text = p.read_text(errors="replace")
        for lineno, line in enumerate(text.splitlines(), 1):
            for tok in TOKEN_RE.findall(line):
                for res in resolve(tok, dp, defs):
                    if VAR_RE.search(res) or "$(" in res:
                        continue
                    add(res.rstrip("/"), f"{label} {p.name}:{lineno}")
        # standalone-launch inconsistency note (diffusion planner package default data_path)
        if p.name == "diffusion_planner.launch.xml" and label.startswith("universe:"):
            m = re.search(r'name="data_path"\s+default="([^"]+)"', text)
            if m and m.group(1).rstrip("/").endswith("ml_models/diffusion_planner"):
                notes.append(
                    f"{label} {p.name}: standalone default data_path={m.group(1)} combined with "
                    "base_model_directory=$(var data_path)/diffusion_planner/v5.0 would resolve to "
                    ".../ml_models/diffusion_planner/diffusion_planner/v5.0. autoware_planning_launch "
                    "always passes data_path=<ml_models> explicitly, so the full stack is unaffected; when "
                    "launching the node standalone pass data_path:=<ml_models>."
                )

    # files named inside the bundles ---------------------------------------------------------------
    for p, label in files:
        if p.name == "diffusion_planner.param.yaml":
            t = p.read_text(errors="replace")
            m = re.search(r"^\s*base_model_directory:\s*(\S.*?)\s*(?:#.*)?$", t, re.M)
            if m:
                for base in resolve(m.group(1), dp, defs):
                    add(base, f"{label} {p.name}:base_model_directory")
                    names = re.findall(r"(?:args_filename|\w*onnx_model_filename):\s*(\S+)", t)
                    for n in names:
                        add(str(Path(base) / n), f"{label} {p.name}:{n}")
    cp = dp / "lidar_centerpoint"
    for variant, required in (("base", True), ("tiny", True), ("sigma", False), ("short_range", False)):
        vdir = cp / variant
        pkg = vdir / "ml_package.param.yaml"
        add(str(vdir), f"launch:lidar_dnn_detector variant '{variant}'", required)
        add(str(pkg), f"launch:lidar_dnn_detector variant '{variant}' (loaded via $(var model_path)/ml_package.param.yaml)", required)
        if pkg.is_file():
            t = pkg.read_text(errors="replace")
            for key in ("encoder_onnx_path", "head_onnx_path", "class_remapper_param_path"):
                m = re.search(rf"^\s*{key}:\s*(\S+)", t, re.M)
                if m:
                    add(str(vdir / m.group(1)), f"universe:autoware_lidar_centerpoint ml_package.param.yaml:{key} ({variant})", required)

    # report ----------------------------------------------------------------------------------------
    missing = 0
    table = []
    for path in sorted(rows):
        r = rows[path]
        pp = Path(path)
        ok = pp.exists()
        kind = "file" if pp.suffix in FILE_SUFFIXES else "dir"
        if ok and kind == "file":
            size = f"{pp.stat().st_size:,} B"
        else:
            size = "dir" if ok else "-"
        if not ok and r["required"]:
            missing += 1
        rel = str(pp.relative_to(dp))
        status = "OK" if ok else ("MISSING" if r["required"] else "absent (optional variant)")
        # rows that are not required are the CenterPoint variants sigma / short_range: Phase 0 needs only base (the
        # default) and tiny, so they are optional, not "core"
        role = r["role"] if r["required"] else "optional (variant)"
        table.append((role, rel, size, status, "; ".join(r["refs"][:3]) + (" ..." if len(r["refs"]) > 3 else "")))

    if a.markdown:
        print(f"data_path = {dp}\n")
        print("| role | path below data_path | size | status | referenced by |")
        print("|---|---|---|---|---|")
        for row in table:
            print("| " + " | ".join(row) + " |")
    else:
        print(f"data_path = {dp}")
        w = max(len(r[1]) for r in table)
        for role, rel, size, status, refs in table:
            print(f"{status:<10} {role:<18} {rel:<{w}}  {size:>16}  <- {refs}")
    print(f"\nchecked {len(table)} distinct paths in {len(files)} launch/param files; missing required: {missing}")
    if out_of_scope:
        print("referenced but out of scope (bundles not fetched here): " + ", ".join(sorted(out_of_scope)))
    for n in notes:
        print("NOTE: " + n)
    sys.exit(1 if missing else 0)


if __name__ == "__main__":
    main()
