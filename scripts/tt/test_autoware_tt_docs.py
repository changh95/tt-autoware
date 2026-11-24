#!/usr/bin/env python3
"""test_autoware_tt_docs.py - lint of README.md, docs/phase4/*.md and the Phase 4 files, chip-free.

  python3 -B -I scripts/tt/test_autoware_tt_docs.py

Hand-run, no pytest. One line per check: `PASS <what>` / `FAIL <what>` / `SKIP <what>: reason`, then a last line
`test_autoware_tt_docs: N checks passed` (or `M FAILED`). Exit 0 when nothing FAILed, else 1. A SKIP never counts as a PASS.

What it checks (the documents must not promise anything the tool does not do):
  - every `bin/autoware-tt ...` command in a code fence or an inline code span of README.md and docs/phase4/README.md names a verb
    whose --help exits 0, and every flag shown exists in that verb's help (or in the global options of `bin/autoware-tt -h`);
  - every verb of `bin/autoware-tt -h` is shown in README.md;
  - every scripts/, bin/, config/, docs/ or overlay/ path named in those two files exists; every relative Markdown link resolves;
  - the plan tables printed in README.md equal the fresh `bin/autoware-tt plan` rows, the module table equals the ini, and the
    measured boot times quoted in README.md occur in the documents they cite;
  - scripts/env.local.sh.example passes `bash -n` and, sourced through scripts/env.sh under a temporary HOME with `set -u`, yields
    the variables the README names;
  - README.md reads from the top for a stranger: the `git clone` line and the repository root, the terms list (Machine 1, QB2, p150a, gr00t,
    pi05 before their first use), what `prefetch --autoware` alone does, the pip line of the PandaSet step, the chip-lock wording, the warm
    estimate equal to the ini's per-profile sum, the launch refusal next to another ttaw-aw-* container; docs/phase4/README.md has no stale
    executable-bit request;
  - both documents say plainly that no run on a clean machine was done; no home-directory path literal outside lines that say
    "Machine 1"; ASCII only; none of the coined words the project forbids;
  - the committed demo snapshot equals a fresh render (SKIP when the stock Autoware workspace is absent);
  - read-only git: no new file is hidden by .gitignore, no new file is larger than 1 MB, and the working tree holds only the Phase 4
    file map plus overlay/README.md (SKIP outside a git checkout, or once the Phase 4 files are committed).
Nothing is written into the repository; temporary files live in a mktemp directory. No chip, container or server is touched:
every bin/autoware-tt call is a --help, a plan, or a demo-diff, with AUTOWARE_TT_NO_CHIP=1 in the environment.
"""
import configparser
import glob
import io
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
BIN = os.path.join(REPO, "bin", "autoware-tt")
README = os.path.join(REPO, "README.md")
PHASE4 = os.path.join(REPO, "docs", "phase4")
PHASE4_README = os.path.join(PHASE4, "README.md")
SNAPSHOT_REL = "docs/phase4/backend-switch-diff.md"
SNAPSHOT = os.path.join(REPO, *SNAPSHOT_REL.split("/"))
INI = os.path.join(REPO, "config", "autoware_tt.ini")
ENV_EXAMPLE = os.path.join(REPO, "scripts", "env.local.sh.example")
TMP = tempfile.mkdtemp(prefix="autoware-tt-docs-test-")

# The coined words that must not appear in any new file. They are spelled with fragments and escapes so that this file does not
# contain them either.
BANNED = ["chip" + " window", "chip" + "-window", "tail" + " shortening",
          "\uce69 \ucc3d", "\uaf2c\ub9ac \uc904\uc774\uae30", "\uce69 \ub2e8\ub3c5 \uce21\uc815 \uc2dc\uac04",
          "\ubc14\ub2e5\uac12", "\uac8c\uc774\ud2b8"]
HOME_LITERAL_RE = re.compile("/ho" + "me/[A-Za-z_]")

# The Phase 4 file map: the only paths the work may add or change (plus PLAN.md, which the lead edits).
FILE_MAP = [
    "config/autoware_tt.ini", "scripts/tt/ttaw_config.py", "scripts/env.local.sh.example",
    "scripts/tt/ttaw_cache.py",
    "scripts/tt/ttaw_backend.py", "overlay/src/autoware_tt/package.xml", "overlay/src/autoware_tt/CMakeLists.txt",
    "overlay/src/autoware_tt/README.md", "overlay/src/autoware_tt/launch/autoware_tt.launch.xml",
    "scripts/tt/autoware_tt.py", "bin/autoware-tt",
    "scripts/tt/test_autoware_tt.py", "scripts/tt/test_autoware_tt_cli.py",
    "README.md", "docs/phase4/README.md", "docs/phase4/backend-switch-diff.md", "scripts/tt/test_autoware_tt_docs.py",
]
# Phase 5 (the cycling rehearsal) adds exactly these thirteen paths; the scope check compares exact paths (and prefixes of allowed entries), not globs.
ALSO_ALLOWED = ["overlay/README.md", "PLAN.md",
                "bin/ttaw-rehearsal", "config/ttaw_p5_plan.json", "scripts/tt/ttaw_p5.py", "scripts/tt/ttaw_p5_lib.py", "scripts/tt/ttaw_p5_extract.py",
                "scripts/tt/ttaw_p5_report.py", "scripts/tt/ttaw_dashboard.py", "scripts/tt/ttaw_p5_testkit.py", "scripts/tt/test_ttaw_p5.py",
                "scripts/tt/test_ttaw_p5_report.py", "docs/phase5/README.md", "docs/phase5/reference_numbers.json", "docs/phase5/dashboard-draft.html"]
NEW_SCRIPTS = [p for p in FILE_MAP if p.endswith((".py", ".sh", ".example", ".ini", ".xml")) or p == "bin/autoware-tt"]

# Measured numbers README.md quotes: (text in README.md, text in the cited document, document). The figure must occur in both.
CITED_NUMBERS = [
    ("120.3 s", "120.3 s", "docs/phase0/tt.md"), ("9.3 s", "9.3 s", "docs/phase0/tt.md"),
    ("30.0 s", "30.0 s", "docs/phase0/tt.md"), ("12.3 s", "12.3 s", "docs/phase0/tt.md"),
    ("18.3 s", "18.3 s", "docs/phase0/tt.md"), ("24.4 s", "24.4 s", "docs/phase0/tt.md"),
    ("66 of 153", "66/153", "docs/phase0/tt.md"),
    ("54.5 s", "54.5", "PLAN.md"), ("52.0 s", "52.0 s", "docs/phase3/bevdet-results.md"),
]

GLOBAL_FLAG_VALUES = {"--layout", "--config", "--set"}     # global flags that take a value


class Results(object):
    passed = 0
    failed = 0
    skipped = 0


def check(cond, what, detail=""):
    if cond:
        Results.passed += 1
        print("PASS %s" % what)
    else:
        Results.failed += 1
        print("FAIL %s" % what)
        for line in str(detail).splitlines()[:16]:
            print("     %s" % line)


def skip(what, reason):
    Results.skipped += 1
    print("SKIP %s: %s" % (what, reason))


def section(fn):
    print("--- %s" % fn.__name__.replace("sec_", "").replace("_", " "))
    try:
        fn()
    except Exception:               # noqa: BLE001
        Results.failed += 1
        print("FAIL %s raised an exception" % fn.__name__)
        for line in traceback.format_exc().splitlines()[-8:]:
            print("     %s" % line)


def read(path):
    with io.open(path, "r", encoding="utf-8", errors="replace") as fh:
        return fh.read()


def repo_path(rel):
    return os.path.join(REPO, *rel.split("/"))


def doc_files():
    """README.md and every Markdown file of docs/phase4 that exists."""
    out = [README] if os.path.isfile(README) else []
    out += sorted(glob.glob(os.path.join(PHASE4, "*.md")))
    return out


def rel(path):
    return os.path.relpath(path, REPO)


def clean_env(**extra):
    """A copy of the environment without AUTOWARE_TT_* and TTAW_* overrides; no chip use is possible from it."""
    env = {k: v for k, v in os.environ.items() if not k.startswith("AUTOWARE_TT_") and not k.startswith("TTAW_")}
    env["AUTOWARE_TT_NO_CHIP"] = "1"
    env.update(extra)
    return env


def cli(args, env=None, timeout=120):
    p = subprocess.run(["bash", BIN] + list(args), env=env if env is not None else clean_env(),
                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT, universal_newlines=True, timeout=timeout)
    return p.returncode, p.stdout


def fresh_home():
    """An empty HOME with TTAW_HOME below it: the plan and help calls then read nothing of the real machine."""
    h = tempfile.mkdtemp(prefix="home-", dir=TMP)
    return h, clean_env(HOME=h, TTAW_HOME=os.path.join(h, "ttaw-phase0"))


# ------------------------------------------------------------------------------------------ help parsing
def top_help():
    rc, out = cli(["--help"])
    return rc, out


def help_verbs(text):
    """The verb names of the VERBS block of `bin/autoware-tt -h` (a two-space indent, then the name)."""
    block = text.split("\nVERBS", 1)[-1].split("\nEXIT CODES", 1)[0]
    return re.findall(r"^  ([a-z][a-z-]*)(?:\s|$)", block, re.M)


def global_flags(text):
    """The flags of the GLOBAL OPTIONS block of `bin/autoware-tt -h` (only those: a verb's flags are not global)."""
    block = text.split("\nGLOBAL OPTIONS", 1)[-1].split("\nVERBS", 1)[0]
    return set(re.findall(r"(?<![\w-])(-{1,2}[A-Za-z][\w-]*)", "\n".join(ln[:22] for ln in block.splitlines())))


def has_flag(help_text, flag):
    return re.search(r"(?<![\w-])%s(?![\w-])" % re.escape(flag), help_text) is not None


# ------------------------------------------------------------------------------------------ command extraction
def fenced_lines(text):
    """Lines inside ``` fences (the fence lines themselves excluded)."""
    inside, out = False, []
    for line in text.splitlines():
        if line.strip().startswith("```"):
            inside = not inside
            continue
        if inside:
            out.append(line)
    return out


def inline_spans(text):
    """Text of inline `code` spans outside fences."""
    outside, inside = [], False
    for line in text.splitlines():
        if line.strip().startswith("```"):
            inside = not inside
            continue
        if not inside:
            outside.append(line)
    return re.findall(r"`([^`\n]+)`", "\n".join(outside))


def commands_in(chunk):
    """Every `bin/autoware-tt ...` command of a line or span, as a token list that starts after `bin/autoware-tt`.
    Shell operators (&& ; |) and a trailing `# comment` end a command."""
    found = []
    for part in re.split(r"&&|\|\||;|\|", chunk):
        if "bin/autoware-tt" not in part:
            continue
        part = part.split("bin/autoware-tt", 1)[1]
        try:
            toks = shlex.split(part, comments=True)
        except ValueError:
            toks = part.split()
        found.append(toks)
    return found


def split_command(toks):
    """-> (verb or None, flags before `--` that are not global values). Global flags with a value are skipped."""
    verb, flags, i = None, [], 0
    while i < len(toks):
        t = toks[i]
        if t == "--":
            break
        if t in GLOBAL_FLAG_VALUES:
            flags.append(t)
            i += 2
            continue
        if t.startswith("-"):
            flags.append(t.split("=", 1)[0])
        elif verb is None and re.match(r"^[a-z][a-z-]*$", t):
            verb = t
        i += 1
    return verb, flags


def all_commands(path):
    text = read(path)
    cmds = []
    for line in fenced_lines(text):
        for toks in commands_in(line):
            cmds.append((line.strip(), toks))
    for span in inline_spans(text):
        for toks in commands_in(span):
            cmds.append((span.strip(), toks))
    return cmds


# ------------------------------------------------------------------------------------------ sections
def sec_files_exist():
    for p in (README, PHASE4_README, SNAPSHOT, ENV_EXAMPLE, BIN):
        check(os.path.isfile(p), "%s exists" % rel(p))
    check(os.path.isfile(INI), "config/autoware_tt.ini exists")


def sec_commands_parse():
    rc, top = top_help()
    check(rc == 0 and "VERBS" in top, "bin/autoware-tt --help exits 0 and has a VERBS block", top[:200])
    verbs = help_verbs(top)
    gflags = global_flags(top)
    check({"--layout", "--config", "--set", "--json", "--dry-run", "--no-color", "-q"} <= gflags, "the global options are found in the help (%s)" % sorted(gflags))
    check(len(verbs) >= 10, "the VERBS block lists the verbs (%d found)" % len(verbs), str(verbs))
    help_cache = {}

    def verb_help(v):
        if v not in help_cache:
            help_cache[v] = cli([v, "-h"])
        return help_cache[v]

    seen_verbs = set()
    for path in (README, PHASE4_README):
        if not os.path.isfile(path):
            continue
        cmds = all_commands(path)
        check(len(cmds) > 0, "%s shows bin/autoware-tt commands (%d)" % (rel(path), len(cmds)))
        bad = []
        for text, toks in cmds:
            verb, flags = split_command(toks)
            for f in flags:
                if f in GLOBAL_FLAG_VALUES or f in gflags:
                    continue
                if verb is None:
                    bad.append("%s: flag %s is not a global option" % (text, f))
                    continue
                if verb not in verbs:
                    continue
                vrc, vout = verb_help(verb)
                if not has_flag(vout, f):
                    bad.append("%s: flag %s is not in `%s -h`" % (text, f, verb))
            if verb is not None:
                if verb not in verbs:
                    bad.append("%s: %r is not a verb of bin/autoware-tt" % (text, verb))
                else:
                    seen_verbs.add(verb)
                    vrc, vout = verb_help(verb)
                    if vrc != 0:
                        bad.append("%s: `%s -h` exits %d" % (text, verb, vrc))
        check(not bad, "%s: every verb exists, its --help exits 0 and every flag shown exists" % rel(path), "\n".join(bad))
    readme_verbs = set()
    if os.path.isfile(README):
        for _, toks in all_commands(README):
            v, _f = split_command(toks)
            if v:
                readme_verbs.add(v)
    missing = [v for v in verbs if v not in readme_verbs]
    check(not missing, "every verb of `bin/autoware-tt -h` is shown in README.md", "missing: %s" % missing)


def path_candidates(text):
    rx = re.compile(r"(?<![\w$~./<>{}-])((?:scripts|bin|config|docs|overlay)/[A-Za-z0-9_.*/+-]*[A-Za-z0-9_*/])")
    out = []
    for m in rx.finditer(text):
        p = m.group(1).rstrip(".,;:")
        out.append(p)
    return sorted(set(out))


def sec_paths_and_links():
    for path in (README, PHASE4_README):
        if not os.path.isfile(path):
            continue
        text = read(path)
        bad = []
        paths = path_candidates(text)
        for p in paths:
            full = repo_path(p.rstrip("/"))
            if "*" in p:
                if not glob.glob(full):
                    bad.append("%s (glob matches nothing)" % p)
            elif not os.path.exists(full):
                bad.append(p)
        check(not bad, "%s: all %d named repository paths exist" % (rel(path), len(paths)), "\n".join(bad))
    for path in doc_files():
        text = read(path)
        base = os.path.dirname(path)
        bad = []
        links = re.findall(r"\[[^\]]*\]\(([^)\s]+)\)", text)
        for target in links:
            if re.match(r"^[a-z][a-z0-9+.-]*:", target) or target.startswith("#"):
                continue
            t = target.split("#", 1)[0]
            if t and not os.path.exists(os.path.normpath(os.path.join(base, t))):
                bad.append(target)
        check(not bad, "%s: all %d Markdown links resolve" % (rel(path), len(links)), "\n".join(bad))


def plan_rows(text):
    """layout name -> list of the first six columns of every table row of a `plan` output (README block or fresh output)."""
    out, name, in_table = {}, None, False
    for line in text.splitlines():
        m = re.match(r"^autoware-tt: layout (\S+)\s+\(config ", line)
        if m:
            name, in_table = m.group(1), False
            out.setdefault(name, [])
            continue
        if name is None:
            continue
        if line.startswith("MODEL "):
            in_table = True
            continue
        if in_table:
            if not line.strip() or line.startswith("  ") or line.startswith("autoware-tt"):
                in_table = False
                continue
            out[name].append(line.split()[:6])
    return out


def sec_markdown_tables():
    for path in (README, PHASE4_README):
        if not os.path.isfile(path):
            continue
        block, bad, inside = [], [], False

        def flush():
            if len(block) > 1:
                counts = [len(re.sub(r"\\\|", "", ln).split("|")) for ln in block]
                if len(set(counts)) != 1:
                    bad.append("table at '%s' has rows of %s cells" % (block[0][:50], sorted(set(counts))))
        for line in read(path).splitlines() + [""]:
            if line.strip().startswith("```"):
                inside = not inside
                continue
            if not inside and line.startswith("|"):
                block.append(line)
            else:
                flush()
                del block[:]
        check(not bad, "%s: every Markdown table has the same number of cells in every row (an unescaped | inside a cell breaks it)" % rel(path), "\n".join(bad))


def sec_plan_tables_match_the_tool():
    if not os.path.isfile(README):
        return
    doc = plan_rows("\n".join(fenced_lines(read(README))))
    check(set(doc) == {"machine1", "qb2"}, "README.md prints the plan of both layouts (%s)" % sorted(doc))
    h, env = fresh_home()
    for layout in ("machine1", "qb2"):
        rc, out = cli(["--layout", layout, "plan"], env=env)
        check(rc == 0 and "layout checks OK" in out, "plan --layout %s exits 0 and the layout checks pass" % layout, out[-300:])
        fresh = plan_rows(out).get(layout, [])
        check(len(fresh) == 5 and doc.get(layout) == fresh,
              "README.md plan table of layout %s equals the fresh rows (model profile chip port container url)" % layout,
              "doc: %s\nfresh: %s" % (doc.get(layout), fresh))
    # the table claims in README.md's text: Machine 1 = chip 0 / port 20000 for every model, QB2 as PLAN.md says
    qb2 = {r[0]: (r[2], r[3]) for r in doc.get("qb2", [])}
    check(qb2.get("centerpoint") == ("0", "20000") and qb2.get("bevformer") == ("1", "20001")
          and qb2.get("yolox") == ("2", "20002") and qb2.get("diffusion-planner") == ("3", "20003"),
          "README.md qb2 table: CenterPoint chip 0, BEVFormer 1, YOLOX 2, Diffusion Planner 3, ports 20000 plus the chip", str(qb2))


def read_ini():
    cp = configparser.RawConfigParser(interpolation=None, delimiters=("=",))
    cp.optionxform = str
    cp.read(INI)
    return cp


def sec_module_table_matches_ini():
    text = read(README)
    cp = read_ini()
    names = [s[len("model."):] for s in cp.sections() if s.startswith("model.")]
    check(len(names) == 5, "the ini has five models (%s)" % names)
    for name in names:
        arg = cp.get("model." + name, "launch_arg")
        integrated = cp.get("model." + name, "integrated").strip() == "yes"
        rows = [ln for ln in text.splitlines() if ln.startswith("| `%s` |" % name)]
        ok = len(rows) == 1 and ("`%s`" % arg) in rows[0] and (("integrated (" in rows[0]) == integrated) \
            and (("replay only" in rows[0]) == (not integrated))
        check(ok, "README.md module table: %s hands over `%s`, %s" % (name, arg, "integrated" if integrated else "replay only"), str(rows))


def sec_numbers_match_cited_docs():
    text = read(README)
    for in_readme, in_doc, doc in CITED_NUMBERS:
        p = repo_path(doc)
        if not os.path.isfile(p):
            skip("%s occurs in %s" % (in_doc, doc), "document not found")
            continue
        check(in_readme in text and in_doc in read(p), "the figure %s quoted in README.md occurs in %s" % (in_readme, doc))
    snap = read(SNAPSHOT) if os.path.isfile(SNAPSHOT) else ""
    check("439" in text and "1709" in text and "439" in snap and "1709" in snap,
          "the 439 and 1709 lines of the README sentence occur in the demo snapshot")
    check("74 s" in text and "superseded" in text, "README.md says the 74 s figure of the early model card is superseded")


def sec_env_example():
    check(subprocess.run(["bash", "-n", ENV_EXAMPLE]).returncode == 0, "scripts/env.local.sh.example passes bash -n")
    h = tempfile.mkdtemp(prefix="env-home-", dir=TMP)
    ttaw = os.path.join(h, "ttaw-phase0")
    os.makedirs(ttaw)
    shutil.copy(ENV_EXAMPLE, os.path.join(ttaw, "env.local.sh"))
    env = {"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "HOME": h}
    names = ["TTAW_HOME", "TTAW_DATA", "AUTOWARE_DATA", "TTAW_CHIP_LOCK", "XDG_RUNTIME_DIR"]
    script = 'set -u; source "$1/scripts/env.sh"; for v in %s DOCKER_HOST; do printf "%%s=%%s\\n" "$v" "${!v-<unset>}"; done' % " ".join(names)
    p = subprocess.run(["bash", "-c", script, "_", REPO], env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True)
    check(p.returncode == 0, "sourcing scripts/env.sh with the example env.local.sh works under set -u in a temporary HOME", p.stderr[-300:])
    got = dict(ln.split("=", 1) for ln in p.stdout.splitlines() if "=" in ln)
    for v in names:
        check(got.get(v, "<unset>") != "<unset>" and got.get(v) != "", "%s is set after sourcing" % v, str(got.get(v)))
    check(got.get("TTAW_HOME") == ttaw, "TTAW_HOME is $HOME/ttaw-phase0", str(got.get("TTAW_HOME")))
    check(all(got.get(v, "").startswith(h) for v in ("TTAW_DATA", "AUTOWARE_DATA", "TTAW_CHIP_LOCK")),
          "TTAW_DATA, AUTOWARE_DATA and TTAW_CHIP_LOCK are relative to $HOME (no machine-specific path)", str(got))
    check(got.get("TTAW_CHIP_LOCK") == os.path.join(ttaw, "ttaw-chip.lock"), "TTAW_CHIP_LOCK defaults to $TTAW_HOME/ttaw-chip.lock", str(got.get("TTAW_CHIP_LOCK")))
    sock = "/run/user/%d/docker.sock" % os.getuid()
    if os.path.exists(sock):
        check(got.get("DOCKER_HOST") == "unix://" + sock, "DOCKER_HOST points at the rootless socket when it exists", str(got.get("DOCKER_HOST")))
    else:
        check(got.get("DOCKER_HOST") == "<unset>", "DOCKER_HOST stays unset when no rootless socket exists", str(got.get("DOCKER_HOST")))
    # a value the caller set wins
    env2 = dict(env, TTAW_CHIP_LOCK=os.path.join(h, "other.lock"))
    p2 = subprocess.run(["bash", "-c", 'set -u; source "$1/scripts/env.sh"; echo "$TTAW_CHIP_LOCK"', "_", REPO], env=env2,
                        stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True)
    check(p2.stdout.strip() == os.path.join(h, "other.lock"), "a TTAW_CHIP_LOCK set by the caller wins over the example", p2.stdout + p2.stderr)
    text = read(README)
    for v in names + ["DOCKER_HOST"]:
        check(v in text, "README.md names %s" % v)
    check("scripts/env.local.sh.example" in text and "env.local.sh" in text, "README.md points at scripts/env.local.sh.example")


def sec_honesty():
    for path in (README, PHASE4_README):
        if not os.path.isfile(path):
            continue
        text = read(path)
        check(re.search(r"no run on a clean machine was done", text, re.I) is not None,
              "%s says plainly that no run on a clean machine was done" % rel(path))
        check("UNVERIFIED" in text or "NOT verified" in text, "%s marks what is not verified" % rel(path))
    if os.path.isfile(PHASE4_README):
        t = read(PHASE4_README)
        check(t.startswith("# ") and "Written 2026-11-23 for PLAN.md Phase 4 on Machine 1. Everything not marked as run is UNVERIFIED." in t,
              "docs/phase4/README.md has the Phase 4 header sentence")
        check("| Item | State | Where |" in t, "docs/phase4/README.md has the Status table (Item | State | Where)")
        check("README alone on a clean environment: NOT RUN" in t, "docs/phase4/README.md states 'README alone on a clean environment: NOT RUN'")
        for word in ("Verification record", "Not run", "Requests to the lead", "Open owner decisions", "Measured cold and warm"):
            check(re.search(r"^#+ .*%s" % re.escape(word), t, re.I | re.M) is not None, "docs/phase4/README.md has a section '%s'" % word)
        claims = [ln.strip() for ln in t.splitlines() if re.search(r"exit condition", ln, re.I) and re.search(r"\bmet\b", ln, re.I)
                  and not re.search(r"\b(not|never|until|cannot)\b", ln, re.I)]
        check(not claims, "docs/phase4/README.md does not claim the exit condition is met", "\n".join(claims))
    if os.path.isfile(SNAPSHOT):
        t = read(SNAPSHOT)
        check("generated by bin/autoware-tt demo-diff --write-doc" in t and "do not edit by hand" in t, "the snapshot says it is generated and not to be edited")
    if os.path.isfile(README):
        t = read(README)
        # section 2: the tools of the install path, including the ones a minimal host lacks
        sec2 = t.split("## 2. ", 1)[-1].split("\n## 3. ", 1)[0]
        check(all(("`%s`" % tool) in sec2 for tool in ("uv", "git", "curl", "unzip", "rsync", "flock", "sha256sum")),
              "README section 2 lists uv, git, curl, unzip, rsync, flock and sha256sum")
        sec1 = t.split("## 1. ", 1)[-1].split("\n## 2. ", 1)[0]
        check(re.search(r"\| 3 \| `bin/autoware-tt prefetch[^`]*` \| [^|]*`uv`[^|]*Docker", sec1) is not None,
              "README section 1: the prefetch row says it needs uv and a Docker daemon besides the network")
        # section 3: the build of the launch-only package is not part of `overlay_sync.sh build`
        sec3 = t.split("## 3. ", 1)[-1].split("\n## 4. ", 1)[0]
        check("does NOT build `autoware_tt`" in sec3 and "overlay_sync.sh build --pin autoware_tt" in sec3 and "UNVERIFIED" in sec3,
              "README section 3 says that `build` does not build autoware_tt and names the --pin command as UNVERIFIED")
        # section 8: the stock files are a prerequisite, the fallback is described as it is, --check never passes unchecked
        sec8 = t.split("## 8. ", 1)[-1].split("\n## 9. ", 1)[0]
        check("Prerequisite" in sec8 and "NOT CHECKED" in sec8 and "exits 3" in sec8,
              "README section 8 names the stock files as a prerequisite and says that --check without them is NOT CHECKED (exit 3)")
        check("IGNORED" in sec8 and "exit 2" in sec8 and "machine1" in sec8,
              "README section 8 says the fallback shows the machine1 snapshot as it is, names what it ignores and refuses another layout (exit 2)")
        core = read(repo_path("scripts/tt/autoware_tt.py"))
        check("`host.tools`" in t and '"host.tools"' in core and "`aw.pkg.autoware_tt`" in t
              and '"aw.pkg.%s" % LAUNCH_PACKAGE' in core and 'LAUNCH_PACKAGE = "autoware_tt"' in core,
              "the doctor item ids that README names (host.tools, aw.pkg.autoware_tt) exist in scripts/tt/autoware_tt.py")


def sec_first_read():
    """What a stranger needs to read first: where the repository comes from, what the terms mean, what a command really does."""
    if not os.path.isfile(README):
        skip("first-read checks", "README.md does not exist")
        return
    t = read(README)
    url = "https://github.com/changh95/tt-autoware.git"
    check("git clone %s" % url in t and re.search(r"git clone \S+ && cd tt-autoware", t) is not None and "repository root" in t,
          "README.md starts with `git clone ... && cd tt-autoware` and says the commands run from the repository root")
    check("checkout already exists" in t and "git status" in t, "README.md says what to do when a checkout already exists")
    try:
        origin = subprocess.run(["git", "-C", REPO, "config", "--get", "remote.origin.url"], stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                universal_newlines=True).stdout.strip()
    except OSError:
        origin = ""
    if origin:
        check(origin == url, "the clone URL in README.md is this repository's origin", "%s vs %s" % (origin, url))
    else:
        skip("the clone URL equals the origin", "no git or no remote.origin.url")
    # terms: Machine 1, QB2, p150a, gr00t and pi05 are explained before their first use
    block = t.split("Terms used below:", 1)
    check(len(block) == 2, "README.md has a 'Terms used below:' list")
    if len(block) == 2:
        head, rest = block
        glossary = rest.split("> **Status", 1)[0]
        for term in ("Machine 1", "QB2", "p150a", "gr00t", "pi05"):
            check(term not in head and ("**" in glossary and term in glossary), "'%s' is first used in the terms list, not before it" % term)
        check("read the machine they run on" in glossary and "doctor" in glossary,
              "the terms list says which commands read the machine they run on (the doctor readings are Machine 1's)")
    # prefetch: the groups switch each other off
    check("alone runs only the two Autoware steps" in t and "fetches no Tenstorrent image and no weights" in t
          and "`prefetch --autoware` adds" not in t, "README.md says `prefetch --autoware` alone runs only the Autoware steps")
    check("bin/autoware-tt prefetch --images --weights --autoware" in t, "the quick start prefetches the Tenstorrent side and the Autoware images in one call")
    # the optional PandaSet step has its install line
    check("python3 -m pip install --user numpy rosbags PyYAML Pillow" in t, "README.md gives the pip line for the PandaSet converter's packages")
    # the chip lock: the template's default is lasting, no edit is needed on a single-user machine
    check("Two edits are yours" not in t and "yours to make" not in t and "needs no edit on a machine that only you use" in t
          and "$TTAW_HOME/ttaw-chip.lock" in t, "README.md says TTAW_CHIP_LOCK needs no edit on a single-user machine (the default is under $TTAW_HOME)")
    check("mkdir -p $HOME/ttaw-phase0" not in t and t.count('mkdir -p "${TTAW_HOME:-$HOME/ttaw-phase0}"') >= 2 and "cp -n scripts/env.local.sh.example" in t,
          "README.md creates the directory from TTAW_HOME and copies the template with `cp -n`")
    ex = read(ENV_EXAMPLE)
    check("cp -n scripts/env.local.sh.example" in ex and " cp scripts/env.local.sh.example" not in ex, "scripts/env.local.sh.example tells to copy with `cp -n`")
    # the warm estimate in the README is the sum of the ini's per-profile figures
    sys.path.insert(0, HERE)
    import ttaw_config
    cfg = ttaw_config.load(environ=dict(clean_env(), HOME=TMP, TTAW_HOME=os.path.join(TMP, "ttaw")))
    total = sum(t_.model.est_cold.get(t_.profile, 0) for t_ in cfg.warm_targets(None))
    check(total == 361 and "361 s" in t and "about 6 minutes" in t and "507" not in t,
          "README.md's warm estimate (361 s, about 6 minutes) is the sum of the ini's per-profile est_cold_s", str(total))
    # launch on a shared machine, the demo screen part and the render directory
    check("ttaw-aw-viz" in t and "TTAW_SIM_ALLOW_OTHER_STACKS=1" in t and "refusing to start: other ttaw-aw-* containers are running" in t,
          "README.md says that launch is refused while another ttaw-aw-* container (the owner's ttaw-aw-viz) runs, and names the override")
    check("demo-diff --part a" in t and "UNMEASURED" in t.upper() and "autoware_tt_params/<layout>" in t,
          "README.md documents demo-diff --part a, the unmeasured BEVDet draft and the default render directory")
    if os.path.isfile(PHASE4_README):
        p4 = read(PHASE4_README)
        check(not re.search(r"set the executable bit", p4), "docs/phase4/README.md has no request to set the executable bit (it is set already)")
        check("ttaw-aw-viz" in p4 and "TTAW_SIM_ALLOW_OTHER_STACKS" in p4 and 'mkdir -p "$WS"' in p4 and "aw_ws" in p4,
              "docs/phase4/README.md documents the launch refusal next to another ttaw-aw-* container and the mkdir of build_overlay.sh --dry-run")
        check("only configurable" in p4 and "not runnable" in p4, "docs/phase4/README.md still says item 2 (a chip per model) is configurable but not runnable until ttserve.sh is device-scoped")


def sec_vocabulary_and_paths():
    bad = []
    for p in doc_files() + [repo_path(r) for r in NEW_SCRIPTS]:
        if not os.path.isfile(p):
            continue
        raw = read(p)
        for w in BANNED:
            if w in raw:
                bad.append("%s contains a banned coined term" % rel(p))
    check(not bad, "no coined vocabulary in README.md, docs/phase4/*.md and the new scripts", "\n".join(bad))
    bad = []
    for p in doc_files():
        for n, line in enumerate(read(p).splitlines(), 1):
            if HOME_LITERAL_RE.search(line) and "Machine 1" not in line:
                bad.append("%s:%d" % (rel(p), n))
    check(not bad, "no home-directory path literal outside lines that say 'Machine 1'", "\n".join(bad))
    bad = []
    for p in doc_files():
        for n, line in enumerate(read(p).splitlines(), 1):
            if any(ord(c) > 127 for c in line):
                bad.append("%s:%d" % (rel(p), n))
    check(not bad, "README.md and docs/phase4/*.md are ASCII only", "\n".join(bad[:10]))


def sec_snapshot_is_current():
    stock_roots = [os.path.join(os.environ.get("TTAW_HOME") or os.path.join(os.path.expanduser("~"), "ttaw-phase0"), d, "src")
                   for d in ("aw_ws", "aw_ws_tt")]
    if not any(os.path.isdir(r) for r in stock_roots):
        skip("demo-diff --check of the committed snapshot", "no stock Autoware workspace (aw_ws/src) on this machine")
        return
    env = clean_env(HOME=os.environ.get("HOME", ""), **({"TTAW_HOME": os.environ["TTAW_HOME"]} if os.environ.get("TTAW_HOME") else {}))
    rc, out = cli(["demo-diff", "--check", SNAPSHOT_REL], env=env)
    check(rc == 0 and "is current" in out, "bin/autoware-tt demo-diff --check %s exits 0" % SNAPSHOT_REL, out[-400:])
    fresh = os.path.join(TMP, "fresh-snapshot.md")
    rc, out = cli(["demo-diff", "--write-doc", "--out", fresh], env=env)
    same = os.path.isfile(fresh) and read(fresh) == read(SNAPSHOT)
    check(rc == 0 and same, "the committed snapshot equals a fresh render (byte for byte)", out[-300:])


def git(*args):
    return subprocess.run(["git", "-C", REPO] + list(args), stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True)


def sec_git_scope():
    if shutil.which("git") is None or git("rev-parse", "--is-inside-work-tree").returncode != 0:
        skip("git checks", "not inside a git checkout")
        return
    st = git("status", "--porcelain", "--untracked-files=all", "--ignored")
    if st.returncode != 0:
        skip("git checks", "git status failed: %s" % st.stderr.strip()[:100])
        return
    entries = []
    for line in st.stdout.splitlines():
        code, path = line[:2], line[3:].strip().strip('"')
        entries.append((code, path))
    ignored = [p for c, p in entries if c == "!!"]
    changed = [(c, p) for c, p in entries if c != "!!"]
    # no new file hidden by .gitignore: ignored entries must be tool droppings, never a file of the file map or a new top-level thing
    allowed_ignored = re.compile(r"(^|/)(__pycache__/|\.omc/)|\.pyc$")
    hidden = [p for p in ignored if not allowed_ignored.search(p)]
    check(not hidden, "no new file is hidden by .gitignore", "\n".join(hidden[:10]))
    for p in FILE_MAP:
        if os.path.isfile(repo_path(p)):
            r = git("check-ignore", "-q", p)
            if r.returncode == 0:
                check(False, "file map path is not git-ignored: %s" % p)
    check(True, "no file of the Phase 4 file map matches a .gitignore pattern")
    big = []
    for _c, p in changed:
        fp = repo_path(p)
        if os.path.isfile(fp) and os.path.getsize(fp) > 1024 * 1024:
            big.append("%s (%d bytes)" % (p, os.path.getsize(fp)))
    check(not big, "no new or changed file is larger than 1 MB", "\n".join(big))
    mine = set(FILE_MAP) | set(ALSO_ALLOWED)
    touched = [p for _c, p in changed]
    if not any(p in FILE_MAP for p in touched):
        skip("the working tree holds only the Phase 4 file map plus overlay/README.md", "no uncommitted Phase 4 file (already committed?)")
        return
    extra = [p for p in touched if p not in mine and not any(m.startswith(p) for m in mine)]
    check(not extra, "git status lists only paths of the Phase 4 file map plus overlay/README.md (and the lead's PLAN.md edit)", "\n".join(extra[:15]))


def main():
    if len(sys.argv) > 1:
        if sys.argv[1] in ("-h", "--help"):
            print(__doc__)
            return 0
        sys.stderr.write("test_autoware_tt_docs: unknown option %s (see --help)\n" % sys.argv[1])
        return 2
    try:
        for fn in (sec_files_exist, sec_commands_parse, sec_paths_and_links, sec_markdown_tables, sec_plan_tables_match_the_tool, sec_module_table_matches_ini,
                   sec_numbers_match_cited_docs, sec_env_example, sec_honesty, sec_first_read, sec_vocabulary_and_paths, sec_snapshot_is_current,
                   sec_git_scope):
            section(fn)
    finally:
        shutil.rmtree(TMP, ignore_errors=True)
    print("")
    if Results.skipped:
        print("(%d checks skipped)" % Results.skipped)
    if Results.failed:
        print("test_autoware_tt_docs: %d FAILED (%d checks passed)" % (Results.failed, Results.passed))
        return 1
    print("test_autoware_tt_docs: %d checks passed" % Results.passed)
    return 0


if __name__ == "__main__":
    sys.exit(main())
