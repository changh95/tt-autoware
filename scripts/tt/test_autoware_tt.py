#!/usr/bin/env python3
"""test_autoware_tt.py - chip-free library tests of the Phase 4 packaging (config, docker guard, renderer, cost tables,
demo screen, cache verdicts, prefetch plan, static guards, frozen-file guards, ROS wrapper structure).

  python3 -B -I scripts/tt/test_autoware_tt.py

Hand-run, no pytest. One line per check: `PASS <what>` / `FAIL <what>` / `SKIP <what>: reason`, then a last line
`test_autoware_tt: N checks passed` (or `M FAILED`). Exit 0 when nothing FAILed, else 1. A SKIP never counts as a PASS.

What it never does: open a Tenstorrent device, start or stop a server or a container, call tt-smi, call tt-model, call
the real docker (a stub `docker` is first on PATH for every call), write into the repository, or write under
~/.cache or $TTAW_HOME (every test uses mktemp directories with HOME and TTAW_HOME overridden). Read-only looks at
real state (installed.json, the pulled manifests, one JIT cache directory, the stock parameter files of the
workspace, the git tags) are marked as such and SKIP when the state is absent. The black-box tests of the command
line itself are in scripts/tt/test_autoware_tt_cli.py.
"""
import ast
import difflib
import hashlib
import json
import os
import py_compile
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
import traceback
import xml.etree.ElementTree as ET

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
import ttaw_backend  # noqa: E402
import ttaw_cache  # noqa: E402
import ttaw_config  # noqa: E402
from ttaw_config import ConfigError, GuardError  # noqa: E402

INI = os.path.join(REPO, "config", "autoware_tt.ini")
REAL_HOME = os.path.expanduser("~")
REAL_TTAW_HOME = os.environ.get("TTAW_HOME") or os.path.join(REAL_HOME, "ttaw-phase0")
PY = sys.executable or "python3"

# The coined words that must not appear in any new file. They are spelled with escapes and fragments here so that this
# file does not contain them either (a lint over the new files must not trip over the test that enforces it).
BANNED = ["chip" + " window", "chip" + "-window", "tail" + " shortening",
          "\uce69 \ucc3d", "\uaf2c\ub9ac \uc904\uc774\uae30", "\uce69 \ub2e8\ub3c5 \uce21\uc815 \uc2dc\uac04",
          "\ubc14\ub2e5\uac12", "\uac8c\uc774\ud2b8"]
HOME_LITERAL_RE = re.compile("/ho" + "me/[A-Za-z_]")

MODELS = ["diffusion-planner", "centerpoint", "yolox", "bevdet", "bevformer"]
EXPECTED_URLS = {
    "diffusion-planner": "http://tt-model-diffusion-planner-p150-default:20000",
    "centerpoint": "http://tt-model-centerpoint-p150-base:20000",
    "yolox": "http://tt-model-yolox-p150-clip6:20000",
    "bevdet": "http://tt-model-bevdet-p150-default:20000",
    "bevformer": "http://tt-model-bevformer-p150-accurate:20000",
}
PINNED_REVISIONS = {   # from the design table; the real installed.json is compared separately
    "yolox": "c8ee921694fea76255660f79916ad02afa59213a",
    "bevformer": "ebb837a0ae52c3e62e65eea55866f0f189842509",
}

TMP = tempfile.mkdtemp(prefix="autoware-tt-test-")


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
        for line in str(detail).splitlines()[:14]:
            print("     %s" % line)


def skip(what, reason):
    Results.skipped += 1
    print("SKIP %s: %s" % (what, reason))


def raises(exc_type, fn, *args, **kwargs):
    """(True, exception) when fn raised exc_type, else (False, None or the other exception)."""
    try:
        fn(*args, **kwargs)
    except exc_type as exc:
        return True, exc
    except Exception as exc:        # noqa: BLE001 - a different exception is a failed expectation, not a crash
        return False, exc
    return False, None


def section(fn):
    print("--- %s" % fn.__name__.replace("sec_", "").replace("_", " "))
    try:
        fn()
    except Exception:               # noqa: BLE001
        Results.failed += 1
        print("FAIL %s raised an exception" % fn.__name__)
        for line in traceback.format_exc().splitlines()[-14:]:
            print("     %s" % line)


def read(path, mode="r"):
    with open(path, mode) as fh:
        return fh.read()


def write(path, data):
    d = os.path.dirname(path)
    if d:
        os.makedirs(d, exist_ok=True)
    with open(path, "wb" if isinstance(data, bytes) else "w") as fh:
        fh.write(data)
    return path


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def run(argv, env=None, cwd=None, timeout=120):
    p = subprocess.run(argv, env=env, cwd=cwd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                       stderr=subprocess.PIPE, timeout=timeout, universal_newlines=True)
    return p.returncode, p.stdout, p.stderr


# ----------------------------------------------------------------------------------------------- stub docker
STUB_DOCKER = r'''#!%(py)s
import json, os, sys
argv = sys.argv[1:]
verb = argv[0] if argv else ""
sub = argv[1] if len(argv) > 1 else ""
ok = (verb in ("ps", "inspect", "images", "version", "info", "pull")
      or (verb == "image" and sub == "inspect") or (verb == "network" and sub in ("ls", "inspect", "create")))
log = os.environ.get("STUB_LOG")
if log:
    with open(log, "a") as fh:
        fh.write(json.dumps({"argv": argv, "forbidden": not ok}) + "\n")
if not ok:
    sys.stderr.write("FORBIDDEN docker %%s\n" %% " ".join(argv))
    sys.exit(99)
if verb == "version":
    if os.environ.get("STUB_DOCKER_SHIM"):
        sys.stderr.write("template parsing error: can't evaluate field Server in type *define.Version (podman)\n")
        sys.exit(125)
    print("28.5.2|Docker Engine - Community")
elif verb == "ps":
    path = os.environ.get("STUB_PS")
    if path and os.path.isfile(path):
        sys.stdout.write(open(path).read())
elif verb == "image":
    tag = argv[-1]
    ids = {}
    path = os.environ.get("STUB_IMAGES")
    if path and os.path.isfile(path):
        for line in open(path):
            parts = line.split()
            if len(parts) == 2:
                ids[parts[0]] = parts[1]
    if tag in ids:
        print(ids[tag])
    else:
        sys.stderr.write("Error: No such image: %%s\n" %% tag)
        sys.exit(1)
sys.exit(0)
'''


def stub_dir():
    d = os.path.join(TMP, "stubs")
    path = os.path.join(d, "docker")
    if not os.path.isfile(path):
        write(path, STUB_DOCKER % {"py": PY})
        os.chmod(path, 0o755)
    return d


def docker_log(env):
    out = []
    try:
        with open(env["STUB_LOG"]) as fh:
            for line in fh:
                if line.strip():
                    out.append(json.loads(line))
    except OSError:
        pass
    return out


def make_env(tag):
    """A fresh isolated world: HOME, TTAW_HOME, caches, stamp dir, HF cache and a stub docker first on PATH."""
    root = os.path.join(TMP, tag)
    for sub in ("home", "ttaw", "ttm", "stamps", "hf"):
        os.makedirs(os.path.join(root, sub), exist_ok=True)
    env = {
        "HOME": os.path.join(root, "home"), "TTAW_HOME": os.path.join(root, "ttaw"),
        "TTAW_CHIP_LOCK": os.path.join(root, "chip.lock"), "TTAW_TTM_CACHE_ROOT": os.path.join(root, "ttm"),
        "TTAW_STAMP_DIR": os.path.join(root, "stamps"), "HF_HUB_CACHE": os.path.join(root, "hf"),
        "PATH": stub_dir() + os.pathsep + os.environ.get("PATH", "/usr/bin:/bin"),
        "STUB_LOG": os.path.join(root, "docker.log"), "STUB_PS": os.path.join(root, "ps.txt"),
        "STUB_IMAGES": os.path.join(root, "images.txt"),
    }
    return root, env


# ----------------------------------------------------------------------------------------------- ini variants
def ini_set(text, section_name, key, value):
    out, in_sec, done = [], False, False
    for line in text.split("\n"):
        s = line.strip()
        if s.startswith("[") and s.endswith("]"):
            in_sec = (s == "[%s]" % section_name)
        if in_sec and not done and re.match(r"^%s\s*=" % re.escape(key), line):
            line, done = "%s = %s" % (key, value), True
        out.append(line)
    if not done:
        raise AssertionError("ini_set: no key %s in [%s]" % (key, section_name))
    return "\n".join(out)


def ini_put(text, section_name, key, value):
    """ini_set for an optional key: when the section has no such key, `key = value` goes right below its header."""
    head = "[%s]\n" % section_name
    if re.search(r"(?m)^%s\s*=" % re.escape(key), text.split(head, 1)[-1].split("\n[", 1)[0]):
        return ini_set(text, section_name, key, value)
    if head not in text:
        raise AssertionError("ini_put: no section [%s]" % section_name)
    return text.replace(head, "%s%s = %s\n" % (head, key, value), 1)


_VARIANT_N = [0]


def load_variant(text, layout="machine1", sets=(), env=None):
    _VARIANT_N[0] += 1
    path = write(os.path.join(TMP, "variants", "v%d.ini" % _VARIANT_N[0]), text)
    return ttaw_config.load(config_path=path, layout=layout, sets=sets, environ=env or BASE_ENV)


BASE_ENV = {"HOME": os.path.join(TMP, "basehome"), "TTAW_HOME": os.path.join(TMP, "basettaw"),
            "TTAW_CHIP_LOCK": os.path.join(TMP, "baselock", "chip.lock"), "PATH": os.environ.get("PATH", "")}


def problems_of(text, layout="machine1", sets=()):
    return load_variant(text, layout, sets).problems()


# ================================================================================================ 1. config
def sec_config():
    check(os.path.isfile(INI), "config/autoware_tt.ini exists")
    cfg = ttaw_config.load(environ=BASE_ENV)
    check(cfg.layout == "machine1", "default layout is machine1", cfg.layout)
    check(cfg.problems() == [], "machine1 layout has no problems", "\n".join(cfg.problems()))
    qb2 = ttaw_config.load(layout="qb2", environ=BASE_ENV)
    check(qb2.problems() == [], "qb2 layout has no problems", "\n".join(qb2.problems()))
    check(list(cfg.models) == MODELS, "models are in the design order", str(list(cfg.models)))
    for name in MODELS:
        t = cfg.target(name)
        check(t.url == EXPECTED_URLS[name], "machine1 URL of %s equals today's hard-coded default" % name,
              "%s != %s" % (t.url, EXPECTED_URLS[name]))
    bt = cfg.target("bevformer")
    check(bt.container == "tt-model-bevformer-p150-accurate" and "-default" not in bt.url,
          "bevformer is ...-accurate, never ...-default", bt.container)
    check("default" not in cfg.find("bevformer").profiles, "bevformer has no 'default' profile")
    check(cfg.find("bevformer").serve_profile == "accurate", "bevformer serve profile is accurate")
    check(cfg.find("bev").name == "bevformer" and cfg.find("planner").name == "diffusion-planner"
          and cfg.find("dp").name == "diffusion-planner" and cfg.find("cp").name == "centerpoint",
          "aliases resolve (bev, planner, dp, cp)")
    check(cfg.find("centerpoint-p150").name == "centerpoint", "package name resolves")
    check(raises(ConfigError, cfg.find, "nope")[0], "unknown model raises ConfigError")
    check(raises(ConfigError, cfg.target, "centerpoint", "nope")[0], "unknown profile raises ConfigError")
    check(cfg.target("centerpoint:tiny").profile == "tiny"
          and cfg.target("centerpoint:tiny").container == "tt-model-centerpoint-p150-tiny",
          "model:profile spec resolves")

    check(cfg.chips() == [0] and not cfg.concurrent, "machine1: one chip (0), concurrent=no", "%s %s" % (cfg.chips(), cfg.concurrent))
    check(all(cfg.rows[n] == (0, 20000) for n in MODELS), "machine1: every model on chip 0, port 20000", str(cfg.rows))
    check(cfg.enabled == [], "machine1: enabled is empty (name a model)")
    check(all(cfg.target(n).lock == BASE_ENV["TTAW_CHIP_LOCK"] for n in MODELS), "machine1: lock is exactly TTAW_CHIP_LOCK")

    check(qb2.concurrent and qb2.enabled == ["centerpoint", "bevformer", "yolox", "diffusion-planner"],
          "qb2: concurrent, enabled set is centerpoint bevformer yolox diffusion-planner", str(qb2.enabled))
    chips = [qb2.rows[n][0] for n in qb2.enabled]
    ports = [qb2.rows[n][1] for n in qb2.enabled]
    check(sorted(chips) == [0, 1, 2, 3], "qb2: enabled models sit on chips 0..3, one each", str(chips))
    check(len(set(ports)) == 4, "qb2: enabled models have four distinct ports", str(ports))
    locks = [qb2.target(n).lock for n in qb2.enabled]
    check(len(set(locks)) == 4, "qb2: four distinct lock files", str(locks))
    base = BASE_ENV["TTAW_CHIP_LOCK"]
    check(qb2.target("centerpoint").lock == base, "qb2: chip 0 lock is the exact TTAW_CHIP_LOCK")
    check(qb2.target("diffusion-planner").lock == base[:-len(".lock")] + ".chip3.lock",
          "qb2: chip N>0 lock is <base>.chip<N>.lock", qb2.target("diffusion-planner").lock)
    env_override = dict(BASE_ENV, AUTOWARE_TT_LOCK_3=os.path.join(TMP, "other3.lock"))
    q2 = ttaw_config.load(layout="qb2", environ=env_override)
    check(q2.target("diffusion-planner").lock == os.path.join(TMP, "other3.lock"), "AUTOWARE_TT_LOCK_<N> overrides the derived lock")
    check(q2.target("centerpoint").lock == base, "AUTOWARE_TT_LOCK_3 does not touch chip 0")
    check(qb2.lock_for(0) == base and qb2.lock_for(2).endswith(".chip2.lock"), "lock_for(chip)")
    check(qb2.target("diffusion-planner").state_file == os.path.join(BASE_ENV["TTAW_HOME"], "run", "ttserve",
                                                                    "tt-model-diffusion-planner-p150-default.state"),
          "state file is $TTAW_HOME/run/ttserve/<container>.state")
    check(cfg.target("centerpoint").cache_dir == os.path.join(BASE_ENV["HOME"], ".cache", "tt-model", "centerpoint-p150"),
          "jit cache dir is <cache_root>/<package> (default ~/.cache/tt-model)", cfg.target("centerpoint").cache_dir)
    envc = dict(BASE_ENV, TTAW_TTM_CACHE_ROOT=os.path.join(TMP, "othercache"))
    check(ttaw_config.load(environ=envc).target("centerpoint").cache_dir == os.path.join(TMP, "othercache", "centerpoint-p150"),
          "TTAW_TTM_CACHE_ROOT moves the cache root")

    text = read(INI)
    for name, m in cfg.models.items():
        check(re.match(r"^[0-9a-f]{40}$", m.revision) and re.match(r"^[0-9a-f]{40}$", m.weights_revision),
              "%s: revision and weights_revision are 40 hex" % name)
        check(isinstance(m.timeout_ms, int) and m.timeout_ms > 0, "%s: timeout_ms is a positive int" % name, str(m.timeout_ms))
        body = text.split("[model.%s]" % name, 1)[1].split("\n[", 1)[0]
        check(re.search(r"^timeout_ms\s*=\s*[0-9]+\s*$", body, re.M) is not None,
              "%s: timeout_ms is written explicitly in the ini" % name)
        check(m.image == "tt-model/%s:%s" % (m.package, m.image.split(":")[-1]) and len(m.image.split(":")[-1]) == 12,
              "%s: image reads tt-model/<package>:<12 hex>" % name, m.image)
    check(cfg.find("bevformer").timeout_ms > 0, "bevformer has an explicit request timeout (the node refuses to start without it)")
    for name, rev in PINNED_REVISIONS.items():
        check(cfg.find(name).revision == rev, "%s pins package revision %s" % (name, rev[:8]))
    check([cfg.find(n).integrated for n in MODELS] == [True, True, False, False, False],
          "only the planner and CenterPoint have an integrated launch")

    # --set overrides and environment overrides
    c3 = ttaw_config.load(layout="qb2", sets=["chip.centerpoint=2", "port.centerpoint=20055", "profile.centerpoint=tiny",
                                                "host.network=othernet"], environ=BASE_ENV)
    t = c3.target("centerpoint")
    check((t.chip, t.port, t.profile) == (2, 20055, "tiny") and t.container.endswith("-tiny"),
          "--set chip/port/profile override the layout row and the serve profile", repr(t))
    check(c3.host["network"] == "othernet", "--set host.<key> overrides [host]")
    c4 = ttaw_config.load(environ=dict(BASE_ENV, AUTOWARE_TT_NETWORK="fromenv"))
    check(c4.host["network"] == "fromenv", "AUTOWARE_TT_<KEY> overrides [host]")
    c5 = ttaw_config.load(sets=["host.network=fromset"], environ=dict(BASE_ENV, AUTOWARE_TT_NETWORK="fromenv"))
    check(c5.host["network"] == "fromset", "--set beats the environment")
    check(ttaw_config.load(environ=dict(BASE_ENV, AUTOWARE_TT_LAYOUT="qb2")).layout == "qb2", "AUTOWARE_TT_LAYOUT picks the layout")
    for bad in (["chip.nope=1"], ["port.centerpoint=abc"], ["bogus.centerpoint=1"], ["host.nokey=1"], ["profile.centerpoint=zzz"],
                ["chip.centerpoint"]):
        check(raises(ConfigError, ttaw_config.load, sets=bad, environ=BASE_ENV)[0], "--set %s raises ConfigError" % bad[0])
    check(raises(ConfigError, ttaw_config.load, layout="nolayout", environ=BASE_ENV)[0], "unknown layout raises ConfigError")
    check(raises(ConfigError, ttaw_config.load, config_path=os.path.join(TMP, "no.ini"), environ=BASE_ENV)[0],
          "missing ini raises ConfigError")

    # problems() fires for each rule
    rules = [
        ("duplicate container name", lambda: problems_of(ini_set(text, "model.yolox", "package", "centerpoint-p150")), "container|package"),
        ("different chips, same port", lambda: problems_of(text, "qb2", ["port.yolox=20000"]), "port"),
        ("two enabled models on one chip", lambda: problems_of(text, "qb2", ["chip.yolox=0"]), "share chip|chip 0"),
        ("bad revision", lambda: problems_of(ini_set(text, "model.centerpoint", "revision", "abc123")), "revision"),
        ("bad weights revision", lambda: problems_of(ini_set(text, "model.centerpoint", "weights_revision", "XYZ")), "weights_revision"),
        ("serve_profile not in profiles", lambda: problems_of(ini_set(text, "model.centerpoint", "serve_profile", "nope")), "serve_profile"),
        ("warm_profiles not a subset", lambda: problems_of(ini_set(text, "model.centerpoint", "warm_profiles", "base huge")), "warm_profiles"),
        ("concurrent=no with two enabled", lambda: problems_of(ini_set(text, "layout.machine1", "enabled", "centerpoint yolox")), "concurrent"),
        ("absolute stock path", lambda: problems_of(ini_set(text, "model.yolox", "stock", "/etc/passwd")), "stock"),
        ("'..' in diff_doc", lambda: problems_of(ini_set(text, "model.yolox", "diff_doc", "../x.md")), "diff_doc"),
        ("timeout_ms zero", lambda: problems_of(ini_set(text, "model.bevformer", "timeout_ms", "0")), "timeout_ms"),
        ("timeout_ms not a number", lambda: problems_of(ini_set(text, "model.bevformer", "timeout_ms", "soon")), "timeout_ms"),
        ("module/inject mismatch", lambda: problems_of(ini_set(text, "model.diffusion-planner", "inject", "after_ros_params")), "inject"),
        ("port out of range", lambda: problems_of(ini_set(text, "layout.machine1", "yolox", "chip=0 port=80")), "port"),
        ("negative chip", lambda: problems_of(ini_set(text, "layout.machine1", "yolox", "chip=-1 port=20000")), "chip"),
        ("unsafe characters in a value", lambda: problems_of(ini_set(text, "model.yolox", "launch_arg", "a;b")), "characters"),
        ("est_cold_s: one number for two warm profiles", lambda: problems_of(ini_set(text, "model.centerpoint", "est_cold_s", "54")), "est_cold_s is one number"),
        ("est_cold_s: a profile that is not a warm profile", lambda: problems_of(ini_set(text, "model.centerpoint", "est_cold_s", "base:30 huge:5")), "not a warm profile"),
        ("est_cold_s: a warm profile without an estimate", lambda: problems_of(ini_set(text, "model.centerpoint", "est_cold_s", "base:30")), "no estimate for warm profile"),
        ("est_cold_s: an entry that is not profile:seconds", lambda: problems_of(ini_set(text, "model.centerpoint", "est_cold_s", "base=30 tiny=18")), "must read"),
        ("est_cold_s: a profile listed twice", lambda: problems_of(ini_set(text, "model.centerpoint", "est_cold_s", "base:30 base:31 tiny:18")), "twice"),
        ("timeout_draft that is not yes or no", lambda: problems_of(ini_set(text, "model.bevdet", "timeout_draft", "maybe")), "timeout_draft"),
        ("warm_requests 0", lambda: problems_of(ini_put(text, "model.yolox", "warm_requests", "0")), "warm_requests must be in 1..1000, got 0"),
        ("warm_requests 1001", lambda: problems_of(ini_put(text, "model.yolox", "warm_requests", "1001")), "warm_requests must be in 1..1000, got 1001"),
        ("warm_requests not a number", lambda: problems_of(ini_put(text, "model.yolox", "warm_requests", "x")), "warm_requests is not an integer: 'x'"),
        ("warm_requests empty", lambda: problems_of(ini_put(text, "model.yolox", "warm_requests", "")), "warm_requests is not an integer: ''"),
        ("a misspelt warm_requests key is an unknown key", lambda: problems_of(text.replace("[model.bevdet]\n", "[model.bevdet]\nwarm_request = 5\n", 1)),
         "unknown key 'warm_request'"),
        ("model without a row", lambda: problems_of(re.sub(r"(?m)^bevdet = chip=0 port=20000\n", "", text, count=1)), "no row|bevdet"),
        ("row for an unknown model", lambda: problems_of(text.replace("bevformer = chip=0 port=20000\n",
                                                                       "bevformer = chip=0 port=20000\nghost = chip=0 port=20000\n", 1)), "unknown model"),
    ]
    for what, fn, want in rules:
        try:
            found = fn()
        except ConfigError as exc:
            found = [str(exc)]
        hit = [p for p in found if re.search(want, p)]
        check(bool(found) and bool(hit), "problems() fires: %s" % what, "got: %s" % (found[:3],))

    # est_cold_s is one estimate per warm profile (not the whole-package figure repeated for each profile)
    est = dict((n, cfg.find(n).est_cold) for n in MODELS)
    check(est["centerpoint"] == {"base": 30, "tiny": 18} and est["bevformer"] == {"accurate": 54, "fast": 32},
          "est_cold_s: CenterPoint and BEVFormer carry one figure per warm profile (30 and 18, 54 and 32)", str(est))
    check(est["diffusion-planner"] == {"default": 120} and est["yolox"] == {"clip6": 55} and est["bevdet"] == {"default": 52},
          "est_cold_s: a one-profile model keeps its single figure for that profile", str(est))
    check(all(sorted(est[n]) == sorted(cfg.find(n).warm_profiles) for n in MODELS), "est_cold_s names exactly the warm profiles of every model")
    check(all(cfg.find(n).est_cold_s == sum(est[n].values()) for n in MODELS), "Model.est_cold_s is the sum of the per-profile figures")
    total = sum(t.model.est_cold.get(t.profile, 0) for t in cfg.warm_targets(None))
    check(total == 361, "the 7 warm boots add up to 361 s (about 6 minutes), the figure the README gives", str(total))
    check(cfg.find("bevdet").timeout_draft and not any(cfg.find(n).timeout_draft for n in MODELS if n != "bevdet"),
          "timeout_draft is yes for BEVDet (the 300 ms draft) and for no other model")
    # warm_requests: the mechanism is tested on variants of the ini, so the shipped value is pinned by ONE check only
    check(cfg.find("yolox").warm_requests == 64,
          "SHIPPED STOPGAP PIN: [model.yolox] warm_requests = 64 in config/autoware_tt.ini (the YOLOX one-time pause, "
          "docs/phase5/yolox-stall.md); after the revert to 1 this is the one check to update", str(cfg.find("yolox").warm_requests))
    check(all(cfg.find(n).warm_requests == 1 and "warm_requests" not in cfg.find(n).raw for n in MODELS if n != "yolox"),
          "warm_requests: every model but YOLOX has no key in the shipped ini and gets the default 1")
    v7 = load_variant(ini_put(text, "model.yolox", "warm_requests", "7"))
    wr = dict((n, v7.find(n).warm_requests) for n in MODELS)
    check(v7.problems() == [] and wr == {"diffusion-planner": 1, "centerpoint": 1, "yolox": 7, "bevdet": 1, "bevformer": 1},
          "warm_requests: a variant with 7 for YOLOX gives YOLOX 7 and every model without the key 1", str(wr))
    no_key = load_variant(re.sub(r"(?m)^warm_requests\s*=.*\n", "", text))
    check(no_key.problems() == [] and all(no_key.find(n).warm_requests == 1 for n in MODELS) and "warm_requests" not in no_key.find("yolox").raw,
          "warm_requests: an ini without the key is valid and every model gets 1", "\n".join(no_key.problems()))
    for value, want in (("1", 1), ("1000", 1000)):
        v = load_variant(ini_put(text, "model.yolox", "warm_requests", value))
        check(v.problems() == [] and v.find("yolox").warm_requests == want, "warm_requests = %s (a bound of 1..1000) is valid" % value,
              "\n".join(v.problems()))

    # the ini names no path into data or weights
    bad_values = []
    for line in text.split("\n"):
        s = line.strip()
        if not s or s.startswith("#") or s.startswith("["):
            continue
        key, _, value = s.partition("=")
        value = value.strip()
        if value[:1] in ("/", "~", "$") or re.search(r"ttaw-phase0|huggingface|autoware_data|\.onnx|\.engine|\.safetensors", value):
            if key.strip() != "note":
                bad_values.append(s)
    check(not bad_values, "no value in the ini points at data, weights, engines or caches", "\n".join(bad_values))

    # mini CLI
    cli = [PY, "-B", "-I", os.path.join(HERE, "ttaw_config.py")]
    rc, out, err = run(cli + ["check"], env=_clean_env())
    check(rc == 0 and "config OK" in out, "ttaw_config.py check exits 0", out + err)
    rc, out, err = run(cli + ["show", "--layout", "qb2"], env=_clean_env())
    check(rc == 0 and "20003" in out and "tt-model-bevformer-p150-accurate" in out, "ttaw_config.py show --layout qb2 prints the table", out + err)
    rc, out, err = run(cli + ["check", "--layout", "nope"], env=_clean_env())
    check(rc == 2, "ttaw_config.py check --layout nope exits 2", "%d %s" % (rc, err))
    rc, out, err = run(cli + ["-h"], env=_clean_env())
    check(rc == 0 and "check" in out, "ttaw_config.py -h exits 0")
    rc, out, err = run(cli + ["frobnicate"], env=_clean_env())
    check(rc == 2, "ttaw_config.py with an unknown verb exits 2")
    bad_ini = write(os.path.join(TMP, "variants", "warm0.ini"), ini_put(text, "model.yolox", "warm_requests", "0"))
    rc, out, err = run(cli + ["check", "--config", bad_ini], env=_clean_env())
    check(rc == 2 and "PROBLEM: model.yolox: warm_requests must be in 1..1000, got 0" in err and "config OK" not in out,
          "ttaw_config.py check flags warm_requests = 0 (exit 2)", "%d %s %s" % (rc, out, err))


def _clean_env(**extra):
    env = {"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "HOME": os.path.join(TMP, "cleanhome"),
           "TTAW_HOME": os.path.join(TMP, "cleanttaw"), "TTAW_CHIP_LOCK": os.path.join(TMP, "cleanlock", "c.lock")}
    env.update(extra)
    return env


def sec_config_against_real_pins():
    cfg = ttaw_config.load(environ=BASE_ENV)
    root = os.path.join(REAL_HOME, ".cache", "tt-model")
    inst_path = os.path.join(root, "installed.json")
    if not os.path.isfile(inst_path):
        skip("ini pins equal the real installed.json and pulled manifests", "%s does not exist" % inst_path)
        return
    installed = json.loads(read(inst_path))
    for name, m in cfg.models.items():
        entry = installed.get(m.repo)
        if entry is None:
            skip("%s: pins equal installed.json" % name, "%s is not installed on this host" % m.repo)
            continue
        check(entry.get("revision") == m.revision, "%s: ini revision equals installed.json" % name,
              "%s vs %s" % (m.revision, entry.get("revision")))
        check(entry.get("image") == m.image, "%s: ini image tag equals installed.json" % name, "%s vs %s" % (m.image, entry.get("image")))
        check(sorted(entry.get("profiles") or []) == sorted(m.profiles), "%s: ini profiles equal installed.json" % name,
              "%s vs %s" % (m.profiles, entry.get("profiles")))
        mpath = os.path.join(root, "pulled", m.repo.replace("/", "__"), "tt_kernel_manifest.json")
        if not os.path.isfile(mpath):
            skip("%s: weights pin equals the pulled manifest" % name, "no manifest")
            continue
        weights = json.loads(read(mpath)).get("weights") or {}
        check(weights.get("repo_id") == m.weights_repo and weights.get("revision") == m.weights_revision,
              "%s: weights repo and revision equal the pulled manifest" % name,
              "%s@%s vs %s@%s" % (m.weights_repo, m.weights_revision, weights.get("repo_id"), weights.get("revision")))


# ================================================================================================ 2. safe_docker
def sec_safe_docker():
    root, env = make_env("docker")
    write(env["STUB_PS"], "")
    allowed = [["ps"], ["ps", "--format", "{{.Names}}"], ["inspect", "x"], ["images"], ["version"], ["info"],
               ["image", "inspect", "--format", "{{.Id}}", "t:1"], ["network", "ls"], ["network", "inspect", "ttaw"],
               ["network", "create", "ttaw"]]
    for args in allowed:
        before = len(docker_log(env))
        rc, out, err = ttaw_config.safe_docker(args, environ=env)
        log = docker_log(env)
        check(rc in (0, 1) and len(log) == before + 1 and log[-1]["argv"] == args and not log[-1]["forbidden"],
              "safe_docker passes `%s` to the stub" % " ".join(args), "rc=%s log=%s" % (rc, log[-1:]))
    forbidden = [["run", "x"], ["stop", "c"], ["kill", "c"], ["rm", "c"], ["restart", "c"], ["exec", "c", "ls"], ["start", "c"],
                 ["compose", "up"], ["prune"], ["rmi", "x"], ["network", "rm", "ttaw"], ["network", "connect", "a", "b"],
                 ["network", "prune"], ["image", "rm", "x"], ["image", "prune"], ["container", "rm", "c"],
                 ["system", "prune"], ["volume", "rm", "v"], ["cp", "a", "b"], ["pause", "c"], ["create", "x"], ["build", "."],
                 ["load"], ["commit", "c"], ["tag", "a", "b"], ["login"], ["push", "x"], ["pull", "x"], ["--help"],
                 ["-H", "tcp://x", "run", "x"], [], ["network"], ["image"]]
    for args in forbidden:
        before = len(docker_log(env))
        ok, exc = raises(GuardError, ttaw_config.safe_docker, args, environ=env)
        check(ok and len(docker_log(env)) == before, "safe_docker refuses `%s` before spawning anything" % " ".join(args),
              "raised=%r log grew by %d" % (exc, len(docker_log(env)) - before))
    ok, exc = raises(GuardError, ttaw_config.safe_docker, "ps", environ=env)
    check(ok, "safe_docker refuses a string instead of a list")
    before = len(docker_log(env))
    rc, out, err = ttaw_config.safe_docker(["pull", "img:1"], environ=env, allow_pull=True)
    log = docker_log(env)
    check(rc == 0 and len(log) == before + 1 and log[-1]["argv"] == ["pull", "img:1"], "pull passes only with allow_pull=True")
    ok, exc = raises(GuardError, ttaw_config.safe_docker, ["run", "img:1"], environ=env, allow_pull=True)
    check(ok, "allow_pull=True does not open `run`")
    empty = os.path.join(root, "emptybin")
    os.makedirs(empty, exist_ok=True)
    res = ttaw_config.safe_docker(["ps"], environ={"PATH": empty})
    check(res == (127, "", "docker not found"), "a missing docker binary gives (127, '', 'docker not found')", repr(res))

    # safe_docker_stream: the same allowlist, and the output arrives while docker runs
    class Recorder(object):
        def __init__(self):
            self.writes = []

        def write(self, text):
            self.writes.append((time.monotonic(), text))

        def flush(self):
            pass

        def text(self):
            return "".join(t for _, t in self.writes)

    write(env["STUB_LOG"], "")
    rec = Recorder()
    for args in (["run", "x"], ["stop", "c"], ["kill", "c"], ["rm", "c"], ["exec", "c", "ls"], ["pull", "x"], ["network", "rm", "ttaw"], ["image", "rm", "x"], []):
        ok, exc = raises(GuardError, ttaw_config.safe_docker_stream, args, environ=env, out=rec)
        check(ok and docker_log(env) == [] and rec.writes == [], "safe_docker_stream refuses `%s` before spawning anything" % " ".join(args), repr(exc))
    ok, exc = raises(GuardError, ttaw_config.safe_docker_stream, ["run", "x"], environ=env, allow_pull=True, out=rec)
    check(ok and docker_log(env) == [], "safe_docker_stream: allow_pull=True does not open `run`")
    rc = ttaw_config.safe_docker_stream(["pull", "img:1"], environ=env, allow_pull=True, out=rec)
    check(rc == 0 and docker_log(env)[-1]["argv"] == ["pull", "img:1"], "safe_docker_stream passes `pull` with allow_pull=True", repr(docker_log(env)[-1:]))
    slow = os.path.join(root, "slowbin")
    os.makedirs(slow, exist_ok=True)
    stub = write(os.path.join(slow, "docker"), "#!%s\nimport sys, time\nsys.stdout.write('layer a: Pull complete\\n')\nsys.stdout.flush()\n"
                 "time.sleep(0.8)\nsys.stderr.write('layer b: Downloading\\n')\nsys.stderr.flush()\ntime.sleep(0.1)\nprint('Status: Downloaded newer image')\n" % PY)
    os.chmod(stub, 0o755)
    rec = Recorder()
    rc = ttaw_config.safe_docker_stream(["pull", "img:1"], environ={"PATH": slow}, allow_pull=True, out=rec)
    first, last = rec.writes[0][0], rec.writes[-1][0]
    check(rc == 0 and [t for _, t in rec.writes] == ["layer a: Pull complete\n", "layer b: Downloading\n", "Status: Downloaded newer image\n"],
          "safe_docker_stream writes stdout and stderr, merged, line by line", repr(rec.writes))
    check(last - first >= 0.6, "safe_docker_stream shows the first line while docker is still running (%.2f s before the last one)" % (last - first))
    hang = os.path.join(root, "hangbin")
    os.makedirs(hang, exist_ok=True)
    stub = write(os.path.join(hang, "docker"), "#!%s\nimport sys, time\nprint('started')\nsys.stdout.flush()\ntime.sleep(30)\n" % PY)
    os.chmod(stub, 0o755)
    rec = Recorder()
    t0 = time.monotonic()
    rc = ttaw_config.safe_docker_stream(["pull", "img:1"], environ={"PATH": hang}, timeout=1, allow_pull=True, out=rec)
    check(rc == 124 and time.monotonic() - t0 < 10 and "timed out" in rec.text() and "started" in rec.text(),
          "safe_docker_stream: a pull that exceeds its timeout is asked to stop (SIGTERM) and gives 124", "%s %r" % (rc, rec.text()))
    rec = Recorder()
    rc = ttaw_config.safe_docker_stream(["pull", "img:1"], environ={"PATH": empty}, allow_pull=True, out=rec)
    check(rc == 127 and "docker not found" in rec.text(), "safe_docker_stream: a missing docker binary gives 127 and a message", repr(rec.text()))


# ================================================================================================ 3. renderer
PLANNER = '''# This file is managed by sync-params workflow.
# DO NOT EDIT THIS FILE DIRECTLY.
#
/**:
  ros__parameters:
    plugins_path: $(find-pkg-share autoware_tensorrt_plugins)/plugins/libautoware_tensorrt_plugins.so
    model:
      type: "multi_step"
      backend: "tensorrt" # "tensorrt" "ort_cpu" "ort_cuda" "ort_tensorrt"
      precision: "fp32"
      use_cuda_graph: false
      base_model_directory: $(var data_path)/diffusion_planner/v5.0
    postprocess:
      backend_note: none
'''
CENTERPOINT = '''# This file is managed by sync-params workflow.
#
/**:
  ros__parameters:
    cloud_capacity: 2000000
    post_process_params:
      circle_nms_dist_threshold: 0.5
      iou_nms_threshold: 0.1
    densification_params:
      world_frame_id: map
'''
YOLOX = '''/**:
  ros__parameters:

    # refine segmentation mask by overlay roi class
    # disable when sematic segmentation accuracy is good enough
    is_roi_overlap_segmentation: true

    score_threshold: 0.35
    nms_threshold: 0.7
    precision: "int8" # Operation precision to be used on inference.
'''
BEVDET = '''/**:
    ros__parameters:
      # weight files
      onnx_path: "$(var model_path)/$(var model_name).onnx"
      debug_mode: false
      precision: "fp16" # "fp16" or "fp32"
      data_params:
        camera_count: 6
        cams: ["CAM_FRONT_LEFT", "CAM_FRONT", "CAM_FRONT_RIGHT"]
      post_process_params:
        # post-process params
        score_threshold: 0.2
        class_names: ["car", "truck"]
'''
BEVFORMER = '''/**:
  # cspell:ignore thre

  ros__parameters:
    data_params:
      CAM_NUM: 6
      cams: ["CAM_FRONT_LEFT", "CAM_FRONT"]
    model_params:
      bev_h: 150
      bev_w: 150
    post_process_params:
      score_thre: 0.1
      class_names: ["car", "truck"]
'''
FIXTURES = {"diffusion-planner": PLANNER, "centerpoint": CENTERPOINT, "yolox": YOLOX, "bevdet": BEVDET, "bevformer": BEVFORMER}
INSERT_INDENT = {"centerpoint": 4, "yolox": 4, "bevdet": 6, "bevformer": 4}   # indent of the children of ros__parameters
GENERATORS = {"diffusion-planner": "make_tt_param.py", "centerpoint": "make_tt_cp_param.py", "yolox": "make_tt_yolox_param.py",
              "bevdet": "make_tt_bevdet_param.py", "bevformer": "make_tt_bevformer_param.py"}


def line_ops(stock, rendered):
    a, b = stock.splitlines(True), rendered.splitlines(True)
    sm = difflib.SequenceMatcher(None, a, b, autojunk=False)
    removed = added = equal = 0
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            equal += i2 - i1
        else:
            removed += i2 - i1
            added += j2 - j1
    return removed, added, equal, len(a)


def expected_block(name, url, timeout):
    if name == "diffusion-planner":
        pad = " " * 6
        return [pad + 'backend: "tt" # "tensorrt" "ort_cpu" "ort_cuda" "ort_tensorrt"', pad + "tt:",
                pad + '  server_url: "%s"' % url, pad + "  request_timeout_ms: %d" % timeout]
    pad = " " * INSERT_INDENT[name]
    return [pad + 'backend: "tt"', pad + "tt:", pad + '  server_url: "%s"' % url, pad + "  request_timeout_ms: %d" % timeout]


def write_workspace(root, texts=None):
    """A workspace <root>/src/<stock path> for every model, from the synthetic fixtures. Returns the workspace dir."""
    cfg = ttaw_config.load(environ=BASE_ENV)
    for name, m in cfg.models.items():
        write(os.path.join(root, "src", m.stock), (texts or FIXTURES)[name])
    return root


def sec_renderer():
    cfg = ttaw_config.load(environ=BASE_ENV)
    for name in MODELS:
        m = cfg.find(name)
        t = cfg.target(name)
        stock = FIXTURES[name]
        planner = name == "diffusion-planner"
        out = ttaw_backend.render(m, stock, t.url, m.timeout_ms)
        removed, added, equal, total = line_ops(stock, out)
        want = (1, 4) if planner else (0, 4)
        check((removed, added) == want and equal == total - want[0], "%s: diff is %d removed + %d added, every other line equal" % ((name,) + want),
              "got removed=%d added=%d equal=%d of %d" % (removed, added, equal, total))
        check(ttaw_backend.diff_counts(stock, out) == want, "%s: diff_counts == %s" % (name, want), str(ttaw_backend.diff_counts(stock, out)))
        body = ttaw_backend.diff_body(stock, out)
        plus = [l[1:] for l in body if l.startswith("+")]
        minus = [l[1:] for l in body if l.startswith("-")]
        check(plus == expected_block(name, t.url, m.timeout_ms), "%s: the four added lines, text and indent" % name,
              "got %s" % plus)
        check(len(minus) == (1 if planner else 0) and (not planner or 'backend: "tensorrt"' in minus[0]),
              "%s: removed lines are %s" % (name, "only the tensorrt backend line" if planner else "none"), str(minus))
        check(all(l[:1] in "+-" for l in body) and not any(l.startswith(("---", "+++", "@@")) for l in body),
              "%s: diff_body has no file or hunk headers" % name)
        check(out.splitlines()[0] == stock.splitlines()[0] and "# generated" not in out, "%s: first line unchanged, no generated header" % name)
        check(ttaw_backend.render(m, stock, t.url, m.timeout_ms) == out, "%s: rendering twice is identical" % name)
        check(ttaw_backend.render(m, stock, t.url, m.timeout_ms, backend="tensorrt") == stock, "%s: render(tensorrt) is a byte copy" % name)
        crlf = stock.replace("\n", "\r\n")
        out_crlf = ttaw_backend.render(m, crlf, t.url, m.timeout_ms)
        check(out_crlf == out.replace("\n", "\r\n") and out_crlf.count("\n") == out_crlf.count("\r\n"),
              "%s: CRLF input keeps CRLF on every line, inserted ones included" % name)
        nonl = stock.rstrip("\n")
        out_nonl = ttaw_backend.render(m, nonl, t.url, m.timeout_ms)
        check(not out_nonl.endswith("\n") and out_nonl == out.rstrip("\n"), "%s: a missing trailing newline stays missing" % name)
        # refusals
        ok, exc = raises(ttaw_backend.RenderError, ttaw_backend.render, m, out, t.url, m.timeout_ms)
        check(ok, "%s: RenderError when the stock already has backend/tt (render twice)" % name, repr(exc))
        ok, exc = raises(ttaw_backend.RenderError, ttaw_backend.render, m, stock + "  tt:\n", t.url, m.timeout_ms)
        check(ok, "%s: RenderError when the stock already has a tt: section" % name, repr(exc))
        ok, exc = raises(ttaw_backend.RenderError, ttaw_backend.render, m, "a: 1\nb: 2\n", t.url, m.timeout_ms)
        check(ok, "%s: RenderError when the layout anchor is missing" % name, repr(exc))
        ok, exc = raises(ttaw_backend.RenderError, ttaw_backend.render, m, stock, 'http://x"\nevil: 1', m.timeout_ms)
        check(ok, "%s: RenderError for a server URL that could inject YAML" % name, repr(exc))
        ok, exc = raises(ttaw_backend.RenderError, ttaw_backend.render, m, stock, t.url, m.timeout_ms, backend="onnx")
        check(ok, "%s: RenderError for an unknown backend name" % name, repr(exc))
    # the two layouts that break the anchor rules
    m = cfg.find("centerpoint")
    doubled = CENTERPOINT.replace("    cloud_capacity", "  ros__parameters:\n    cloud_capacity", 1)
    check(raises(ttaw_backend.RenderError, ttaw_backend.render, m, doubled, "http://h:1", 150)[0], "RenderError when ros__parameters: occurs twice")
    p = cfg.find("diffusion-planner")
    no_backend = PLANNER.replace('      backend: "tensorrt" # "tensorrt" "ort_cpu" "ort_cuda" "ort_tensorrt"\n', "")
    check(raises(ttaw_backend.RenderError, ttaw_backend.render, p, no_backend, "http://h:1", 80)[0], "planner: RenderError when there is no backend line")
    two = PLANNER.replace('      precision: "fp32"\n', '      precision: "fp32"\n      backend: "tensorrt"\n')
    check(raises(ttaw_backend.RenderError, ttaw_backend.render, p, two, "http://h:1", 80)[0], "planner: RenderError for two backend lines")
    wrong_parent = PLANNER.replace('      backend: "tensorrt" # "tensorrt" "ort_cpu" "ort_cuda" "ort_tensorrt"\n', "").replace(
        "      backend_note: none\n", '      backend: "tensorrt"\n')
    check(raises(ttaw_backend.RenderError, ttaw_backend.render, p, wrong_parent, "http://h:1", 80)[0],
          "planner: RenderError when backend is not under model:")
    unified = ttaw_backend.unified(PLANNER, ttaw_backend.render(p, PLANNER, "http://h:1", 80), "planner")
    check(unified[0] == "--- stock/planner" and unified[1] == "+++ tt/planner", "unified() names the files stock/<label> and tt/<label>", str(unified[:2]))

    # verify()
    notes = []
    for name in MODELS:
        m = cfg.find(name)
        t = cfg.target(name)
        out = ttaw_backend.render(m, FIXTURES[name], t.url, m.timeout_ms)
        found = ttaw_backend.verify(m, FIXTURES[name], out, notes=notes, url=t.url, timeout_ms=m.timeout_ms)
        check(found == [], "%s: verify(stock, rendered) finds no problem" % name, "\n".join(found))
    check(ttaw_backend.verify(m, BEVFORMER, BEVFORMER, notes=[]) != [], "verify() flags a rendered text equal to the stock")
    check(ttaw_backend.verify(m, BEVFORMER, "# header\n" + ttaw_backend.render(m, BEVFORMER, "http://h:1", 450), notes=[]) != [],
          "verify() flags an added header line")
    check(ttaw_backend.verify(m, BEVFORMER, ttaw_backend.render(m, BEVFORMER, "http://h:1", 450).replace("score_thre: 0.1", "score_thre: 0.2"),
                              notes=[]) != [], "verify() flags a changed stock line")
    if _yaml() is None:
        check(any("SKIP" in n for n in notes), "verify() prints a SKIP notice (not a pass) when PyYAML is missing")


def _yaml():
    try:
        import yaml
        return yaml
    except ImportError:
        return None


def run_generator(name, stock_path, url, timeout, dst):
    script = os.path.join(REPO, "scripts", "autoware", GENERATORS[name])
    args = [PY, "-B", "-I", script, "--src", stock_path, "--dst", dst, "--server-url", url]
    if name != "diffusion-planner":
        args += ["--timeout-ms", str(timeout)]
    rc, out, err = run(args, env=_clean_env(), timeout=60)
    return rc, out + err


def compare_with_generators(label, stock_for):
    yaml = _yaml()
    if yaml is None:
        skip("%s: rendered YAML equals the real generator output" % label, "PyYAML is not importable")
        return
    cfg = ttaw_config.load(environ=BASE_ENV)
    for name in MODELS:
        m = cfg.find(name)
        path = stock_for(name)
        if path is None:
            skip("%s: %s equals the real generator output" % (label, name), "stock file not found")
            continue
        url = cfg.target(name).url
        timeout = 80 if name == "diffusion-planner" else m.timeout_ms
        dst = os.path.join(TMP, "gen", label, name + ".yaml")
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        rc, text = run_generator(name, path, url, timeout, dst)
        if rc != 0:
            check(False, "%s: %s generator ran" % (label, name), text)
            continue
        rendered = ttaw_backend.render(m, read(path), url, timeout)
        got, want = yaml.safe_load(rendered), yaml.safe_load(read(dst))
        if name == "diffusion-planner":
            tt = got["/**"]["ros__parameters"]["model"]["tt"]
            if tt.get("request_timeout_ms") == 80:      # the node default: the old generator does not write it
                del tt["request_timeout_ms"]
        check(got == want, "%s: %s parsed output equals make_tt_*_param.py" % (label, name),
              "rendered=%s\n generator=%s" % (json.dumps(got, sort_keys=True)[:300], json.dumps(want, sort_keys=True)[:300]))


def sec_renderer_vs_generators():
    ws = write_workspace(os.path.join(TMP, "synthws"))
    cfg = ttaw_config.load(environ=BASE_ENV)
    compare_with_generators("synthetic", lambda n: os.path.join(ws, "src", cfg.find(n).stock))
    real = os.path.join(REAL_TTAW_HOME, "aw_ws", "src")
    if not os.path.isdir(real):
        skip("real stock files", "%s does not exist" % real)
        return
    compare_with_generators("real", lambda n: (os.path.join(real, cfg.find(n).stock)
                                               if os.path.isfile(os.path.join(real, cfg.find(n).stock)) else None))
    for name in MODELS:
        m = cfg.find(name)
        p = os.path.join(real, m.stock)
        if not os.path.isfile(p):
            skip("real stock file of %s" % name, "missing")
            continue
        text = read(p)
        t = cfg.target(name)
        out = ttaw_backend.render(m, text, t.url, m.timeout_ms)
        want = (1, 4) if name == "diffusion-planner" else (0, 4)
        removed, added, equal, total = line_ops(text, out)
        check((removed, added) == want and equal == total - want[0], "real %s: %d removed + %d added, every other line equal" % ((name,) + want),
              "%d/%d/%d of %d" % (removed, added, equal, total))
        check(out.splitlines()[0] == text.splitlines()[0] and "# generated" not in out, "real %s: first line unchanged" % name)
        check(ttaw_backend.verify(m, text, out, notes=[], url=t.url, timeout_ms=m.timeout_ms) == [], "real %s: verify() finds no problem" % name)
        check(ttaw_backend.render(m, text, t.url, m.timeout_ms, backend="tensorrt") == text, "real %s: render(tensorrt) is a byte copy" % name)


def sec_render_all():
    cfg = ttaw_config.load(environ=BASE_ENV)
    ws = write_workspace(os.path.join(TMP, "ws_ra"))
    out_dir = os.path.join(TMP, "ra_out")
    meta = ttaw_backend.render_all(cfg, out_dir, ws_roots=[ws])
    files = sorted(os.listdir(out_dir))
    check(files == sorted(["%s.param.yaml" % n for n in MODELS] + ["render.json"]), "render_all writes <model>.param.yaml x5 and render.json", str(files))
    on_disk = json.loads(read(os.path.join(out_dir, "render.json")))
    check(on_disk == json.loads(json.dumps(meta)), "render.json equals the returned dict")
    check(set(on_disk) >= {"schema", "layout", "config_sha256", "models"} and on_disk["layout"] == "machine1"
          and on_disk["config_sha256"] == sha256_bytes(read(INI, "rb")), "render.json has schema, layout and the sha256 of the ini")
    ok = True
    for n in MODELS:
        entry = on_disk["models"][n]
        out_path = os.path.join(out_dir, "%s.param.yaml" % n)
        m = cfg.find(n)
        ok = ok and entry["output_sha256"] == sha256_bytes(read(out_path, "rb")) and entry["stock_sha256"] == sha256_bytes(
            FIXTURES[n].encode("utf-8")) and entry["url"] == cfg.target(n).url and entry["timeout_ms"] == m.timeout_ms \
            and entry["launch_arg"] == m.launch_arg
    check(ok, "render.json: stock and output digests, url, timeout and launch_arg of every model")
    check(read(os.path.join(out_dir, "centerpoint.param.yaml")) == ttaw_backend.render(
        cfg.find("centerpoint"), CENTERPOINT, cfg.target("centerpoint").url, cfg.find("centerpoint").timeout_ms), "the written file is the rendered text")
    only = os.path.join(TMP, "ra_only")
    ttaw_backend.render_all(cfg, only, names=["yolox", "bev"], ws_roots=[ws])
    check(sorted(os.listdir(only)) == ["bevformer.param.yaml", "render.json", "yolox.param.yaml"], "render_all honours a model selection and aliases")
    inside = os.path.join(REPO, "tmp-render-must-not-exist-%d" % os.getpid())
    ok, exc = raises(ttaw_backend.RenderError, ttaw_backend.render_all, cfg, inside, ws_roots=[ws])
    check(ok and not os.path.exists(inside), "render_all refuses an out dir inside the repository and creates nothing", repr(exc))
    inws = os.path.join(cfg.ttaw_home, "aw_ws", "src", "x")
    ok, exc = raises(ttaw_backend.RenderError, ttaw_backend.render_all, cfg, inws, ws_roots=[ws])
    check(ok and not os.path.exists(inws), "render_all refuses an out dir inside the baseline workspace", repr(exc))
    ok, exc = raises(Exception, ttaw_backend.render_all, cfg, os.path.join(TMP, "ra_none"), ws_roots=[os.path.join(TMP, "nows")])
    check(ok and not os.path.exists(os.path.join(TMP, "ra_none", "render.json")), "render_all with no stock files fails and writes no render.json", repr(exc))
    path, text = ttaw_backend.stock_text(cfg, "centerpoint", [ws])
    check(path == os.path.join(ws, "src", cfg.find("centerpoint").stock) and text == CENTERPOINT, "stock_text returns (path, text) of the stock file")
    check(ttaw_backend.stock_text(cfg, "centerpoint", [os.path.join(ws, "src")])[1] == CENTERPOINT, "stock_text accepts a src directory as the root")
    # untouched workspace
    before = sha256_bytes(read(os.path.join(ws, "src", cfg.find("centerpoint").stock), "rb"))
    ttaw_backend.render_all(cfg, os.path.join(TMP, "ra_out2"), ws_roots=[ws])
    after = sha256_bytes(read(os.path.join(ws, "src", cfg.find("centerpoint").stock), "rb"))
    check(before == after, "render_all never modifies the workspace")


# ================================================================================================ 4. cost tables and demo
PHASE1_STYLE = """# count doc (phase 1 column order: Raw, Raw -w, Code)

| Row | Content | Files | Added | Removed | Raw | Raw -w | Code | Code -w |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **H** | **node, production code** | 8 | 430 | 9 | **439** | 437 | **333** | 331 |
| H1 | adapter | 2 | 360 | 0 | 360 | 360 | 259 | 259 |
| T | tests | 4 | 1,874 | 0 | 1,874 | 1,874 | 1,668 | 1,668 |
| C | shared client | 21 | 4,383 | 0 | 4,383 | 4,383 | 3,771 | 3,771 |
| B1 | baseline, NOT removed | 6 | - | - | 1,216 | - | 953 | - |
| B2 | ONNX Runtime backend | 2 | - | - | 600 | - | 507 | - |

## The sentence for the booth

> **In the Autoware node, giving the planner a backend took 439 changed lines of production code** (333 without comments).

More text that is not the sentence.
"""
PHASE3_STYLE = """# count doc (phase 3 column order: Raw, Code, Raw -w)

| Row | Content | Files | Added | Removed | Raw | Code | Raw -w | Code -w |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| H1 | adapter | 2 | 587 | 0 | 587 | 469 | 587 | 469 |
| **H** | **node (H1 + H2)** | 7 | 740 | 6 | **746** | **616** | 734 | 604 |
| T | tests | 7 | 2639 | 0 | 2639 | 2365 | 2639 | 2365 |
| C | client (unchanged) | 0 | | | 0 | | | |
| G2 | glue with a @GLUE@ text in the Content cell | 5 | | | 683 | 554 | | |
| B1 | baseline, NOT removed | 15 | | | 1985 | | | |
""".replace("@GLUE@", "chip" + "-window")   # a Content cell with the coined term: it must never be copied anywhere


def fake_repo_with_docs(tag):
    """A fake repo root holding the five count docs named by the ini, in both column orders."""
    cfg = ttaw_config.load(environ=BASE_ENV)
    root = os.path.join(TMP, tag)
    for name, m in cfg.models.items():
        style = PHASE1_STYLE if name in ("diffusion-planner", "bevdet") else PHASE3_STYLE
        write(os.path.join(root, m.diff_doc), style)
    return root


def sec_cost_tables():
    cfg = ttaw_config.load(environ=BASE_ENV)
    # synthetic fixture, both column orders
    fake = fake_repo_with_docs("fakerepo")
    c = ttaw_config.load(environ=BASE_ENV)
    c.repo_root = lambda: fake
    costs = ttaw_backend.parse_cost_tables(c)
    p, cp = costs["diffusion-planner"], costs["centerpoint"]
    check((p["H"]["raw"], p["H"]["code"], p["H"]["files"], p["H"]["added"], p["H"]["removed"]) == (439, 333, 8, 430, 9),
          "phase 1 column order (Raw, Raw -w, Code): H = 439 raw / 333 code", str(p["H"]))
    check(p["T"]["raw"] == 1874 and p["C"]["raw"] == 4383 and p["B1"]["raw"] == 1216 and p["B1"]["code"] == 953,
          "thousands separators and bold markers are stripped", str(p))
    check(p["B1"]["added"] is None and p["B2"]["raw"] == 600, "a '-' cell is None, B2 is read for the planner", str(p["B2"]))
    check((cp["H"]["raw"], cp["H"]["code"]) == (746, 616), "phase 3 column order (Raw, Code, Raw -w): H = 746 raw / 616 code (not 734/604)", str(cp["H"]))
    check(cp["C"]["raw"] == 0 and cp["C"]["code"] is None and cp["B1"]["raw"] == 1985 and cp["B2"] is None,
          "empty cells are None, a doc without a B2 row gives None", str(cp))
    check(all(isinstance(v, (int, type(None))) for k in ("H", "T", "C", "B1") for v in costs["yolox"][k].values()),
          "parsed rows hold only ints or None (never a Content cell)")
    check(not any("content" in str(k).lower() for e in costs.values() for r in ("H", "T", "C", "B1") for k in e[r]), "no Content key in the parsed rows")
    check(costs["bevdet"]["doc"] == c.find("bevdet").diff_doc and len(costs["bevdet"]["sha12"]) == 12, "doc path and sha12 are reported")
    booth = ttaw_backend.booth_sentence(c)
    check(booth == "**In the Autoware node, giving the planner a backend took 439 changed lines of production code** (333 without comments).",
          "booth_sentence is the blockquote under the heading, verbatim without '> '", booth)
    # failures
    bad = os.path.join(TMP, "badrepo")
    shutil.copytree(fake, bad)
    path = os.path.join(bad, c.find("yolox").diff_doc)
    write(path, PHASE3_STYLE.replace("| **H** |", "| Hx |"))
    c2 = ttaw_config.load(environ=BASE_ENV)
    c2.repo_root = lambda: bad
    check(raises(ttaw_backend.BackendDocError, ttaw_backend.parse_cost_tables, c2)[0], "BackendDocError when row H is missing")
    write(path, PHASE3_STYLE.replace("| Raw |", "| Lines |"))
    check(raises(ttaw_backend.BackendDocError, ttaw_backend.parse_cost_tables, c2)[0], "BackendDocError when the Raw column is missing")
    os.unlink(path)
    check(raises(ttaw_backend.BackendDocError, ttaw_backend.parse_cost_tables, c2)[0], "BackendDocError when a count doc is missing")
    write(path, PHASE3_STYLE)
    os.unlink(os.path.join(bad, c.find("diffusion-planner").diff_doc))
    check(raises(ttaw_backend.BackendDocError, ttaw_backend.booth_sentence, c2)[0], "BackendDocError when the booth doc is missing")
    write(os.path.join(bad, c.find("diffusion-planner").diff_doc), PHASE1_STYLE.replace("## The sentence for the booth", "## Other"))
    check(raises(ttaw_backend.BackendDocError, ttaw_backend.booth_sentence, c2)[0], "BackendDocError when the booth heading is missing")

    # the real docs of the repo (a snapshot of HEAD 3acd52c: update these numbers if the count docs are regenerated)
    real = ttaw_backend.parse_cost_tables(cfg)
    want_h = {"diffusion-planner": (439, 333), "centerpoint": (746, 616), "yolox": (814, 664), "bevdet": (1426, 1233), "bevformer": (1709, 1464)}
    for name in MODELS:
        r = real[name]
        check(all(r[k] is not None for k in ("H", "T", "C", "B1")), "real docs: %s has rows H, T, C, B1" % name)
        check((r["H"]["raw"], r["H"]["code"]) == want_h[name],
              "real docs: %s H raw/code = %d/%d (snapshot of the docs at HEAD 3acd52c; update this test if they are regenerated)" % ((name,) + want_h[name]),
              "got %s" % (r["H"],))
        check(r["H"]["raw"] > 0 and r["T"]["raw"] > 0 and r["B1"]["raw"] > 0, "real docs: %s H, T, B1 are positive ints" % name)
        check(r["H"]["code"] <= r["H"]["raw"] and r["T"]["code"] <= r["T"]["raw"], "real docs: %s code <= raw" % name)
        check(r["C"]["raw"] is None or (isinstance(r["C"]["raw"], int) and r["C"]["raw"] >= 0), "real docs: %s C is a non-negative int" % name)
    check(real["diffusion-planner"]["B2"] is not None and real["diffusion-planner"]["B2"]["raw"] > 0, "real docs: the planner has B2 (ONNX Runtime)")
    check(real["diffusion-planner"]["C"]["raw"] > 0, "real docs: the planner doc holds the shared client row C")
    # note: the bevformer doc has a B2 row with another meaning (other host code, not an ONNX Runtime backend), so only the
    # planner's B2 is the ONNX Runtime row; the demo screen must show a B2 number for the planner only (checked below)
    check(real["diffusion-planner"]["B2"]["raw"] == 600 and real["centerpoint"]["B2"] is None and real["yolox"]["B2"] is None
          and real["bevdet"]["B2"] is None, "real docs: B2 of the planner is the ONNX Runtime row (600 raw lines); CenterPoint, YOLOX and BEVDet have none")
    doc = read(os.path.join(REPO, cfg.find("diffusion-planner").diff_doc))
    m = re.search(r"^## The sentence for the booth\s*\n\s*\n> (.*)$", doc, re.M)
    check(m is not None and ttaw_backend.booth_sentence(cfg) == m.group(1), "real docs: booth sentence equals the blockquote line of the Phase 1 doc",
          ttaw_backend.booth_sentence(cfg)[:120])


def screen_lines(text):
    return text.rstrip("\n").split("\n")


def sec_demo_screen():
    cfg = ttaw_config.load(environ=BASE_ENV)
    ws = write_workspace(os.path.join(TMP, "ws_demo"))
    text = ttaw_backend.demo_screen(cfg, ws_roots=[ws], width=100)
    lines = screen_lines(text)
    check(max(len(l) for l in lines) <= 100, "demo screen: every line fits in 100 columns", str(max(len(l) for l in lines)))
    check(all(ord(ch) < 128 for ch in text), "demo screen is ASCII")
    check(text.endswith("\n") and "\x1b" not in text, "demo screen ends with a newline and has no colour codes by default")
    for head in ("A. WHAT YOU CHANGE TO SWITCH", "B. WHAT IT COST TO ADD THE tt BACKEND", "C. THE SENTENCE FOR THE BOOTH"):
        check(head in text, "demo screen has section '%s'" % head[:2])
    check(text.count("(1 removed, 4 added)") == 1 and text.count("(0 removed, 4 added)") == 4,
          "section A: planner (1 removed, 4 added), the four others (0 removed, 4 added)")
    check("handed over by: diffusion_planner_param_path  integrated launch: yes" in text
          and "handed over by: yolox_param_path  integrated launch: replay only" in text, "section A: module headers with launch_arg and launch mode")
    check("# generated by make_tt" not in text, "the raw diff of the old generators is never shown")
    check(cfg.target("centerpoint").url in text and cfg.target("diffusion-planner").url in text, "section A shows the layout URLs")
    costs = ttaw_backend.parse_cost_tables(cfg)
    raw = sum(costs[n]["H"]["raw"] for n in MODELS)
    code = sum(costs[n]["H"]["code"] for n in MODELS)
    check("H over the five modules: %d / %d" % (raw, code) in text, "section B: the sum line is the arithmetic of the parsed rows (%d / %d)" % (raw, code))
    check("C shared client autoware_tt_client: %d raw lines, written once" % costs["diffusion-planner"]["C"]["raw"] in text, "section B: shared client line")
    booth = ttaw_backend.booth_sentence(cfg)
    plain = ttaw_backend.plain_text(booth)
    flat = " ".join(w for l in lines for w in l.split())
    check(" ".join(plain.split()) in flat, "section C: the Phase 1 booth sentence is shown in full, without its Markdown markers")
    check("**" in booth and "`" in booth and "**" not in text and "`" not in text,
          "the terminal screen carries no ** or backtick (the source sentence has both; the snapshot keeps them)", str([l for l in lines if "**" in l or "`" in l][:2]))
    for needle in ("not removed", "not counted", "ONNX Runtime", "Both numbers belong on the same screen", "PLAN.md:107"):
        check(needle in flat, "section C caveat present: %s" % needle)
    check("439 vs 600" in flat, "section C: planner H is compared with the ONNX Runtime backend (439 vs 600)")
    b2_other = ttaw_backend.parse_cost_tables(cfg)["bevformer"]["B2"]
    check(b2_other is None or str(b2_other["raw"]) not in text, "section B shows a B2 number for the planner only (bevformer's B2 row means something else)")
    t80 = ttaw_backend.demo_screen(cfg, ws_roots=[ws], width=80)
    l80 = screen_lines(t80)
    check(max(len(l) for l in l80) <= 80 and not any(l.endswith("...") for l in l80), "width 80: every line fits and nothing is cut with '...'",
          "%d %s" % (max(len(l) for l in l80), [l for l in l80 if l.endswith("...")][:2]))
    check(" ".join(plain.split()) in " ".join(w for l in l80 for w in l.split()), "width 80: the booth sentence is complete")
    q = ttaw_config.load(layout="qb2", environ=BASE_ENV)
    tq = ttaw_backend.demo_screen(q, ws_roots=[ws], width=100)
    check(all((":%d" % p) in tq for p in (20000, 20001, 20002, 20003)), "qb2: section A shows four different ports")
    only = ttaw_backend.demo_screen(cfg, ws_roots=[ws], width=100, models=["centerpoint"])
    check("centerpoint  handed over by" in only and "yolox  handed over by" not in only, "demo_screen(models=[...]) limits section A")
    # one selected module: grammar of the sum line and of the port caveat
    check("H over the one" not in only and "one modules" not in only and "H of the module shown: 746 / 616" in only,
          "one module selected: 'H of the module shown: 746 / 616', not 'H over the one modules'", [l for l in screen_lines(only) if l.startswith("H ")][0])
    flat_only = " ".join(only.split())
    check("the port is 746 raw lines of production code for the module shown" in flat_only and "746 to 746" not in flat_only,
          "one module selected: the caveat says 'the port is 746 raw lines ...', not '746 to 746'")
    two = ttaw_backend.demo_screen(cfg, ws_roots=[ws], width=100, models=["centerpoint", "yolox"])
    check("H over the two modules: 1560 / 1280" in two, "two modules selected: 'H over the two modules: 1560 / 1280'", [l for l in screen_lines(two) if l.startswith("H ")])
    check("which is not among the modules shown above" in flat_only and "which is not among" not in text,
          "a selection without the planner says the booth sentence is about the Diffusion Planner; the full screen does not")
    # parts: part A alone is the 4-line diffs
    pa = ttaw_backend.demo_screen(cfg, ws_roots=[ws], width=100, parts=["a"])
    la = screen_lines(pa)
    check("A. WHAT YOU CHANGE TO SWITCH" in pa and "B. WHAT IT COST" not in pa and "C. THE SENTENCE" not in pa and "H over the" not in pa,
          "parts=['a']: section A only")
    check(pa.count("(1 removed, 4 added)") == 1 and pa.count("(0 removed, 4 added)") == 4 and len(la) <= 46 and len(la) < len(lines) * 0.6,
          "parts=['a']: all five 4-line diffs, in at most 46 lines (the full screen has %d)" % len(lines), "%d lines" % len(la))
    one_a = ttaw_backend.demo_screen(cfg, ws_roots=[ws], width=100, models=["diffusion-planner"], parts=["A"])
    check(len(screen_lines(one_a)) <= 20 and "diffusion-planner  handed over by" in one_a and "centerpoint  handed over by" not in one_a,
          "parts=['A'] with one model fits 20 lines (the case is ignored)", "%d lines" % len(screen_lines(one_a)))
    check(ttaw_backend.demo_screen(cfg, ws_roots=[ws], width=100, parts=["a", "b", "c"]) == text
          and ttaw_backend.demo_screen(cfg, ws_roots=[ws], width=100, parts=["c", "b", "a"]) == text,
          "parts=all three (in any order) is the full screen")
    pbc = ttaw_backend.demo_screen(cfg, ws_roots=[ws], width=100, parts=["c", "b"])
    check("A. WHAT YOU CHANGE" not in pbc and pbc.index("B. WHAT IT COST") < pbc.index("C. THE SENTENCE"), "parts=['c','b']: B then C, in screen order")
    check(raises(ValueError, ttaw_backend.demo_screen, cfg, ws_roots=[ws], parts=["d"])[0], "an unknown part raises ValueError")
    # the BEVDet request deadline is an unmeasured draft: marked on the screen, but only where BEVDet is shown
    check("note: request_timeout_ms 300 is an UNMEASURED DRAFT" in " ".join(text.split()) and "bevdet 300 ms is an unmeasured draft" in " ".join(text.split()),
          "the screen marks the BEVDet 300 ms deadline as an UNMEASURED DRAFT (a note under the diff and a caveat)")
    check("UNMEASURED DRAFT" not in only and "unmeasured draft" not in " ".join(only.split()), "a screen without BEVDet does not mention the draft")
    check(text.count("UNMEASURED DRAFT") == 1, "exactly one module (bevdet) carries the draft note", str(text.count("UNMEASURED DRAFT")))
    colored = ttaw_backend.demo_screen(cfg, ws_roots=[ws], width=100, color=True)
    check("\x1b[" in colored, "color=True adds colour codes")

    # no stock file at all: the committed snapshot, or BackendDocError when that is missing too
    empty_ws = os.path.join(TMP, "ws_none")
    os.makedirs(empty_ws, exist_ok=True)
    snap = ttaw_backend.snapshot_path(cfg)
    if os.path.isfile(snap):
        fb = ttaw_backend.demo_screen(cfg, ws_roots=[empty_ws], width=100)
        check("SKIP" in fb.split("\n", 1)[0] and ttaw_backend.SNAPSHOT_HEADER in fb, "no stock file: one-line notice, then the committed snapshot")
        check("layout machine1, all models, wrapped at 100 columns" in fb.split("\n", 1)[0] and "IGNORED" not in fb.split("\n", 1)[0],
              "the notice states layout, models and width of the snapshot and ignores nothing at the defaults")
        fb2 = ttaw_backend.demo_screen(cfg, ws_roots=[empty_ws], width=80, models=["centerpoint"])
        check("IGNORED: MODEL centerpoint, --width 80" in fb2.split("\n", 1)[0] and fb2.split("\n", 1)[1] == fb.split("\n", 1)[1],
              "MODEL and a width other than 100 are named as IGNORED, and the snapshot body is unchanged")
        fb3 = ttaw_backend.demo_screen(cfg, ws_roots=[empty_ws], width=100, parts=["a"])
        check("IGNORED: --part a" in fb3.split("\n", 1)[0] and fb3.split("\n", 1)[1] == fb.split("\n", 1)[1],
              "no stock file: --part is named as IGNORED, and the snapshot body is unchanged")
        ok, exc = raises(ttaw_backend.SnapshotMismatch, ttaw_backend.demo_screen, ttaw_config.load(layout="qb2", environ=BASE_ENV), ws_roots=[empty_ws], width=100)
        check(ok and "machine1, not qb2" in str(exc) and isinstance(exc, ttaw_backend.BackendDocError),
              "no stock file and layout qb2: SnapshotMismatch (a BackendDocError) instead of the machine1 snapshot", repr(exc))
        ok, exc = raises(ttaw_backend.StockNotFound, ttaw_backend.stock_text, cfg, "yolox", [empty_ws])
        check(ok and "build_overlay.sh" in str(exc), "a missing stock file names the build step that provides it", repr(exc))
    else:
        ok, exc = raises(ttaw_backend.BackendDocError, ttaw_backend.demo_screen, cfg, ws_roots=[empty_ws], width=100)
        check(ok, "no stock file and no committed snapshot: BackendDocError (exit 1 in the CLI)", repr(exc))
        skip("fallback to the committed snapshot", "docs/phase4/backend-switch-diff.md does not exist yet")


def sec_snapshot_doc():
    cfg = ttaw_config.load(environ=BASE_ENV)
    ws = write_workspace(os.path.join(TMP, "ws_snap"))
    a, b = os.path.join(TMP, "snap", "a.md"), os.path.join(TMP, "snap", "b.md")
    ttaw_backend.write_doc(cfg, a, ws_roots=[ws])
    ttaw_backend.write_doc(cfg, b, ws_roots=[ws])
    ta = read(a, "rb")
    check(ta == read(b, "rb"), "the snapshot is byte-identical when written twice from the same inputs")
    s = ta.decode("utf-8")
    check("generated by bin/autoware-tt demo-diff --write-doc, do not edit by hand" in s, "snapshot header says it is generated")
    check(re.search(r"^Layout: machine1$", s, re.M) is not None and "As of:" not in s, "snapshot names layout machine1 and has no date by default")
    check(all(ord(ch) < 128 for ch in s), "snapshot is ASCII")
    check("```diff" in s and s.count("```") >= 4, "snapshot holds section A inside a diff fence")
    digests = re.findall(r"`([0-9a-f]{12})`", s)
    check(len(digests) >= 11, "snapshot lists sha256 prefixes of the ini, five stock files and the count docs", "%d found" % len(digests))
    check(sha256_bytes(read(INI, "rb"))[:12] in s, "snapshot carries the first 12 hex of the ini sha256")
    check("note: request_timeout_ms 300 is an UNMEASURED DRAFT" in s and "bevdet 300 ms is an unmeasured draft" in s,
          "the snapshot marks the BEVDet 300 ms deadline as an unmeasured draft (a note under the diff and a caveat)")
    check("\n> **" in s and "`" in s.split("## C. The sentence for the booth", 1)[1],
          "the snapshot keeps the Markdown markers of the booth sentence (it is a Markdown page; only the terminal screen strips them)")
    check(sha256_bytes(FIXTURES["yolox"].encode())[:12] in s, "snapshot carries the first 12 hex of a stock file sha256")
    check(ttaw_backend.check_doc(cfg, a, ws_roots=[ws]) is True, "check_doc is True for a fresh snapshot")
    data = bytearray(ta)
    pos = data.index(b"Layout:")
    data[pos + 1] ^= 0x01
    changed = os.path.join(TMP, "snap", "changed.md")
    write(changed, bytes(data))
    check(ttaw_backend.check_doc(cfg, changed, ws_roots=[ws]) is False, "check_doc detects one changed byte")
    check(ttaw_backend.check_doc(cfg, os.path.join(TMP, "snap", "missing.md"), ws_roots=[ws]) is False, "check_doc is False for a missing file")
    ws2 = write_workspace(os.path.join(TMP, "ws_snap2"), dict(FIXTURES, yolox=YOLOX + "    extra_key: 1\n"))
    check(ttaw_backend.check_doc(cfg, a, ws_roots=[ws2]) is False, "check_doc detects a changed stock file (staleness)")
    c = os.path.join(TMP, "snap", "c.md")
    ttaw_backend.write_doc(cfg, c, ws_roots=[ws], asof="2026-11-23")
    check("As of: 2026-11-23" in read(c) and ttaw_backend.check_doc(cfg, c, ws_roots=[ws]) is True, "asof adds one date line and check_doc honours it")
    q = ttaw_config.load(layout="qb2", environ=BASE_ENV)
    qpath = os.path.join(TMP, "snap", "q.md")
    ttaw_backend.write_doc(q, qpath, ws_roots=[ws])
    check("Layout: qb2" in read(qpath) and ttaw_backend.check_doc(cfg, qpath, ws_roots=[ws]) is True,
          "check_doc re-loads the layout recorded in the snapshot")
    ok, exc = raises(Exception, ttaw_backend.write_doc, cfg, os.path.join(TMP, "snap", "d.md"), ws_roots=[os.path.join(TMP, "ws_none")])
    check(ok and not os.path.exists(os.path.join(TMP, "snap", "d.md")), "write_doc without stock files fails and writes nothing", repr(exc))
    for exe, args in (("ttaw_backend.py", ["-h"]), ("ttaw_cache.py", ["-h"])):
        rc, out, err = run([PY, "-B", "-I", os.path.join(HERE, exe)] + args, env=_clean_env())
        check(rc == 0 and out.strip() != "", "%s -h exits 0 and prints its header" % exe, err)


# ================================================================================================ 5. cache
class Fix(object):
    """A fake tt-model cache world for one model."""

    def __init__(self, tag, model="centerpoint", docker=False):
        self.root, self.env = make_env(tag)
        self.cfg = ttaw_config.load(environ=self.env)
        self.model = self.cfg.find(model)
        self.m = self.model
        self.cache_root = self.env["TTAW_TTM_CACHE_ROOT"]
        self.hf = self.env["HF_HUB_CACHE"]
        self.stamps = self.env["TTAW_STAMP_DIR"]
        self.image_id = "sha256:" + "a" * 64
        self.files = {"base/model.onnx": b"base-weights-" * 50, "tiny/model.onnx": b"tiny-weights-" * 50}
        self.allow = ["base/*", "tiny/*"]
        self.write_installed()
        self.write_manifest()
        self.write_snapshot()

    @property
    def model_dir(self):
        return os.path.join(self.cache_root, self.m.package)

    @property
    def cache_dir(self):
        return os.path.join(self.model_dir, "cache")

    def write_installed(self, image_id=None):
        write(os.path.join(self.cache_root, "installed.json"), json.dumps({self.m.repo: {
            "repo_id": self.m.repo, "container": True, "image": self.m.image, "revision": self.m.revision,
            "manifest": self.manifest_path, "image_loaded_id": image_id or self.image_id, "profile": self.m.serve_profile,
            "profiles": list(self.m.profiles)}}))

    @property
    def manifest_path(self):
        return os.path.join(self.cache_root, "pulled", self.m.repo.replace("/", "__"), "tt_kernel_manifest.json")

    def write_manifest(self, revision=None, allow=None):
        write(self.manifest_path, json.dumps({"schema_version": 1, "name": self.m.package, "weights": {
            "repo_id": self.m.weights_repo, "revision": revision or self.m.weights_revision,
            "allow_patterns": allow or self.allow, "ignore_patterns": None, "repo_type": "model"},
            "auxiliary_weights": []}))

    @property
    def repo_dir(self):
        return os.path.join(self.hf, "models--" + self.m.weights_repo.replace("/", "--"))

    def write_snapshot(self, rev=None, files=None, blob_kind="sha256"):
        rev = rev or self.m.weights_revision
        for rel, data in (files or self.files).items():
            if blob_kind == "sha256":
                name = sha256_bytes(data)
            else:
                name = hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()
            blob = os.path.join(self.repo_dir, "blobs", name)
            write(blob, data)
            link = os.path.join(self.repo_dir, "snapshots", rev, rel)
            os.makedirs(os.path.dirname(link), exist_ok=True)
            if os.path.lexists(link):
                os.unlink(link)
            os.symlink(os.path.relpath(blob, os.path.dirname(link)), link)

    def blob_of(self, rel):
        link = os.path.join(self.repo_dir, "snapshots", self.m.weights_revision, rel)
        return os.path.realpath(link)

    def write_jit(self, n_files=6, size=12000, prefix="k"):
        for i in range(n_files):
            write(os.path.join(self.cache_dir, "tt-metal-cache", "kernels", "%s%d" % (prefix, i), "h%d" % i, "k.elf"), b"E" * size)
        write(os.path.join(self.cache_dir, "tt-metal-cache", "pch", "h", "pch.h.gch"), b"P" * 3000)

    def check(self, docker=False, **kw):
        return ttaw_cache.check_model(self.cfg, self.m.name, environ=self.env, docker=docker, **kw)

    def record_all(self, source="warm"):
        rec = None
        for prof in self.m.warm_profiles:
            rec = ttaw_cache.update_record(self.cfg, self.m.name, prof, 30.0, "COLD", 0, 999, source, 0, environ=self.env, docker=False)
        return rec


def shell_set_hash(cache_dir):
    cmd = "cd %s && find . -type f -printf '%%P %%s\\n' | LC_ALL=C sort | sha256sum" % shlex.quote(cache_dir)
    p = subprocess.run(["bash", "-c", cmd], stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True)
    return "sha256:" + p.stdout.split()[0] if p.returncode == 0 and p.stdout.split() else None


def sec_scan_jit():
    f = Fix("scan")
    f.write_jit()
    write(os.path.join(f.cache_dir, "a b", "C d.bin"), b"x" * 7)
    write(os.path.join(f.cache_dir, "B"), b"y" * 3)
    write(os.path.join(f.cache_dir, "a"), b"z" * 5)
    write(os.path.join(f.cache_dir, "a-b"), b"w")
    write(os.path.join(f.cache_dir, "caf\u00e9", "x"), b"u" * 9)
    write(os.path.join(f.cache_dir, "dir", "t.tmp"), b"t")
    write(os.path.join(f.cache_dir, "dir", "u.partial"), b"t")
    scan = ttaw_cache.scan_jit(f.model_dir)
    check(scan["files"] == sum(len(fs) for _, _, fs in os.walk(f.cache_dir)), "scan_jit counts regular files under cache/", str(scan["files"]))
    check(scan["kernel_dirs"] == 6 and scan["elf"] == 6 and scan["pch"] == 1, "scan_jit: kernel_dirs two levels below kernels/, *.elf, pch.h.gch",
          "%d %d %d" % (scan["kernel_dirs"], scan["elf"], scan["pch"]))
    check(scan["tmp_files"] == ["dir/t.tmp", "dir/u.partial"], "scan_jit lists *.tmp and *.partial files", str(scan["tmp_files"]))
    want = shell_set_hash(f.cache_dir)
    check(want is not None and scan["set_hash"] == want, "set_hash equals `find -printf | LC_ALL=C sort | sha256sum` (spaces, case, utf-8 names)",
          "%s vs %s" % (scan["set_hash"], want))
    p = subprocess.run(["du", "-sb", f.model_dir], stdout=subprocess.PIPE, universal_newlines=True)
    if p.returncode == 0:
        check(scan["bytes"] == int(p.stdout.split()[0]), "scan_jit bytes equals `du -sb` of the whole model dir", "%s vs %s" % (scan["bytes"], p.stdout.split()[0]))
        pc = subprocess.run(["du", "-sb", f.cache_dir], stdout=subprocess.PIPE, universal_newlines=True)
        check(scan["cache_bytes"] == int(pc.stdout.split()[0]), "scan_jit cache_bytes equals `du -sb` of cache/", "%s vs %s" % (scan["cache_bytes"], pc.stdout.split()[0]))
    else:
        skip("scan_jit bytes equals du -sb", "du is not available")
    empty = ttaw_cache.scan_jit(os.path.join(TMP, "scan_nonexistent"))
    check(empty["bytes"] == 0 and empty["files"] == 0 and empty["exists"] is False, "scan_jit of a missing directory is all zero")
    # mtime is never used
    h1 = ttaw_cache.scan_jit(f.model_dir)["set_hash"]
    for dp, dn, fs in os.walk(f.model_dir):
        for n in fs:
            os.utime(os.path.join(dp, n), (1000000, 1000000))
    check(ttaw_cache.scan_jit(f.model_dir)["set_hash"] == h1, "set_hash ignores mtimes")
    # the real cache, read-only
    real = os.path.join(REAL_HOME, ".cache", "tt-model", "centerpoint-p150", "cache")
    if not os.path.isdir(real):
        skip("set_hash of the real centerpoint cache", "%s does not exist" % real)
        return
    py1 = ttaw_cache.scan_jit(os.path.dirname(real))["set_hash"]
    sh1 = shell_set_hash(real)
    py2 = ttaw_cache.scan_jit(os.path.dirname(real))["set_hash"]
    sh2 = shell_set_hash(real)
    if py1 != py2 or sh1 != sh2 or sh1 is None:
        skip("set_hash of the real centerpoint cache", "the directory changed during the scan (or find failed)")
    else:
        check(py1 == sh1, "set_hash equals the shell pipeline on the real centerpoint cache (read-only)", "%s vs %s" % (py1, sh1))


def sec_cache_verdicts():
    f = Fix("verdict")
    r = f.check()
    check(r["verdict"] == "COLD", "no cache directory: COLD", r["verdict"])
    write(os.path.join(f.model_dir, "tiny.bin"), b"x" * 1000)
    check(f.check()["verdict"] == "COLD", "1000 bytes in the model dir: COLD", f.check()["verdict"])
    write(os.path.join(f.model_dir, "other.bin"), b"x" * 70000)
    r = f.check()
    check(r["verdict"] != "COLD" and r["jit"]["cache_bytes"] < 65536,
          "COLD is judged on the WHOLE model dir (du -sb), not on cache/ alone", "%s %s" % (r["verdict"], r["jit"]["bytes"]))
    os.unlink(os.path.join(f.model_dir, "other.bin"))
    os.unlink(os.path.join(f.model_dir, "tiny.bin"))
    f.write_jit()
    r = f.check()
    check(r["verdict"] == "UNRECORDED" and r["record"] is None, "cache present, no warm record: UNRECORDED", r["verdict"])
    check(r["ok"] is False, "UNRECORDED is not ok")
    check(set(r) >= {"model", "package", "image", "pulled", "weights", "jit", "record", "verdict", "verdict_reason", "problems", "ok"},
          "check_model returns the documented keys", str(sorted(r)))
    check(r["image"]["status"] == "ok" and r["pulled"]["status"] == "ok" and r["weights"]["status"] == "ok",
          "image, pulled manifest and weights are ok", "%s %s %s" % (r["image"], r["pulled"]["status"], r["weights"]["status"]))
    check(set(r["jit"]) >= {"dir", "bytes", "cache_bytes", "files", "kernel_dirs", "elf", "pch", "tmp_files", "set_hash"}, "check_model jit has the documented keys")
    start = ttaw_cache.scan_jit(f.model_dir)["bytes"]
    rec = ttaw_cache.update_record(f.cfg, f.m.name, "base", 30.04, "COLD", 0, start, "warm", 0, environ=f.env, docker=False)
    check(rec["schema"] == 1 and rec["package"] == f.m.package and rec["source"] == "warm" and rec["image_id"] == f.image_id
          and rec["image_tag"] == f.m.image and rec["revision"] == f.m.revision and rec["weights_revision"] == f.m.weights_revision
          and rec["chip"] == 0 and re.match(r"^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ$", rec["written_utc"]),
          "update_record writes the documented schema", json.dumps(rec)[:300])
    check(rec["profiles"]["base"] == {"ready_s": 30.0, "boot_kind": "COLD", "jit_bytes_start": 0, "jit_bytes_ready": start},
          "update_record stores the profile entry", str(rec["profiles"]))
    check(set(rec["jit"]) >= {"bytes", "files", "kernel_dirs", "elf", "set_hash"}, "update_record stores the jit summary")
    r = f.check()
    check(r["verdict"] == "PARTIAL", "only base recorded, tiny missing: PARTIAL", "%s (%s)" % (r["verdict"], r["verdict_reason"]))
    ttaw_cache.update_record(f.cfg, f.m.name, "tiny", 18.3, "WARM", start, start, "warm", 0, environ=f.env, docker=False)
    r = f.check()
    check(r["verdict"] == "WARM" and r["ok"] is True and r["problems"] == [], "both warm profiles recorded: WARM, ok", "%s %s" % (r["verdict"], r["problems"]))
    check(sorted(read_json(os.path.join(f.stamps, "%s.json" % f.m.package))["profiles"]) == ["base", "tiny"], "update_record merged the second profile into the record")
    check(sorted(os.listdir(f.stamps)) == ["%s.json" % f.m.package], "the record is written atomically (no temp file left)", str(os.listdir(f.stamps)))
    # mtime never changes the verdict
    for dp, dn, fs in os.walk(f.model_dir):
        for n in fs:
            os.utime(os.path.join(dp, n), (5, 5))
    check(f.check()["verdict"] == "WARM", "changing every mtime keeps WARM")
    # growth
    write(os.path.join(f.cache_dir, "tt-metal-cache", "kernels", "new", "h", "n.elf"), b"N" * 500)
    r = f.check()
    check(r["verdict"] == "WARM" and any("grew" in n for n in r["notes"]), "a bigger cache with a different file set is growth: still WARM, noted", "%s %s" % (r["verdict"], r["notes"]))
    # tmp file
    write(os.path.join(f.cache_dir, "x.tmp"), b"half")
    r = f.check()
    check(r["ok"] is False and any("unfinished" in p for p in r["problems"]), "a *.tmp file in the cache is a problem", str(r["problems"]))
    os.unlink(os.path.join(f.cache_dir, "x.tmp"))
    check(f.check()["ok"] is True, "removing the *.tmp file clears the problem")
    # lost files -> STALE
    os.unlink(os.path.join(f.cache_dir, "tt-metal-cache", "kernels", "k0", "h0", "k.elf"))
    os.unlink(os.path.join(f.cache_dir, "tt-metal-cache", "kernels", "new", "h", "n.elf"))
    r = f.check()
    check(r["verdict"] == "STALE", "files disappeared: STALE", "%s (%s)" % (r["verdict"], r["verdict_reason"]))
    f.write_jit()
    write(os.path.join(f.cache_dir, "tt-metal-cache", "kernels", "new", "h", "n.elf"), b"N" * 500)
    check(f.check()["verdict"] == "WARM", "restoring the files restores WARM")
    # fewer files but MORE bytes (four files lost, one big file gained; the cache had grown by one file since the record): the file count alone says STALE
    snap_files = sorted(os.path.join(dp, n) for dp, dn, fs in os.walk(f.cache_dir) for n in fs)
    saved = dict((p, read(p, "rb")) for p in snap_files[:4])
    for p_ in saved:
        os.unlink(p_)
    write(os.path.join(f.cache_dir, "big.bin"), b"B" * 400000)
    r = f.check()
    check(r["verdict"] == "STALE" and "files" in r["verdict_reason"], "fewer files but more bytes than recorded: STALE (a lost file is never hidden by growth)", "%s (%s)" % (r["verdict"], r["verdict_reason"]))
    os.unlink(os.path.join(f.cache_dir, "big.bin"))
    for p_, data_ in saved.items():
        write(p_, data_)
    # more files but FEWER bytes (a big file emptied, three tiny files added): the byte count alone says STALE
    biggest = max(snap_files, key=lambda q: os.path.getsize(q))
    keep = read(biggest, "rb")
    write(biggest, b"")
    for i in range(3):
        write(os.path.join(f.cache_dir, "tiny%d.bin" % i), b"t")
    r = f.check()
    check(r["verdict"] == "STALE" and ("bytes" in r["verdict_reason"] or "shrank" in r["verdict_reason"]), "more files but fewer bytes than recorded: STALE (the cache shrank)", "%s (%s)" % (r["verdict"], r["verdict_reason"]))
    write(biggest, keep)
    for i in range(3):
        os.unlink(os.path.join(f.cache_dir, "tiny%d.bin" % i))
    check(f.check()["verdict"] == "WARM", "restoring the files restores WARM again")
    # image id change (installed.json id, docker=False)
    f.write_installed(image_id="sha256:" + "b" * 64)
    r = f.check()
    check(r["verdict"] == "STALE" and "image id" in r["verdict_reason"], "the image id changed (installed.json): STALE", "%s (%s)" % (r["verdict"], r["verdict_reason"]))
    f.write_installed()
    # revisions in the record
    path = os.path.join(f.stamps, "%s.json" % f.m.package)
    good = read(path)
    rec = json.loads(good)
    rec["revision"] = "0" * 40
    write(path, json.dumps(rec))
    check(f.check()["verdict"] == "STALE", "record revision differs from the ini pin: STALE")
    rec = json.loads(good)
    rec["weights_revision"] = "1" * 40
    write(path, json.dumps(rec))
    check(f.check()["verdict"] == "STALE", "record weights_revision differs from the ini pin: STALE")
    write(path, "{not json")
    r = f.check()
    check(r["verdict"] == "UNRECORDED" and r["ok"] is False, "an unreadable record is UNRECORDED, not a crash", r["verdict"])
    write(path, good)
    # image id from docker (stub) differs from the record
    write(f.env["STUB_IMAGES"], "%s sha256:%s\n" % (f.m.image, "c" * 64))
    r = f.check(docker=True)
    check(r["verdict"] == "STALE" and r["image"]["source"] == "docker", "image id from `docker image inspect` differs from the record: STALE", "%s %s" % (r["verdict"], r["image"]))
    write(f.env["STUB_IMAGES"], "%s %s\n" % (f.m.image, f.image_id))
    r = f.check(docker=True)
    check(r["verdict"] == "WARM" and r["image"]["id"] == f.image_id, "image id from docker equals the record: WARM")
    log = docker_log(f.env)
    check(log and all(not e["forbidden"] and e["argv"][:2] == ["image", "inspect"] for e in log), "check_model asks docker only with `image inspect`", str(log[:3]))
    write(f.env["STUB_IMAGES"], "")
    r = f.check(docker=True)
    check(r["image"]["status"] == "missing" and any("image" in p for p in r["problems"]) and r["ok"] is False,
          "an image that is not loaded is a problem (missing)", str(r["image"]))
    # pulled manifest problems
    entry = read_json(os.path.join(f.cache_root, "installed.json"))
    entry[f.m.repo]["revision"] = "2" * 40
    write(os.path.join(f.cache_root, "installed.json"), json.dumps(entry))
    r = f.check()
    check(r["pulled"]["status"] == "mismatch" and r["ok"] is False, "pulled revision differs from the ini pin: mismatch, problem", str(r["pulled"]))
    f.write_installed()
    os.unlink(f.manifest_path)
    r = f.check()
    check(r["pulled"]["status"] == "missing" and r["weights"]["status"] == "skipped" and r["ok"] is False, "no pulled manifest: missing, weights skipped")
    f.write_manifest()


def read_json(path):
    return json.loads(read(path))


def sec_weights():
    f = Fix("weights")
    f.write_jit()
    f.record_all()
    check(f.check()["ok"] is True, "baseline: weights ok and WARM")
    pulled = ttaw_cache.read_pulled(f.cache_root, f.m.repo)
    check(pulled is not None and pulled["weights"]["repo_id"] == f.m.weights_repo and pulled["weights"]["allow_patterns"] == ["base/*", "tiny/*"],
          "read_pulled reduces the manifest to weights repo, revision and patterns", str(pulled))
    check(ttaw_cache.read_pulled(f.cache_root, "changh95/nothing") is None and ttaw_cache.read_installed(os.path.join(TMP, "none")) == {},
          "read_pulled / read_installed of a missing file give None / {}")
    check(ttaw_cache.read_installed(f.cache_root)[f.m.repo]["revision"] == f.m.revision, "read_installed keys entries by repo")
    v = ttaw_cache.verify_weights(f.m, pulled, f.hf)
    check(v["status"] == "ok" and v["files"] == 2 and v["bad"] == [], "verify_weights: ok, two files", str(v))
    # flipped byte inside a blob keeps its name: corrupt
    blob = f.blob_of("base/model.onnx")
    os.chmod(blob, 0o644)
    data = bytearray(read(blob, "rb"))
    data[3] ^= 0xFF
    write(blob, bytes(data))
    v = ttaw_cache.verify_weights(f.m, pulled, f.hf)
    check(v["status"] == "corrupt" and v["bad"], "a flipped weight byte: corrupt", str(v))
    r = f.check()
    check(r["ok"] is False and any("weights corrupt" in p for p in r["problems"]), "check_model reports corrupt weights as a problem", str(r["problems"]))
    check(ttaw_cache.verify_weights(f.m, pulled, f.hf, hash_files=False)["status"] == "ok", "hash_files=False skips the hashing")
    f.write_snapshot()   # rewrites the blob content under its sha256 name
    write(blob, bytes(data))
    f2 = Fix("weights2")
    f2.write_jit()
    pulled2 = ttaw_cache.read_pulled(f2.cache_root, f2.m.repo)
    # an unfinished download
    write(os.path.join(f2.repo_dir, "blobs", "deadbeef.incomplete"), b"half")
    v = ttaw_cache.verify_weights(f2.m, pulled2, f2.hf)
    check(v["status"] == "incomplete", "an extra blobs/*.incomplete file: incomplete", str(v))
    os.unlink(os.path.join(f2.repo_dir, "blobs", "deadbeef.incomplete"))
    # a pattern with no file
    os.unlink(os.path.join(f2.repo_dir, "snapshots", f2.m.weights_revision, "tiny", "model.onnx"))
    v = ttaw_cache.verify_weights(f2.m, pulled2, f2.hf)
    check(v["status"] == "incomplete" and any("tiny" in b for b in v["bad"]), "an allow_patterns entry without a file: incomplete", str(v))
    # wrong snapshot name
    f3 = Fix("weights3")
    snaps = os.path.join(f3.repo_dir, "snapshots")
    os.rename(os.path.join(snaps, f3.m.weights_revision), os.path.join(snaps, "9" * 40))
    v = ttaw_cache.verify_weights(f3.m, ttaw_cache.read_pulled(f3.cache_root, f3.m.repo), f3.hf)
    check(v["status"] == "wrong-revision", "snapshot dir named for another revision: wrong-revision", str(v))
    shutil.rmtree(f3.repo_dir)
    v = ttaw_cache.verify_weights(f3.m, ttaw_cache.read_pulled(f3.cache_root, f3.m.repo), f3.hf)
    check(v["status"] == "missing", "no snapshot at all: missing", str(v))
    # manifest names another revision than the ini pin
    f4 = Fix("weights4")
    f4.write_manifest(revision="8" * 40)
    v = ttaw_cache.verify_weights(f4.m, ttaw_cache.read_pulled(f4.cache_root, f4.m.repo), f4.hf)
    check(v["status"] == "wrong-revision", "manifest revision differs from the ini pin: wrong-revision", str(v))
    # git blob sha1 names
    f5 = Fix("weights5")
    shutil.rmtree(f5.repo_dir)
    f5.write_snapshot(blob_kind="sha1")
    p5 = ttaw_cache.read_pulled(f5.cache_root, f5.m.repo)
    check(ttaw_cache.verify_weights(f5.m, p5, f5.hf)["status"] == "ok", "a 40-hex blob name is checked as the git blob sha1")
    blob = f5.blob_of("base/model.onnx")
    write(blob, b"tampered")
    check(ttaw_cache.verify_weights(f5.m, p5, f5.hf)["status"] == "corrupt", "a git-sha1 named blob with other content: corrupt")
    f6 = Fix("weights6")
    link = os.path.join(f6.repo_dir, "snapshots", f6.m.weights_revision, "base", "model.onnx")
    os.unlink(link)
    write(link, b"a plain file, not a link")
    v = ttaw_cache.verify_weights(f6.m, ttaw_cache.read_pulled(f6.cache_root, f6.m.repo), f6.hf)
    check(v["status"] == "unknown", "a file without a verifiable blob name: unknown", str(v))
    check(ttaw_cache.verify_weights(f6.m, {"weights": None}, f6.hf)["status"] == "skipped", "no weights block: skipped")


def sec_adopt():
    f = Fix("adopt")
    write(f.env["STUB_PS"], "")
    write(f.env["STUB_IMAGES"], "%s %s\n" % (f.m.image, f.image_id))
    ok, exc = raises(ttaw_cache.CacheError, ttaw_cache.adopt, f.cfg, f.m.name, environ=f.env, docker=True)
    check(ok and "COLD" in str(exc) and os.listdir(f.stamps) == [], "adopt refuses a COLD cache and writes nothing", repr(exc))
    f.write_jit()
    # a container of this package is running
    write(f.env["STUB_PS"], "tt-model-centerpoint-p150-base\t0\n")
    ok, exc = raises(ttaw_cache.CacheError, ttaw_cache.adopt, f.cfg, f.m.name, environ=f.env, docker=True)
    check(ok and "running" in str(exc) and os.listdir(f.stamps) == [], "adopt refuses while tt-model-<pkg>-* is running and writes nothing", repr(exc))
    write(f.env["STUB_PS"], "tt-model-yolox-p150-clip6\t0\n")
    rec = ttaw_cache.adopt(f.cfg, f.m.name, environ=f.env, docker=True)
    check(rec["source"] == "adopted" and sorted(rec["profiles"]) == ["base", "tiny"]
          and all(p["boot_kind"] == "ADOPTED" and p["ready_s"] is None for p in rec["profiles"].values()),
          "another package's container does not block adopt; every warm profile is ADOPTED", json.dumps(rec)[:240])
    check(os.listdir(f.stamps) == ["centerpoint-p150.json"] and rec["image_id"] == f.image_id,
          "adopt writes source=adopted under the temp stamp dir only", str(os.listdir(f.stamps)))
    r = f.check()
    check(r["verdict"] == "WARM" and r["record"]["source"] == "adopted", "after adopt the verdict is WARM", r["verdict"])
    # live state file
    f2 = Fix("adopt2")
    f2.write_jit()
    state = os.path.join(f2.env["TTAW_HOME"], "run", "ttserve", "tt-model-centerpoint-p150-base.state")
    write(state, "phase=ready\ncontainer=tt-model-centerpoint-p150-base\n")
    ok, exc = raises(ttaw_cache.CacheError, ttaw_cache.adopt, f2.cfg, f2.m.name, environ=f2.env, docker=False)
    check(ok and os.listdir(f2.stamps) == [], "adopt refuses on a ttserve state file in a live phase, even without docker", repr(exc))
    write(state, "phase=exited\ncontainer=tt-model-centerpoint-p150-base\n")
    check(ttaw_cache.adopt(f2.cfg, f2.m.name, environ=f2.env, docker=False)["source"] == "adopted", "a state file in phase=exited does not block adopt")
    # podman shim fails closed
    f3 = Fix("adopt3")
    f3.write_jit()
    write(f3.env["STUB_PS"], "")
    env = dict(f3.env, STUB_DOCKER_SHIM="1")
    ok, exc = raises(ttaw_cache.CacheError, ttaw_cache.adopt, f3.cfg, f3.m.name, environ=env, docker=True)
    check(ok and os.listdir(f3.stamps) == [], "adopt refuses when `docker` is the podman shim (fails closed)", repr(exc))
    # tmp file, missing manifest
    f4 = Fix("adopt4")
    f4.write_jit()
    write(os.path.join(f4.cache_dir, "partial.tmp"), b"x")
    check(raises(ttaw_cache.CacheError, ttaw_cache.adopt, f4.cfg, f4.m.name, environ=f4.env, docker=False)[0], "adopt refuses a cache with *.tmp files")
    f5 = Fix("adopt5")
    f5.write_jit()
    os.unlink(f5.manifest_path)
    check(raises(ttaw_cache.CacheError, ttaw_cache.adopt, f5.cfg, f5.m.name, environ=f5.env, docker=False)[0], "adopt refuses without the pulled manifest")
    # update_record rules
    f6 = Fix("rec6")
    f6.write_jit()
    check(raises(ttaw_cache.CacheError, ttaw_cache.update_record, f6.cfg, f6.m.name, "nope", 1, "COLD", 0, 1, "warm", 0, environ=f6.env, docker=False)[0],
          "update_record refuses an unknown profile")
    check(raises(ttaw_cache.CacheError, ttaw_cache.update_record, f6.cfg, f6.m.name, "base", 1, "LUKEWARM", 0, 1, "warm", 0, environ=f6.env, docker=False)[0],
          "update_record refuses an unknown boot_kind")
    ttaw_cache.update_record(f6.cfg, f6.m.name, "base", 1, "COLD", 0, 1, "warm", 0, environ=f6.env, docker=False)
    f6.write_installed(image_id="sha256:" + "d" * 64)
    rec = ttaw_cache.update_record(f6.cfg, f6.m.name, "tiny", 1, "WARM", 1, 1, "warm", 0, environ=f6.env, docker=False)
    check(sorted(rec["profiles"]) == ["tiny"] and rec["image_id"] == "sha256:" + "d" * 64,
          "update_record starts a new record when the image id changed", str(sorted(rec["profiles"])))
    inside = os.path.join(REPO, "tmp-stamp-must-not-exist-%d" % os.getpid())
    ok, exc = raises(ttaw_cache.CacheError, ttaw_cache.update_record, f6.cfg, f6.m.name, "base", 1, "COLD", 0, 1, "warm", 0,
                     environ=f6.env, docker=False, stamp_dir=inside)
    check(ok and not os.path.exists(inside), "update_record refuses a stamp dir inside the repository", repr(exc))


# ================================================================================================ prefetch
def sec_stamp_dir():
    """The warm-record directory: an unwritable one is reported as a clear problem or CacheError, never as an OSError."""
    f = Fix("stampdir")
    f.write_jit()
    check(ttaw_cache.stamp_dir_problem(f.cfg) is None and ttaw_cache.stamp_dir_problem(f.cfg, probe=False) is None,
          "a writable stamp dir has no problem (write probe and permission test)")
    check(os.listdir(f.stamps) == [], "the write probe leaves nothing behind in the stamp dir", str(os.listdir(f.stamps)))
    fresh = os.path.join(TMP, "stampdir_new")
    sub = os.path.join(fresh, "a", "b")
    check(ttaw_cache.stamp_dir_problem(f.cfg, stamp_dir=sub, probe=False) is None and not os.path.exists(fresh),
          "probe=False writes nothing: a missing directory below a writable one is fine and is not created")
    check(ttaw_cache.stamp_dir_problem(f.cfg, stamp_dir=sub) is None and os.path.isdir(sub) and os.listdir(sub) == [],
          "probe=True creates a missing directory and leaves it empty")
    inside = os.path.join(REPO, "stamps_must_not_exist")
    why = ttaw_cache.stamp_dir_problem(f.cfg, stamp_dir=inside)
    check(why and "inside the repository" in why and not os.path.exists(inside), "a stamp dir inside the repository is a problem and is not created", repr(why))
    if os.geteuid() == 0:
        skip("unwritable stamp dir", "running as root: permissions do not apply")
        return
    ro = os.path.join(TMP, "stampdir_ro")
    os.makedirs(ro, exist_ok=True)
    os.chmod(ro, 0o555)
    try:
        why = ttaw_cache.stamp_dir_problem(f.cfg, stamp_dir=ro)
        check(why and why.startswith("cannot write to") and "TTAW_STAMP_DIR" in why, "a read-only stamp dir: one line that names TTAW_STAMP_DIR", repr(why))
        why = ttaw_cache.stamp_dir_problem(f.cfg, stamp_dir=ro, probe=False)
        check(why and "not writable" in why and "TTAW_STAMP_DIR" in why, "probe=False reports the same from the permissions alone", repr(why))
        why = ttaw_cache.stamp_dir_problem(f.cfg, stamp_dir=os.path.join(ro, "below"), probe=False)
        check(why and "not writable" in why, "probe=False: a missing directory below a read-only one is a problem too", repr(why))
        why = ttaw_cache.stamp_dir_problem(f.cfg, stamp_dir=os.path.join(ro, "below"))
        check(why and why.startswith("cannot write to"), "probe=True: a directory that cannot be created is a problem, not an exception", repr(why))
        ok, exc = raises(ttaw_cache.CacheError, ttaw_cache.update_record, f.cfg, f.m.name, "base", 30.0, "COLD", 0, 999, "warm", 0,
                         environ=f.env, docker=False, stamp_dir=ro)
        check(ok and "cannot write the warm record" in str(exc) and "TTAW_STAMP_DIR" in str(exc),
              "update_record into a read-only dir raises CacheError with the reason (not PermissionError)", repr(exc))
        ok, exc = raises(ttaw_cache.CacheError, ttaw_cache.adopt, f.cfg, f.m.name, environ=f.env, docker=False, stamp_dir=ro)
        check(ok and "cannot write the warm record" in str(exc), "adopt into a read-only dir raises CacheError (not PermissionError)", repr(exc))
        check(os.listdir(ro) == [], "nothing was left behind in the read-only dir (no temporary file)", str(os.listdir(ro)))
    finally:
        os.chmod(ro, 0o755)


def sec_prefetch():
    root, env = make_env("prefetch")
    cfg = ttaw_config.load(environ=env)
    steps = ttaw_cache.prefetch_steps(cfg, None)
    ids = [s["id"] for s in steps]
    check(ids == ["images"] + ["weights:%s" % n for n in MODELS], "prefetch_steps: one installer step, then one weights step per model", str(ids))
    img = steps[0]
    check(os.path.basename(img["argv"][0]) == "install_tt_tooling.sh" and os.path.isfile(img["argv"][0])
          and os.path.dirname(os.path.dirname(os.path.dirname(img["argv"][0]))) == REPO, "the installer step runs scripts/tt/install_tt_tooling.sh of this repo")
    i = img["argv"].index("--models")
    check(img["argv"][i + 1].split() == ["changh95/%s" % cfg.find(n).package for n in MODELS], "--models names all five packages", img["argv"][i + 1])
    pins = img["env"]["TTAW_MODEL_REVISIONS"].split()
    check(pins == ["changh95/%s@%s" % (cfg.find(n).package, cfg.find(n).revision) for n in MODELS], "TTAW_MODEL_REVISIONS holds all five name@revision pairs", str(pins))
    check("changh95/yolox-p150@c8ee921694fea76255660f79916ad02afa59213a" in pins and "changh95/bevformer-p150@ebb837a0ae52c3e62e65eea55866f0f189842509" in pins,
          "the pins include yolox c8ee9216 and bevformer ebb837a0 (the installer's own defaults pin neither)")
    check("--force-pull" not in img["argv"] and "--force-pull" in ttaw_cache.prefetch_steps(cfg, None, force_pull=True)[0]["argv"], "--force-pull only when asked")
    check(all(s["network"] for s in steps) and all(s["why"] for s in steps), "every step says why and flags the network")
    sel = ttaw_cache.prefetch_steps(cfg, ["cp", "yolox"])
    check(sel[0]["argv"][sel[0]["argv"].index("--models") + 1] == "changh95/centerpoint-p150 changh95/yolox-p150"
          and [s["id"] for s in sel[1:]] == ["weights:centerpoint", "weights:yolox"], "a model selection (with an alias) narrows both step kinds")
    check(ttaw_cache.prefetch_steps(cfg, None, images=False, weights=False) == [], "no group selected: no step")
    w = steps[1]
    check(w["argv"][0] == os.path.join(env["TTAW_HOME"], "venv", "tt-model", "bin", "python") and w["argv"][1:3] == ["-I", "-c"]
          and w["argv"][4] == os.path.join(env["TTAW_TTM_CACHE_ROOT"], "pulled", "changh95__diffusion-planner-p150", "tt_kernel_manifest.json"),
          "a weights step runs the tt-model venv python -I -c <helper> <pulled manifest>", str(w["argv"][:3] + w["argv"][4:]))
    helper = w["argv"][3]
    hp = write(os.path.join(root, "helper.py"), helper)
    try:
        py_compile.compile(hp, cfile=os.path.join(root, "helper.pyc"), doraise=True)
        check(True, "the weights helper compiles (py_compile)")
    except py_compile.PyCompileError as exc:
        check(False, "the weights helper compiles (py_compile)", str(exc))
    check("ensure_weights" in helper and "snapshot_download" in helper and "--offline-check" in helper,
          "the helper tries tt-model's ensure_weights, falls back to snapshot_download, has --offline-check")
    for s in steps[1:]:
        check(ttaw_cache.HELPER_ELIDED in s["display"] and len(s["display"]) < 600, "%s: display elides the helper text" % s["id"])
    ok = True
    for tok_line, argv, envd in ((img["display"], img["argv"], img["env"]),):
        words = shlex.split(tok_line)
        ok = words[0].startswith("TTAW_MODEL_REVISIONS=") and words[1:] == argv and words[0].split("=", 1)[1] == envd["TTAW_MODEL_REVISIONS"]
    check(ok, "the printed installer command is copy-pasteable (shlex.split reproduces argv and env)")
    full = ttaw_cache.prefetch_steps(cfg, ["yolox"], autoware=True)
    check([s["id"] for s in full][-2:] == ["autoware:pull", "autoware:derived"]
          and full[-2]["argv"] == ["docker", "pull", cfg.host["autoware_image"]]
          and os.path.basename(full[-1]["argv"][0]) == "build_derived_image.sh", "autoware=True adds docker pull and build_derived_image.sh", str([s["argv"][:2] for s in full[-2:]]))
    # run_step guards
    write(env["STUB_LOG"], "")
    sink = open(os.devnull, "w")
    ok, exc = raises(GuardError, ttaw_cache.run_step, {"argv": ["docker", "run", "x"], "env": {}}, environ=env, out=sink)
    check(ok and docker_log(env) == [], "run_step refuses `docker run` before spawning", repr(exc))
    ok, exc = raises(GuardError, ttaw_cache.run_step, {"argv": ["/bin/echo", "hi"], "env": {}}, environ=env, out=sink)
    check(ok, "run_step refuses an executable that is not an install/build script or python", repr(exc))
    rc = ttaw_cache.run_step({"argv": ["docker", "pull", "img:1"], "env": {}}, environ=env, out=sink)
    check(rc == 0 and docker_log(env)[-1]["argv"] == ["pull", "img:1"], "run_step runs `docker pull` through safe_docker")
    sink.close()


# ================================================================================================ 6. static guards
NEW_CODE = ["scripts/tt/ttaw_config.py", "scripts/tt/ttaw_cache.py", "scripts/tt/ttaw_backend.py", "scripts/tt/autoware_tt.py"]
NEW_SH = ["bin/autoware-tt"]
LINT_FILES = NEW_CODE + NEW_SH + ["config/autoware_tt.ini", "scripts/env.local.sh.example", "scripts/tt/test_autoware_tt.py",
                                  "scripts/tt/test_autoware_tt_cli.py", "overlay/src/autoware_tt/package.xml", "overlay/src/autoware_tt/CMakeLists.txt",
                                  "overlay/src/autoware_tt/README.md", "overlay/src/autoware_tt/launch/autoware_tt.launch.xml"]
DOCKER_OK = {"ps", "inspect", "images", "version", "info", "image", "network", "pull"}
TTSERVE_OK = {"start", "smoke", "stop", "status"}
WRITE_CALLS = {"makedirs", "mkdir", "rmtree", "replace", "rename", "remove", "unlink", "copy", "copy2", "copyfile", "copytree", "move",
               "write_text", "write_bytes", "symlink", "mkstemp", "mkdtemp", "write_atomic", "_write_atomic", "_write_json_atomic", "write_doc", "render_all"}


def repo_path(rel):
    return os.path.join(REPO, *rel.split("/"))


def py_view(rel):
    src = read(repo_path(rel))
    tree = ast.parse(src)
    docs = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            body = node.body
            if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant) and isinstance(body[0].value.value, str):
                docs.add(id(body[0].value))
    # HOST_TOOLS names commands to look for on PATH (shutil.which in Doctor.tools, a read-only lookup); its strings
    # are not command lines, so the word scans below skip that one assignment and nothing else
    names_only = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "HOST_TOOLS" for t in node.targets):
            names_only.update(id(n) for n in ast.walk(node.value))
    strings = [n.value for n in ast.walk(tree) if isinstance(n, ast.Constant) and isinstance(n.value, str) and id(n) not in docs
               and id(n) not in names_only]
    idents = set()
    for n in ast.walk(tree):
        if isinstance(n, ast.Name):
            idents.add(n.id)
        elif isinstance(n, ast.Attribute):
            idents.add(n.attr)
        elif isinstance(n, (ast.FunctionDef, ast.ClassDef)):
            idents.add(n.name)
        elif isinstance(n, ast.alias):
            idents.add(n.name.split(".")[-1])
    return src, tree, strings, idents


def sh_code(rel):
    out = []
    for line in read(repo_path(rel)).split("\n"):
        if line.lstrip().startswith("#"):
            continue
        out.append(re.sub(r"\s#\s.*$", "", line))
    return "\n".join(out)


def func_name(call):
    f = call.func
    return f.attr if isinstance(f, ast.Attribute) else (f.id if isinstance(f, ast.Name) else "")


def sec_static_guards():
    views = {}
    for rel in NEW_CODE:
        if not os.path.isfile(repo_path(rel)):
            check(False, "new file exists: %s" % rel)
            continue
        views[rel] = py_view(rel)
    if os.path.isfile(repo_path(NEW_SH[0])):
        views[NEW_SH[0]] = (None, None, [sh_code(NEW_SH[0])], set())
    texts = dict((rel, "\n".join(v[2])) for rel, v in views.items())
    idents = dict((rel, v[3]) for rel, v in views.items())

    def scan(what, pattern, ident_names=()):
        bad = []
        for rel in views:
            m = re.search(pattern, texts[rel])
            if m:
                bad.append("%s: string matches %r (...%s...)" % (rel, pattern, texts[rel][max(0, m.start() - 30):m.end() + 30].replace("\n", " ")))
            for name in ident_names:
                if name in idents[rel]:
                    bad.append("%s: identifier %s" % (rel, name))
        check(not bad, what, "\n".join(bad))

    scan("no flock anywhere in the new code", r"\bflock\b", ("flock",))
    scan("no kill / pkill / SIGKILL / os.kill in the new code", r"\b(pkill|killall|SIGKILL|killpg)\b|\bos\.kill\b|\bkill\s+-", ("kill", "killpg", "SIGKILL", "pkill"))
    scan("no sudo in the new code", r"\bsudo\b", ("sudo",))
    scan("no tt-smi invocation (the literal tt-smi.last is allowed)", r"tt-smi(?!\.last)|tt_smi", ("tt_smi",))
    scan("no `| grep -q` under pipefail", r"\|\s*grep\s+-\w*q")
    scan("no shell=True, os.system or os.popen", r"\bos\.(system|popen)\b", ("system", "popen"))
    bad = []
    for rel, (src, tree, _, _) in views.items():
        if tree is None:
            continue
        for n in ast.walk(tree):
            if isinstance(n, ast.keyword) and n.arg == "shell" and isinstance(n.value, ast.Constant) and n.value.value is True:
                bad.append(rel)
    check(not bad, "no subprocess call uses shell=True", str(bad))

    bad = []
    for rel in LINT_FILES:
        p = repo_path(rel)
        if not os.path.isfile(p):
            continue
        raw = read(p)
        for w in BANNED:
            if w in raw:
                bad.append("%s contains a banned coined term" % rel)
        if HOME_LITERAL_RE.search(raw):
            bad.append("%s contains a user home path literal" % rel)
    check(not bad, "no banned coined vocabulary and no user home literal in the new files", "\n".join(bad))

    # the word serve only inside the guarded region of the CLI
    cli = read(repo_path("scripts/tt/autoware_tt.py"))
    begin, end = cli.find("# TTAW-GUARD serve-print begin"), cli.find("# TTAW-GUARD serve-print end")
    check(0 <= begin < end, "the CLI marks its serve-print region with TTAW-GUARD markers")
    if 0 <= begin < end:
        end_line_end = cli.find("\n", end)
        inside, outside = cli[begin:end], cli[:begin] + cli[end_line_end:]
        check("--print" in inside and "--local-only" in inside and "--no-update-check" in inside, "the serve-print region composes --print --local-only --no-update-check")
        hits = [outside[max(0, m.start() - 30):m.end() + 30].replace("\n", " ") for m in re.finditer(r"\bserve\b", outside, re.I)]
        check(not hits, "the word 'serve' appears in autoware_tt.py only between the TTAW-GUARD markers", "\n".join(hits[:5]))
        starts = [m.start() for m in re.finditer(r"\[cfg\.ttm_bin\(\)", cli)]
        check(all(begin < s < end for s in starts) and starts, "tt-model is only ever composed inside the guarded region")
    for rel in ("scripts/tt/ttaw_config.py", "scripts/tt/ttaw_cache.py", "scripts/tt/ttaw_backend.py"):
        if rel in views:
            bad = [n.lineno for n in ast.walk(views[rel][1]) if isinstance(n, (ast.List, ast.Tuple))
                   and any(isinstance(e, ast.Constant) and e.value == "serve" for e in n.elts)]
            check(not bad, "%s never builds an argv containing 'serve' (tt-model serve is only composed in the guarded region of the CLI)" % os.path.basename(rel), str(bad))

    # docker and ttserve verbs by AST
    problems, found = [], 0
    for rel, (src, tree, strings, _) in views.items():
        if tree is None:
            continue
        for n in ast.walk(tree):
            if isinstance(n, ast.List) and len(n.elts) >= 2 and isinstance(n.elts[0], ast.Constant) and n.elts[0].value == "docker":
                verb = n.elts[1].value if isinstance(n.elts[1], ast.Constant) else None
                found += 1
                if verb not in DOCKER_OK:
                    problems.append("%s line %d: docker %r" % (rel, n.lineno, verb))
            if isinstance(n, ast.Call) and func_name(n) in ("safe_docker", "safe_docker_stream") and n.args:
                a0 = n.args[0]
                if isinstance(a0, ast.List) and a0.elts and isinstance(a0.elts[0], ast.Constant):
                    found += 1
                    verb = a0.elts[0].value
                    if verb not in DOCKER_OK:
                        problems.append("%s line %d: safe_docker(%r)" % (rel, n.lineno, verb))
                    if verb == "image" and not (len(a0.elts) > 1 and getattr(a0.elts[1], "value", None) == "inspect"):
                        problems.append("%s line %d: docker image verb other than inspect" % (rel, n.lineno))
                    if verb == "network" and not (len(a0.elts) > 1 and getattr(a0.elts[1], "value", None) in ("ls", "inspect", "create")):
                        problems.append("%s line %d: docker network verb outside ls|inspect|create" % (rel, n.lineno))
            if isinstance(n, ast.Call) and func_name(n) in ("run", "Popen", "call", "check_call", "check_output") and n.args \
                    and isinstance(n.args[0], ast.List) and n.args[0].elts and isinstance(n.args[0].elts[0], ast.Constant) \
                    and n.args[0].elts[0].value in ("docker", "flock", "sudo", "kill", "pkill"):
                problems.append("%s line %d: subprocess spawns %r directly" % (rel, n.lineno, n.args[0].elts[0].value))
            if isinstance(n, ast.Call) and func_name(n) == "run_ttserve" and len(n.args) >= 3 and isinstance(n.args[2], ast.Constant):
                found += 1
                if n.args[2].value not in TTSERVE_OK:
                    problems.append("%s line %d: run_ttserve verb %r" % (rel, n.lineno, n.args[2].value))
    check(not problems and found >= 10, "docker verbs (ps inspect images version info image-inspect network ls|inspect|create pull) and ttserve verbs "
                                          "(start smoke stop status) are the only ones used in code (%d call sites seen)" % found, "\n".join(problems))
    # no write path under a workspace
    problems = []
    for rel, (src, tree, strings, _) in views.items():
        if tree is None:
            continue
        for n in ast.walk(tree):
            if not isinstance(n, ast.Call):
                continue
            name = func_name(n)
            writes = name in WRITE_CALLS
            if name == "open" and len(n.args) > 1 and isinstance(n.args[1], ast.Constant) and isinstance(n.args[1].value, str) \
                    and re.search(r"[wax+]", n.args[1].value):
                writes = True
            if not writes:
                continue
            for sub in ast.walk(n):
                hit = (isinstance(sub, ast.Attribute) and sub.attr == "ws_src") or (isinstance(sub, ast.Name) and sub.id == "ws_src") \
                    or (isinstance(sub, ast.Constant) and isinstance(sub.value, str) and ("aw_ws" in sub.value or sub.value in ("baseline_ws", "overlay_ws")))
                if hit:
                    problems.append("%s line %d: %s() with a workspace path" % (rel, n.lineno, name))
    check(not problems, "no write call is given a path under $TTAW_HOME/aw_ws or aw_ws_tt", "\n".join(problems))
    # runtime guard of the ttserve verbs
    import autoware_tt
    cfg = ttaw_config.load(environ=BASE_ENV)
    t = cfg.target("centerpoint")
    for verb in ("preflight", "wait", "serve", "restart", "kill", "stop --all"):
        check(raises(GuardError, autoware_tt.ttserve_argv, cfg, t, verb)[0], "ttserve verb '%s' raises GuardError" % verb)
    for verb in sorted(TTSERVE_OK):
        argv = autoware_tt.ttserve_argv(cfg, t, verb)
        check(argv[0] == cfg.ttserve_path() and argv[1:3] == [verb, t.package] and argv[3] == t.profile, "ttserve_argv(%s): argv[0] is the ttserve path, no wrapper" % verb, str(argv))
    check(autoware_tt.TTSERVE_VERBS == ("start", "smoke", "stop", "status"), "TTSERVE_VERBS is exactly start smoke stop status")


def sec_frozen_files():
    pins = repo_path("scripts/autoware/phase3d_pins.sh")
    if not os.path.isfile(pins):
        skip("ttserve.sh and env.sh match the Phase 3d pins", "phase3d_pins.sh not found")
    else:
        text = read(pins)
        for rel in ("scripts/tt/ttserve.sh", "scripts/env.sh"):
            m = re.search(r'\["%s"\]="([0-9a-f]{64})"' % re.escape(rel), text)
            if not m:
                skip("%s matches its Phase 3d pin" % rel, "no PIN_FILE_SHA line")
                continue
            got = sha256_bytes(read(repo_path(rel), "rb"))
            check(got == m.group(1), "%s sha256 equals its PIN_FILE_SHA line (not edited)" % rel, "%s vs %s" % (got, m.group(1)))
    git = shutil.which("git")
    if not git or not os.path.isdir(os.path.join(REPO, ".git")):
        skip("git diff against p3d-freeze", "git or the repository metadata is not available")
        return
    tags = subprocess.run([git, "-C", REPO, "tag"], stdout=subprocess.PIPE, universal_newlines=True).stdout.split()
    if "p3d-freeze" not in tags:
        skip("git diff against p3d-freeze", "tag p3d-freeze not found")
    else:
        paths = ["scripts/tt/ttserve.sh", "scripts/env.sh", "scripts/autoware/run.sh", "scripts/autoware/sim_common.sh", "scripts/autoware/p3_common.sh",
                 "scripts/autoware/run_planning_sim.sh", "scripts/autoware/run_logging_p3.sh", "overlay/patches"]
        p = subprocess.run([git, "-C", REPO, "diff", "--stat", "p3d-freeze", "--"] + paths, stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True)
        check(p.returncode == 0 and p.stdout.strip() == "", "git diff --stat p3d-freeze over the frozen files prints nothing", p.stdout + p.stderr)
    ign = subprocess.run([git, "-C", REPO, "check-ignore", "-q", "scripts/env.local.sh"], stdout=subprocess.PIPE)
    check(ign.returncode == 0, "scripts/env.local.sh stays git-ignored (the template is env.local.sh.example)")
    for rel in LINT_FILES:
        if os.path.isfile(repo_path(rel)):
            r = subprocess.run([git, "-C", REPO, "check-ignore", "-q", rel], stdout=subprocess.PIPE)
            if r.returncode == 0:
                check(False, "new file is not git-ignored: %s" % rel)
    check(True, "no new file is hidden by .gitignore")


def sec_syntax():
    for rel in NEW_CODE + ["scripts/tt/test_autoware_tt.py", "scripts/tt/test_autoware_tt_cli.py"]:
        p = repo_path(rel)
        if not os.path.isfile(p):
            skip("py_compile %s" % rel, "file does not exist")
            continue
        try:
            py_compile.compile(p, cfile=os.path.join(TMP, "pyc", os.path.basename(rel) + "c"), doraise=True)
            check(True, "py_compile %s" % rel)
        except py_compile.PyCompileError as exc:
            check(False, "py_compile %s" % rel, str(exc))
    for rel in ["bin/autoware-tt"] + NEW_CODE:
        if os.path.isfile(repo_path(rel)):
            check(os.access(repo_path(rel), os.X_OK), "%s has the executable bit" % rel)
    for rel in ("bin/autoware-tt", "scripts/env.local.sh.example"):
        p = repo_path(rel)
        if not os.path.isfile(p):
            skip("bash -n %s" % rel, "file does not exist")
            continue
        rc, out, err = run(["bash", "-n", p])
        check(rc == 0, "bash -n %s" % rel, err)
    ex = repo_path("scripts/env.local.sh.example")
    if os.path.isfile(ex):
        home = os.path.join(TMP, "tmplhome")
        os.makedirs(home, exist_ok=True)
        env = {"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "HOME": home}
        rc, out, err = run(["bash", "-c", 'set -u; source "$1"; echo "$TTAW_HOME|$TTAW_DATA|$AUTOWARE_DATA|$TTAW_CHIP_LOCK"', "x", ex], env=env)
        check(rc == 0 and out.strip() == "%s/ttaw-phase0|%s/data/tt-autoware|%s/autoware_data|%s/ttaw-phase0/ttaw-chip.lock" % (home, home, home, home),
              "env.local.sh.example is sourceable under set -u with a temp HOME and derives every value from $HOME", out + err)
        raw = read(ex)
        check(not any(l.strip().startswith("export PATH=") and "docker" in l for l in raw.split("\n") if not l.lstrip().startswith("#")),
              "the template ships no active PATH line (the real docker directory is a commented example)")
        check("TTAW_CHIP_LOCK" in raw and "docker" in raw.lower() and "DOCKER_HOST" in raw and "HF_BIN" in raw,
              "the template covers the chip lock, the real docker, DOCKER_HOST and HF_BIN")


# ================================================================================================ ROS wrapper
def sec_ros_wrapper():
    base = repo_path("overlay/src/autoware_tt")
    files = {"package.xml": os.path.join(base, "package.xml"), "CMakeLists.txt": os.path.join(base, "CMakeLists.txt"),
             "launch": os.path.join(base, "launch", "autoware_tt.launch.xml"), "README.md": os.path.join(base, "README.md")}
    for k, p in files.items():
        check(os.path.isfile(p), "ROS wrapper file exists: %s" % k)
    pkg = ET.parse(files["package.xml"]).getroot()
    check(pkg.tag == "package" and pkg.get("format") == "3", "package.xml is format 3")
    check(pkg.findtext("name") == "autoware_tt" == os.path.basename(base), "package name equals the directory (autoware_tt)")
    check(pkg.findtext("version") == "0.1.0" and pkg.findtext("license") == "Apache License 2.0" and pkg.find("maintainer").get("email") == "noreply@example.com",
          "package.xml: version 0.1.0, Apache License 2.0, maintainer noreply@example.com")
    check([e.text for e in pkg.findall("buildtool_depend")] == ["ament_cmake"], "package.xml: buildtool_depend ament_cmake")
    execs = set(e.text for e in pkg.findall("exec_depend"))
    check({"autoware_launch", "autoware_tt_client", "autoware_diffusion_planner", "autoware_lidar_centerpoint"} <= execs, "package.xml: the four exec_depend", str(execs))
    cm = read(files["CMakeLists.txt"])
    check("cmake_minimum_required(VERSION 3.14)" in cm and "project(autoware_tt)" in cm and "find_package(ament_cmake REQUIRED)" in cm
          and "install(DIRECTORY launch DESTINATION share/${PROJECT_NAME})" in cm and "ament_package()" in cm, "CMakeLists.txt installs launch/ and calls ament_package()")
    check("add_executable" not in cm and "add_library" not in cm, "the wrapper has no code to build")
    launch_text = read(files["launch"])
    root = ET.fromstring(launch_text.encode("utf-8"))
    check(root.tag == "launch", "autoware_tt.launch.xml parses as XML with a <launch> root")
    args = dict((a.get("name"), a) for a in root.findall("arg"))
    check(args["backend"].get("default") == "tensorrt", "arg backend defaults to tensorrt")
    check(args["planner_backend"].get("default") == "$(var backend)" and args["centerpoint_backend"].get("default") == "$(var backend)",
          "planner_backend and centerpoint_backend default to $(var backend)")
    check(args["simulator"].get("default") == "planning_simulator" and "map_path" in args and "default" not in args["map_path"].attrib
          and "vehicle_model" in args and "sensor_model" in args, "args simulator, map_path (required), vehicle_model, sensor_model")
    lets = root.findall("let")
    names = sorted(l.get("name") for l in lets)
    check(names == ["centerpoint_common_param_path", "diffusion_planner_param_path"], "the wrapper sets exactly two names with <let>", str(names))
    check(all(l.get("if") and "tt" in l.get("if") for l in lets), "both <let> tags carry an `if` that tests for tt")
    values = dict((l.get("name"), l.get("value")) for l in lets)
    check(values["diffusion_planner_param_path"] == "$(env TTAW_TT_PARAM_DIR)/diffusion-planner.param.yaml"
          and values["centerpoint_common_param_path"] == "$(env TTAW_TT_PARAM_DIR)/centerpoint.param.yaml",
          "the lets point into $(env TTAW_TT_PARAM_DIR) at the rendered file names", str(values))
    uses = re.findall(r"\$\(\s*(?:env|optenv)\s+TTAW_TT_PARAM_DIR[^)]*\)", launch_text)
    check(uses and all(u == "$(env TTAW_TT_PARAM_DIR)" for u in uses), "$(env TTAW_TT_PARAM_DIR) has no default (an unset variable fails loudly)", str(uses))
    declared = set(args) | set(names)
    for e in root.iter("arg"):
        declared.add(e.get("name"))
    check("yolox_param_path" not in declared and "param_file" not in declared, "the wrapper sets neither yolox_param_path nor param_file")
    inc = root.find("include")
    check(inc is not None and inc.get("file") == "$(find-pkg-share autoware_launch)/launch/$(var simulator).launch.xml",
          "the wrapper includes the stock simulator launch file of autoware_launch", str(inc.attrib if inc is not None else None))
    forwarded = [a.get("name") for a in (inc.findall("arg") if inc is not None else [])]
    check({"map_path", "vehicle_model", "sensor_model"} <= set(forwarded), "the include forwards map_path, vehicle_model, sensor_model", str(forwarded))
    check("UNVERIFIED" in launch_text and "UNVERIFIED" in read(files["README.md"]),
          "the launch file and the README both say the nested-argument behaviour is UNVERIFIED")
    # against the real launch files (read-only)
    real = os.path.join(REAL_TTAW_HOME, "aw_ws", "src", "launcher")
    if not os.path.isdir(real):
        skip("wrapper argument names exist in the real launch files", "%s does not exist" % real)
        return
    texts = []
    for dp, dn, fs in os.walk(real):
        for n in fs:
            if n.endswith(".launch.xml"):
                texts.append((os.path.join(dp, n), read(os.path.join(dp, n))))
    for nm in names:
        hit = [p for p, t in texts if 'name="%s"' % nm in t]
        check(bool(hit), "launch argument %s is declared in the real launch files (%d files)" % (nm, len(hit)))
    sim_dir = os.path.join(real, "autoware_launch", "autoware_launch", "launch")
    for sim in ("planning_simulator", "logging_simulator"):
        p = os.path.join(sim_dir, sim + ".launch.xml")
        if not os.path.isfile(p):
            skip("%s required arguments" % sim, "launch file not found")
            continue
        sroot = ET.parse(p).getroot()
        required = set(a.get("name") for a in sroot.findall("arg") if a.get("default") is None and a.get("value") is None)
        check(required <= (set(args) | set(forwarded)), "%s: every required argument %s is declared by the wrapper" % (sim, sorted(required)), str(required))
        declared_here = set(a.get("name") for a in sroot.findall("arg"))
        check({"map_path", "vehicle_model", "sensor_model"} <= declared_here, "%s declares map_path, vehicle_model, sensor_model" % sim)


def main():
    try:
        for fn in (sec_config, sec_config_against_real_pins, sec_safe_docker, sec_renderer, sec_renderer_vs_generators, sec_render_all,
                   sec_cost_tables, sec_demo_screen, sec_snapshot_doc, sec_scan_jit, sec_cache_verdicts, sec_weights, sec_adopt,
                   sec_stamp_dir, sec_prefetch, sec_static_guards, sec_frozen_files, sec_syntax, sec_ros_wrapper):
            section(fn)
    finally:
        shutil.rmtree(TMP, ignore_errors=True)
    print("")
    if Results.skipped:
        print("(%d checks skipped)" % Results.skipped)
    if Results.failed:
        print("test_autoware_tt: %d FAILED (%d checks passed)" % (Results.failed, Results.passed))
        return 1
    print("test_autoware_tt: %d checks passed" % Results.passed)
    return 0


if __name__ == "__main__":
    sys.exit(main())
