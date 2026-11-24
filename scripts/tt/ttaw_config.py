#!/usr/bin/env python3
"""ttaw_config.py - read config/autoware_tt.ini and derive every per-model value of bin/autoware-tt.

This is the library every other autoware-tt module imports (stdlib only, Python 3.8+). It only READS the ini
and the environment: it never creates a file, never talks to a chip and never starts or stops anything.

Library
  load(config_path=None, layout=None, sets=(), environ=None) -> Config
  Config.find / target / serve_targets / warm_targets / lock_for / chips / problems and the path helpers
  cache_root / hf_hub / stamp_dir / render_dir / ttserve_path / ttm_bin / ws_src / repo_root
  safe_docker(args, environ=None, timeout=30, allow_pull=False) -> (rc, stdout, stderr)
      the ONLY way any autoware-tt module runs docker: an allowlist (ps, inspect, images, version, info,
      image inspect, network ls|inspect|create, and pull only with allow_pull=True) that raises GuardError
      BEFORE a process is spawned for anything else (run, stop, kill, rm, restart, exec, start, rmi, prune, ...)
  safe_docker_stream(args, environ=None, timeout=7200, allow_pull=False, out=None) -> rc
      the same allowlist (the same check, before anything is spawned), but stdout and stderr are merged and written
      line by line to `out` (default stdout) while docker runs, so a long `docker pull` shows its progress. On a
      timeout the docker CLI gets SIGTERM (never SIGKILL) and the result is 124.

Per-model timing: Model.est_cold_s is the SUM of the per-profile estimates; Model.est_cold maps a profile to its own
estimate in seconds (the ini key est_cold_s is either one number, for a model with one warm profile, or a list of
<profile>:<seconds> for a model with several). Model.timeout_draft is True when the ini marks timeout_ms as an unmeasured draft.
Model.warm_requests is the N of `ttserve smoke -n N` that `up` and `switch` run right after a start, and `up` also on a
server that is already up (ini key warm_requests, 1..1000, default 1).

Typing of Config.host: the numeric keys (min_hugepages_1g, rmem_max_min, boot_timeout_s, warm_lock_wait_s,
cold_cache_bytes, min_disk_gb) are int, every other key is str. Model is hashable and compares equal to its
name, so Target.model may be used as a Model or as the name string.

Command line (a sanity check of the ini, nothing else)
  python3 -B -I scripts/tt/ttaw_config.py check [--layout L] [--config F] [--set K=V]...
  python3 -B -I scripts/tt/ttaw_config.py show  [--layout L] [--config F] [--set K=V]...
    check  validate the ini: every layout, or only L when --layout (or AUTOWARE_TT_LAYOUT) is given
    show   print the serve target of every model (chip, port, container, URL, lock) for one layout
  --set K=V (repeatable): chip.<model>=N | port.<model>=P | profile.<model>=NAME | host.<key>=V
  Exit codes: 0 ok, 2 usage error, unreadable ini or a problem in the ini. -h/--help prints this text.
"""
import configparser
import os
import re
import subprocess
import sys
import threading

PREFIX = "autoware-tt:"

HEX40_RE = re.compile(r"^[0-9a-f]{40}$")
IMAGE_TAG_RE = re.compile(r"^[0-9a-f]{12}$")
SAFE_TOKEN_RE = re.compile(r"^[A-Za-z0-9._:/@+-]*$")
INT_RE = re.compile(r"^[+-]?[0-9]+$")
VERSION_RE = re.compile(r"^[0-9][0-9.]*$")
ROW_KEY_RE = re.compile(r"^(chip|port)=([+-]?[0-9]+)$")

PORT_MIN, PORT_MAX = 1024, 65535
WARM_REQUESTS_MIN, WARM_REQUESTS_MAX = 1, 1000
DEFAULT_CHIP_LOCK = "/tmp/ttaw-chip.lock"

# [host] keys with their built-in fallback (the values of config/autoware_tt.ini). A key missing from the ini
# is reported by problems(); the fallback only keeps the accessors usable.
HOST_DEFAULTS = {
    "default_layout": "machine1",
    "network": "ttaw",
    "namespace": "changh95",
    "expect_kmd": "2.11.0",
    "expect_fw": "19.15.0.0",
    "min_hugepages_1g": 1,
    "rmem_max_min": 5242880,
    "boot_timeout_s": 1500,
    "warm_lock_wait_s": 20,
    "cold_cache_bytes": 65536,
    "min_disk_gb": 60,
    "autoware_image": "ghcr.io/autowarefoundation/autoware:universe-devel-cuda-humble-2.0.0",
    "derived_image": "ttaw-autoware:humble-2.0.0-dp",
    "baseline_ws": "aw_ws",
    "overlay_ws": "aw_ws_tt",
}
HOST_INT_MIN = {  # numeric host keys and their smallest valid value
    "min_hugepages_1g": 0, "rmem_max_min": 0, "boot_timeout_s": 1,
    "warm_lock_wait_s": 0, "cold_cache_bytes": 0, "min_disk_gb": 0,
}
HOST_MAY_BE_EMPTY = ("expect_kmd", "expect_fw")  # empty value = skip that version pin

MODEL_KEYS = (
    "aliases", "package", "revision", "image", "profiles", "serve_profile", "warm_profiles",
    "weights_repo", "weights_revision", "module", "integrated", "stock", "inject", "launch_arg",
    "timeout_ms", "timeout_draft", "est_cold_s", "warm_requests", "diff_doc", "note",
)
MODEL_OPTIONAL = ("aliases", "note", "timeout_draft", "warm_requests")   # may be absent (then empty / no / 1)
MODEL_FREE_TEXT = ("note",)                   # exempt from the character-set rule
MODULES = ("planner", "centerpoint", "yolox", "bevdet", "bevformer")
INJECT_MODES = ("replace", "after_ros_params")
LAYOUT_RESERVED = ("description", "concurrent", "enabled")
BACKEND_WS = ("baseline", "overlay")

_DOCKER_PLAIN = ("ps", "inspect", "images", "version", "info")
_DOCKER_SUB = {"image": ("inspect",), "network": ("ls", "inspect", "create")}


class ConfigError(Exception):
    """The ini cannot be used (unreadable, malformed, unknown layout, model or key)."""


class GuardError(Exception):
    """A call was refused by a safety allowlist before anything was spawned."""


# ----------------------------------------------------------------------------------------------- helpers
def repo_root():
    """The repository root: scripts/tt/ttaw_config.py -> three levels up."""
    return os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def _home(env):
    return env.get("HOME") or os.path.expanduser("~")


def _split(value):
    return (value or "").split()


def _is_int(text):
    return bool(INT_RE.match((text or "").strip()))


def _bad_chars(value):
    """Whitespace-separated tokens of value that are outside the safe character set."""
    return [t for t in _split(value) if not SAFE_TOKEN_RE.match(t)]


def _rel_path_problem(value):
    """None when value is a relative path without '..' components, else the reason."""
    if not value:
        return "is empty"
    if value.startswith("/") or value.startswith("~"):
        return "must be a relative path"
    if ".." in value.split("/"):
        return "must not contain '..'"
    return None


# ----------------------------------------------------------------------------------------------- Model
class Model(object):
    """One [model.<name>] section. See config/autoware_tt.ini for the meaning of every key."""

    def __init__(self, name, namespace):
        self.name = name
        self.namespace = namespace
        self.aliases = []
        self.package = ""
        self.revision = ""
        self.image = ""
        self.profiles = []
        self.serve_profile = ""
        self.warm_profiles = []
        self.weights_repo = ""
        self.weights_revision = ""
        self.module = ""
        self.integrated = False
        self.stock = ""
        self.inject = ""
        self.launch_arg = ""
        self.timeout_ms = 0
        self.timeout_draft = False
        self.est_cold = {}      # profile -> estimated seconds of a first boot (see est_cold_s in the ini)
        self.est_cold_s = 0     # the sum of est_cold
        self.warm_requests = 1  # N of `ttserve smoke -n N` after a start (`up`, `switch`) and on a running server (`up`)
        self.diff_doc = ""
        self.note = ""
        self.errors = []   # parse-level problems (missing or non-numeric keys)
        self.raw = {}      # the strings as read, for the character-set rule

    @property
    def repo(self):
        return "%s/%s" % (self.namespace, self.package)

    def __str__(self):
        return self.name

    def __repr__(self):
        return "Model(%s)" % self.name

    def __hash__(self):
        return hash(self.name)

    def __eq__(self, other):
        if isinstance(other, Model):
            return self.name == other.name
        if isinstance(other, str):
            return self.name == other
        return NotImplemented

    def __ne__(self, other):
        r = self.__eq__(other)
        return r if r is NotImplemented else not r


def _parse_est_cold(value, warm_profiles, where):
    """({profile: seconds}, [problem]) from the est_cold_s text: one number (a model with exactly one warm profile) or
    one <profile>:<seconds> token per warm profile. An absent key gives no estimate and no problem."""
    est, problems = {}, []
    tokens = _split(value)
    if not tokens:
        return est, problems
    if len(tokens) == 1 and _is_int(tokens[0]):
        if len(warm_profiles) == 1:
            est[warm_profiles[0]] = int(tokens[0])
        else:
            problems.append("%s: est_cold_s is one number but the model has %d warm profiles: write one "
                            "<profile>:<seconds> per warm profile (%s)" % (where, len(warm_profiles), " ".join(warm_profiles)))
        return est, problems
    for tok in tokens:
        prof, sep, secs = tok.partition(":")
        if not sep or not prof or not _is_int(secs):
            problems.append("%s: est_cold_s entry '%s' must read <profile>:<seconds>" % (where, tok))
            continue
        if prof in est:
            problems.append("%s: est_cold_s lists profile '%s' twice" % (where, prof))
            continue
        est[prof] = int(secs)
    for prof in est:
        if prof not in warm_profiles:
            problems.append("%s: est_cold_s names profile '%s', which is not a warm profile (%s)"
                            % (where, prof, " ".join(warm_profiles)))
    missing = [p for p in warm_profiles if p not in est]
    if missing and not problems:
        problems.append("%s: est_cold_s has no estimate for warm profile(s) %s" % (where, " ".join(missing)))
    return est, problems


def _build_model(name, items, namespace):
    m = Model(name, namespace)
    m.raw = dict(items)
    err = m.errors
    where = "model.%s" % name
    for key in items:
        if key not in MODEL_KEYS:
            err.append("%s: unknown key '%s'" % (where, key))
    for key in MODEL_KEYS:
        if key not in items and key not in MODEL_OPTIONAL:
            err.append("%s: missing key '%s'" % (where, key))

    def text(key):
        return (items.get(key) or "").strip()

    def number(key):
        value = text(key)
        if key not in items:
            return 0
        if not _is_int(value):
            err.append("%s: %s is not an integer: '%s'" % (where, key, value))
            return 0
        return int(value)

    m.aliases = _split(items.get("aliases"))
    m.package = text("package")
    m.revision = text("revision")
    m.image = text("image")
    m.profiles = _split(items.get("profiles"))
    m.serve_profile = text("serve_profile")
    m.warm_profiles = _split(items.get("warm_profiles"))
    m.weights_repo = text("weights_repo")
    m.weights_revision = text("weights_revision")
    m.module = text("module")
    integrated = text("integrated")
    if "integrated" in items and integrated not in ("yes", "no"):
        err.append("%s: integrated must be yes or no, got '%s'" % (where, integrated))
    m.integrated = integrated == "yes"
    m.stock = text("stock")
    m.inject = text("inject")
    m.launch_arg = text("launch_arg")
    m.timeout_ms = number("timeout_ms")
    draft = text("timeout_draft")
    if draft not in ("", "yes", "no"):
        err.append("%s: timeout_draft must be yes or no, got '%s'" % (where, draft))
    m.timeout_draft = draft == "yes"
    m.est_cold, est_errors = _parse_est_cold(text("est_cold_s"), m.warm_profiles, where)
    err.extend(est_errors)
    m.est_cold_s = sum(m.est_cold.values())
    if "warm_requests" in items:
        m.warm_requests = number("warm_requests")
    m.diff_doc = text("diff_doc")
    m.note = text("note")
    return m


# ----------------------------------------------------------------------------------------------- Layout
class _Layout(object):
    def __init__(self, name):
        self.name = name
        self.description = ""
        self.concurrent = False
        self.enabled = []
        self.rows = {}        # model name -> (chip, port), ini order
        self.errors = []
        self.raw = {}


def _build_layout(name, items):
    lay = _Layout(name)
    lay.raw = dict(items)
    where = "layout.%s" % name
    lay.description = (items.get("description") or "").strip()
    conc = (items.get("concurrent") or "").strip()
    if "concurrent" not in items:
        lay.errors.append("%s: missing key 'concurrent'" % where)
    elif conc not in ("yes", "no"):
        lay.errors.append("%s: concurrent must be yes or no, got '%s'" % (where, conc))
    lay.concurrent = conc == "yes"
    if "enabled" not in items:
        lay.errors.append("%s: missing key 'enabled'" % where)
    lay.enabled = _split(items.get("enabled"))
    for key, value in items.items():
        if key in LAYOUT_RESERVED:
            continue
        tokens = _split(value)
        parsed = {}
        for tok in tokens:
            mt = ROW_KEY_RE.match(tok)
            if mt and mt.group(1) not in parsed:
                parsed[mt.group(1)] = int(mt.group(2))
            else:
                parsed = None
                break
        if parsed is None or sorted(parsed) != ["chip", "port"] or len(tokens) != 2:
            lay.errors.append("%s: row for '%s' must read 'chip=<int> port=<int>', got '%s'"
                              % (where, key, value.strip()))
            continue
        lay.rows[key] = (parsed["chip"], parsed["port"])
    return lay


# ----------------------------------------------------------------------------------------------- Target
class Target(object):
    """One (model, profile) pair on one chip and port of the selected layout."""

    def __init__(self, model, profile, chip, port, container, url, host_url, lock, state_file, cache_dir):
        self.model = model          # the Model (compares equal to its name string)
        self.name = model.name
        self.package = model.package
        self.profile = profile
        self.chip = chip
        self.port = port
        self.container = container
        self.url = url
        self.host_url = host_url
        self.lock = lock
        self.state_file = state_file
        self.cache_dir = cache_dir

    def __repr__(self):
        return "Target(%s:%s chip=%d port=%d %s)" % (self.name, self.profile, self.chip, self.port, self.container)


# ----------------------------------------------------------------------------------------------- Config
class Config(object):
    """The loaded ini for one layout. Built by load(); attributes:

    path layout layout_names host models(name->Model, ini order) description concurrent enabled
    rows(name->(chip, port)) ttaw_home chip_lock_base environ
    """

    def __init__(self, path, layout, layout_names, host, host_raw, models, layout_obj, environ, load_problems):
        self.path = path
        self.layout = layout
        self.layout_names = list(layout_names)
        self.host = host
        self.models = models
        self.description = layout_obj.description
        self.concurrent = layout_obj.concurrent
        self.enabled = list(layout_obj.enabled)
        rows = {}
        for name in models:
            if name in layout_obj.rows:
                rows[name] = layout_obj.rows[name]
        for name, row in layout_obj.rows.items():
            rows.setdefault(name, row)   # rows of unknown models stay visible so problems() can name them
        self.rows = rows
        self.environ = environ
        self.ttaw_home = environ.get("TTAW_HOME") or os.path.join(_home(environ), "ttaw-phase0")
        self.chip_lock_base = environ.get("TTAW_CHIP_LOCK") or DEFAULT_CHIP_LOCK
        self._layout_obj = layout_obj
        self._host_raw = host_raw
        self._load_problems = list(load_problems)

    # ------------------------------------------------------------------------------------- lookup
    def find(self, name_or_alias):
        """Model by name, alias, package ('centerpoint-p150') or repo ('changh95/centerpoint-p150')."""
        if isinstance(name_or_alias, Model):
            if name_or_alias.name in self.models:
                return self.models[name_or_alias.name]
            raise ConfigError("unknown model '%s'" % name_or_alias.name)
        key = (name_or_alias or "").strip()
        if key in self.models:
            return self.models[key]
        for m in self.models.values():
            if key in m.aliases:
                return m
        for m in self.models.values():
            if key and (key == m.package or key == m.repo):
                return m
        known = []
        for m in self.models.values():
            known.append(m.name)
        raise ConfigError("unknown model '%s' (known: %s)" % (key, " ".join(known)))

    def lock_for(self, chip):
        """Chip lock file: TTAW_CHIP_LOCK unchanged for chip 0 (the file other chip users also lock);
        AUTOWARE_TT_LOCK_<N> or ${TTAW_CHIP_LOCK%.lock}.chip<N>.lock for chip N > 0."""
        chip = int(chip)
        if chip <= 0:
            return self.chip_lock_base
        override = self.environ.get("AUTOWARE_TT_LOCK_%d" % chip)
        if override:
            return override
        base = self.chip_lock_base
        if base.endswith(".lock"):
            base = base[:-len(".lock")]
        return "%s.chip%d.lock" % (base, chip)

    def target(self, name, profile=None):
        """Target of a model (default: its serve profile). 'model:profile' is accepted for name."""
        if profile is None and isinstance(name, str) and ":" in name:
            name, profile = name.split(":", 1)
        m = self.find(name)
        prof = profile or m.serve_profile
        if prof not in m.profiles:
            raise ConfigError("model %s has no profile '%s' (profiles: %s)" % (m.name, prof, " ".join(m.profiles)))
        if m.name not in self.rows:
            raise ConfigError("layout %s has no row for model %s" % (self.layout, m.name))
        chip, port = self.rows[m.name]
        container = "tt-model-%s-%s" % (m.package, prof)
        return Target(
            model=m, profile=prof, chip=chip, port=port, container=container,
            url="http://%s:%d" % (container, port),
            host_url="http://127.0.0.1:%d" % port,
            lock=self.lock_for(chip),
            state_file=os.path.join(self.ttaw_home, "run", "ttserve", container + ".state"),
            cache_dir=os.path.join(self.cache_root(), m.package),
        )

    def serve_targets(self, names=None):
        """Serve-profile targets, in the order of names (default: every model in ini order)."""
        if names is None:
            names = list(self.models)
        return [self.target(n) for n in names]

    def warm_targets(self, names=None):
        """One target per warm profile of the selected models (default: all), ordered by chip, then ini
        order of the model, then order of warm_profiles."""
        if names is None:
            selected = list(self.models.values())
        else:
            selected = []
            for n in names:
                m = self.find(n.split(":", 1)[0] if isinstance(n, str) else n)
                if m not in selected:
                    selected.append(m)
        order = list(self.models)
        items = []
        for m in selected:
            for pi, prof in enumerate(m.warm_profiles):
                t = self.target(m.name, prof)
                items.append(((t.chip, order.index(m.name), pi), t))
        items.sort(key=lambda pair: pair[0])
        return [t for _, t in items]

    def chips(self):
        """Sorted distinct chip numbers used by the rows of this layout."""
        return sorted(set(chip for chip, _ in self.rows.values()))

    # ------------------------------------------------------------------------------------- paths
    def cache_root(self):
        """tt-model's own cache (JIT caches, pulled manifests, installed.json)."""
        env = self.environ
        return env.get("TTAW_TTM_CACHE_ROOT") or os.path.join(_home(env), ".cache", "tt-model")

    def hf_hub(self):
        """Hugging Face hub cache directory."""
        env = self.environ
        if env.get("HF_HUB_CACHE"):
            return env["HF_HUB_CACHE"]
        if env.get("HF_HOME"):
            return os.path.join(env["HF_HOME"], "hub")
        return os.path.join(_home(env), ".cache", "huggingface", "hub")

    def stamp_dir(self):
        """Where warm records are written (<package>.json)."""
        return self.environ.get("TTAW_STAMP_DIR") or os.path.join(self.ttaw_home, "run", "autoware_tt", "warm")

    def started_dir(self):
        """Where `up` and `switch` record that THIS tool spawned a server (<container>.json); `down` and `switch`
        stop only a server with a matching record unless --include-foreign is given."""
        return os.path.join(self.ttaw_home, "run", "autoware_tt", "started")

    def render_dir(self):
        """Default output directory of rendered parameter files for this layout."""
        return os.path.join(self.ttaw_home, "logs", "aw_sim", "autoware_tt_params", self.layout)

    def ttserve_path(self):
        return self.environ.get("AUTOWARE_TT_TTSERVE") or os.path.join(repo_root(), "scripts", "tt", "ttserve.sh")

    def ttm_bin(self):
        return self.environ.get("TTM_BIN") or os.path.join(self.ttaw_home, "venv", "tt-model", "bin", "tt-model")

    def ws_src(self, which):
        """<TTAW_HOME>/<baseline_ws|overlay_ws>/src; which is 'baseline' or 'overlay'."""
        if which not in BACKEND_WS:
            raise ConfigError("ws_src: which must be 'baseline' or 'overlay', got '%s'" % (which,))
        return os.path.join(self.ttaw_home, self.host[which + "_ws"], "src")

    def repo_root(self):
        return repo_root()

    # ------------------------------------------------------------------------------------- validation
    def problems(self):
        """Every defect of the config as a list of strings (empty = valid)."""
        out = list(self._load_problems)
        out.extend(self._host_problems())
        out.extend(self._model_problems())
        out.extend(self._layout_problems())
        return out

    def _host_problems(self):
        out = []
        for key in HOST_DEFAULTS:
            value = self.host.get(key)
            raw = self._host_raw.get(key)
            if raw is None:
                out.append("host: missing key '%s'" % key)
                continue
            if key in HOST_INT_MIN:
                if value < HOST_INT_MIN[key]:
                    out.append("host: %s must be >= %d, got %d" % (key, HOST_INT_MIN[key], value))
                continue
            if not value and key not in HOST_MAY_BE_EMPTY:
                out.append("host: %s must not be empty" % key)
            if _bad_chars(raw):
                out.append("host: %s has characters outside A-Za-z0-9._:/@+-: '%s'" % (key, raw))
            if key in ("expect_kmd", "expect_fw") and value and not VERSION_RE.match(value):
                out.append("host: %s must be a version like 2.11.0, got '%s'" % (key, value))
            if key in ("baseline_ws", "overlay_ws") and value and ("/" in value or value in (".", "..")):
                out.append("host: %s must be a directory name under TTAW_HOME, got '%s'" % (key, value))
        for key in self._host_raw:
            if key not in HOST_DEFAULTS:
                out.append("host: unknown key '%s'" % key)
        if self.host.get("default_layout") and self.host["default_layout"] not in self.layout_names:
            out.append("host: default_layout '%s' is not a defined layout (%s)"
                       % (self.host["default_layout"], " ".join(self.layout_names)))
        return out

    def _model_problems(self):
        out = []
        if not self.models:
            out.append("no [model.<name>] section")
        seen_name = {}
        seen_pkg = {}
        containers = {}
        for m in self.models.values():
            w = "model.%s" % m.name
            out.extend(m.errors)
            if _bad_chars(m.name):
                out.append("%s: name has characters outside A-Za-z0-9._:/@+-" % w)
            for key, raw in m.raw.items():
                if key in MODEL_FREE_TEXT or key not in MODEL_KEYS:
                    continue
                bad = _bad_chars(raw)
                if bad:
                    out.append("%s: %s has characters outside A-Za-z0-9._:/@+-: '%s'" % (w, key, raw.strip()))
            for ident in [m.name] + m.aliases:
                if ident in seen_name and seen_name[ident] != m.name:
                    out.append("%s: name or alias '%s' is already used by model %s" % (w, ident, seen_name[ident]))
                seen_name.setdefault(ident, m.name)
            if m.package:
                if m.package in seen_pkg and seen_pkg[m.package] != m.name:
                    out.append("%s: package '%s' is already used by model %s" % (w, m.package, seen_pkg[m.package]))
                seen_pkg.setdefault(m.package, m.name)
            elif "package" in m.raw:
                out.append("%s: package is empty" % w)
            if "revision" in m.raw and not HEX40_RE.match(m.revision):
                out.append("%s: revision must be 40 lower-case hex characters, got '%s'" % (w, m.revision))
            if "weights_revision" in m.raw and not HEX40_RE.match(m.weights_revision):
                out.append("%s: weights_revision must be 40 lower-case hex characters, got '%s'"
                           % (w, m.weights_revision))
            if "image" in m.raw:
                head, _, tag = m.image.rpartition(":")
                if head != "tt-model/%s" % m.package or not IMAGE_TAG_RE.match(tag):
                    out.append("%s: image must read tt-model/%s:<12 hex>, got '%s'" % (w, m.package, m.image))
            if "weights_repo" in m.raw and (m.weights_repo.count("/") != 1 or m.weights_repo.startswith("/")
                                            or m.weights_repo.endswith("/")):
                out.append("%s: weights_repo must read <org>/<repo>, got '%s'" % (w, m.weights_repo))
            if "profiles" in m.raw and not m.profiles:
                out.append("%s: profiles is empty" % w)
            if len(set(m.profiles)) != len(m.profiles):
                out.append("%s: profiles lists a profile twice" % w)
            if "serve_profile" in m.raw and m.serve_profile not in m.profiles:
                out.append("%s: serve_profile '%s' is not in profiles (%s)"
                           % (w, m.serve_profile, " ".join(m.profiles)))
            if "warm_profiles" in m.raw:
                if not m.warm_profiles:
                    out.append("%s: warm_profiles is empty" % w)
                extra = [p for p in m.warm_profiles if p not in m.profiles]
                if extra:
                    out.append("%s: warm_profiles %s not in profiles (%s)" % (w, " ".join(extra), " ".join(m.profiles)))
                if len(set(m.warm_profiles)) != len(m.warm_profiles):
                    out.append("%s: warm_profiles lists a profile twice" % w)
            if "timeout_ms" in m.raw and m.timeout_ms <= 0 and _is_int(m.raw["timeout_ms"]):
                out.append("%s: timeout_ms must be > 0 (always written explicitly), got %d" % (w, m.timeout_ms))
            if "warm_requests" in m.raw and _is_int(m.raw["warm_requests"]) \
                    and not WARM_REQUESTS_MIN <= m.warm_requests <= WARM_REQUESTS_MAX:
                out.append("%s: warm_requests must be in %d..%d, got %d"
                           % (w, WARM_REQUESTS_MIN, WARM_REQUESTS_MAX, m.warm_requests))
            for prof, secs in m.est_cold.items():
                if secs < 0:
                    out.append("%s: est_cold_s of profile %s must be >= 0, got %d" % (w, prof, secs))
            if "module" in m.raw and m.module not in MODULES:
                out.append("%s: module must be one of %s, got '%s'" % (w, "|".join(MODULES), m.module))
            if "inject" in m.raw and m.inject not in INJECT_MODES:
                out.append("%s: inject must be one of %s, got '%s'" % (w, "|".join(INJECT_MODES), m.inject))
            elif m.module in MODULES and "inject" in m.raw:
                want = "replace" if m.module == "planner" else "after_ros_params"
                if m.inject != want:
                    out.append("%s: module %s needs inject = %s, got '%s'" % (w, m.module, want, m.inject))
            for key in ("stock", "diff_doc"):
                if key in m.raw:
                    why = _rel_path_problem(getattr(m, key))
                    if why:
                        out.append("%s: %s %s: '%s'" % (w, key, why, getattr(m, key)))
            if "launch_arg" in m.raw and not m.launch_arg:
                out.append("%s: launch_arg is empty" % w)
            for prof in m.profiles:
                cname = "tt-model-%s-%s" % (m.package, prof)
                if cname in containers and containers[cname] != (m.name, prof):
                    out.append("%s: container name %s is also used by %s profile %s"
                               % (w, cname, containers[cname][0], containers[cname][1]))
                containers.setdefault(cname, (m.name, prof))
        return out

    def _layout_problems(self):
        out = []
        lay = self._layout_obj
        w = "layout.%s" % self.layout
        out.extend(lay.errors)
        for key, raw in lay.raw.items():
            if key == "description" or key not in LAYOUT_RESERVED:
                continue
            if _bad_chars(raw):
                out.append("%s: %s has characters outside A-Za-z0-9._:/@+-: '%s'" % (w, key, raw.strip()))
        for key in lay.raw:
            if key not in LAYOUT_RESERVED and _bad_chars(key):
                out.append("%s: row name '%s' has characters outside A-Za-z0-9._:/@+-" % (w, key))
        for name in self.models:
            if name not in self.rows:
                out.append("%s: model %s has no row (chip=<int> port=<int>)" % (w, name))
        for name in self.rows:
            if name not in self.models:
                out.append("%s: row for unknown model '%s'" % (w, name))
        for name, (chip, port) in self.rows.items():
            if chip < 0:
                out.append("%s: %s chip must be >= 0, got %d" % (w, name, chip))
            if port < PORT_MIN or port > PORT_MAX:
                out.append("%s: %s port must be in %d..%d, got %d" % (w, name, PORT_MIN, PORT_MAX, port))
        names = list(self.rows)
        for i, a in enumerate(names):
            for b in names[i + 1:]:
                (chip_a, port_a), (chip_b, port_b) = self.rows[a], self.rows[b]
                if port_a == port_b and chip_a != chip_b:
                    out.append("%s: %s (chip %d) and %s (chip %d) both use port %d"
                               % (w, a, chip_a, b, chip_b, port_a))
        extra = [n for n in self.enabled if n not in self.models]
        if extra:
            out.append("%s: enabled names unknown model(s): %s" % (w, " ".join(extra)))
        if len(set(self.enabled)) != len(self.enabled):
            out.append("%s: enabled lists a model twice" % w)
        by_chip = {}
        for n in self.enabled:
            if n in self.rows:
                by_chip.setdefault(self.rows[n][0], []).append(n)
        for chip in sorted(by_chip):
            if len(set(by_chip[chip])) > 1:
                out.append("%s: enabled models %s share chip %d" % (w, " ".join(by_chip[chip]), chip))
        if not self.concurrent and len(self.enabled) > 1:
            out.append("%s: concurrent = no but %d models are enabled (%s)"
                       % (w, len(self.enabled), " ".join(self.enabled)))
        return out


# ----------------------------------------------------------------------------------------------- load
def _read_ini(path):
    parser = configparser.ConfigParser(
        interpolation=None, delimiters=("=",), comment_prefixes=("#",), inline_comment_prefixes=None,
        strict=True, empty_lines_in_values=False,
    )
    try:
        with open(path, "r", encoding="utf-8") as fh:
            parser.read_file(fh, source=path)
    except (OSError, UnicodeDecodeError) as exc:
        raise ConfigError("cannot read %s: %s" % (path, exc))
    except configparser.Error as exc:
        raise ConfigError("cannot parse %s: %s" % (path, str(exc).replace("\n", " ")))
    return parser


def _parse_sets(sets):
    """['chip.m=1', ...] -> [(kind, subject, value)] with kind in chip|port|profile|host."""
    out = []
    if isinstance(sets, str):
        sets = [sets]
    for item in sets or ():
        if "=" not in item:
            raise ConfigError("--set %s: expected KEY=VALUE" % item)
        key, value = item.split("=", 1)
        kind, dot, subject = key.partition(".")
        if not dot or not subject or kind not in ("chip", "port", "profile", "host"):
            raise ConfigError("--set %s: key must be chip.<model>, port.<model>, profile.<model> or host.<key>" % item)
        out.append((kind, subject, value))
    return out


def load(config_path=None, layout=None, sets=(), environ=None):
    """Read the ini and return the Config of one layout. environ is copied (default os.environ).

    Precedence for [host] values: ini < environment AUTOWARE_TT_<KEY> < --set host.<key>=V.
    Unknown layout, model or --set key raises ConfigError; defects of the content are reported by
    Config.problems() instead, so a caller can print all of them at once."""
    env = dict(os.environ if environ is None else environ)
    path = config_path or env.get("AUTOWARE_TT_CONFIG") or os.path.join(repo_root(), "config", "autoware_tt.ini")
    parser = _read_ini(path)
    parsed_sets = _parse_sets(sets)
    load_problems = []

    # [host]: ini, then environment, then --set
    if not parser.has_section("host"):
        raise ConfigError("%s has no [host] section" % path)
    host_raw = dict(parser.items("host"))
    for key in HOST_DEFAULTS:
        ev = "AUTOWARE_TT_" + key.upper()
        if ev in env:
            host_raw[key] = env[ev]
    for kind, subject, value in parsed_sets:
        if kind == "host":
            if subject not in HOST_DEFAULTS:
                raise ConfigError("--set host.%s: unknown host key (known: %s)" % (subject, " ".join(HOST_DEFAULTS)))
            if subject in HOST_INT_MIN and not _is_int(value):
                raise ConfigError("--set host.%s=%s: not an integer" % (subject, value))
            host_raw[subject] = value
    host = {}
    for key, default in HOST_DEFAULTS.items():
        if key in HOST_INT_MIN:
            text = (host_raw.get(key) or "").strip() if key in host_raw else None
            if text is not None and not _is_int(text):
                load_problems.append("host: %s is not an integer: '%s'" % (key, text))
                host[key] = default
            else:
                host[key] = int(text) if text is not None else default
        else:
            host[key] = (host_raw[key] or "").strip() if key in host_raw else default

    # [model.*] and [layout.*]
    models = {}
    layouts = {}
    for sec in parser.sections():
        if sec == "host":
            continue
        if sec.startswith("model."):
            name = sec[len("model."):]
            if not name:
                load_problems.append("section [%s] has no model name" % sec)
                continue
            models[name] = _build_model(name, dict(parser.items(sec)), host["namespace"])
        elif sec.startswith("layout."):
            name = sec[len("layout."):]
            if not name:
                load_problems.append("section [%s] has no layout name" % sec)
                continue
            layouts[name] = _build_layout(name, dict(parser.items(sec)))
        else:
            load_problems.append("unknown section [%s]" % sec)
    if not layouts:
        raise ConfigError("%s defines no [layout.<name>] section" % path)

    chosen = layout or env.get("AUTOWARE_TT_LAYOUT") or host["default_layout"]
    if chosen not in layouts:
        raise ConfigError("unknown layout '%s' (known: %s)" % (chosen, " ".join(layouts)))
    lay = layouts[chosen]

    cfg = Config(path, chosen, list(layouts), host, host_raw, models, lay, env, load_problems)
    _apply_sets(cfg, lay, parsed_sets)
    return cfg


def _apply_sets(cfg, lay, parsed_sets):
    """Apply chip.<model>, port.<model> and profile.<model> overrides to the selected layout/model."""
    rows = dict(cfg.rows)
    for kind, subject, value in parsed_sets:
        if kind == "host":
            continue
        model = cfg.find(subject)
        if kind == "profile":
            if value not in model.profiles:
                raise ConfigError("--set profile.%s=%s: not in profiles (%s)" % (subject, value, " ".join(model.profiles)))
            model.serve_profile = value
            continue
        if not _is_int(value):
            raise ConfigError("--set %s.%s=%s: not an integer" % (kind, subject, value))
        if model.name not in rows:
            raise ConfigError("--set %s.%s: layout %s has no row for %s" % (kind, subject, cfg.layout, model.name))
        chip, port = rows[model.name]
        rows[model.name] = (int(value), port) if kind == "chip" else (chip, int(value))
    cfg.rows = rows


# ----------------------------------------------------------------------------------------------- docker guard
def _docker_check(args, allow_pull):
    """Raise GuardError unless args is an allowed read-only docker call."""
    if not isinstance(args, (list, tuple)) or not args or not all(isinstance(a, str) for a in args):
        raise GuardError("safe_docker: args must be a non-empty list of strings")
    verb = args[0]
    if verb in _DOCKER_PLAIN:
        return
    if verb in _DOCKER_SUB and len(args) > 1 and args[1] in _DOCKER_SUB[verb]:
        return
    if verb == "pull" and allow_pull:
        return
    raise GuardError("safe_docker: 'docker %s' is not allowed (allowed: %s, image inspect, network ls|inspect|create%s)"
                     % (" ".join(args[:2]), ", ".join(_DOCKER_PLAIN), ", pull only with allow_pull" if not allow_pull else ""))


def safe_docker(args, environ=None, timeout=30, allow_pull=False):
    """Run `docker <args>` (resolved through PATH) and return (rc, stdout, stderr).

    The guard runs BEFORE any process is spawned. A missing docker binary gives (127, '', 'docker not found'),
    a timeout (124, partial stdout, message)."""
    _docker_check(args, allow_pull)
    env = dict(os.environ if environ is None else environ)
    try:
        proc = subprocess.run(["docker"] + list(args), env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                              stderr=subprocess.PIPE, close_fds=True, timeout=timeout,
                              encoding="utf-8", errors="replace")
    except FileNotFoundError:
        return 127, "", "docker not found"
    except PermissionError as exc:
        return 126, "", "docker not executable: %s" % exc
    except subprocess.TimeoutExpired as exc:
        out = exc.stdout if isinstance(exc.stdout, str) else ""
        return 124, out, "docker %s timed out after %s s" % (args[0], timeout)
    return proc.returncode, proc.stdout, proc.stderr


def safe_docker_stream(args, environ=None, timeout=7200, allow_pull=False, out=None):
    """Run `docker <args>` like safe_docker (same allowlist, checked BEFORE a process is spawned) but show its
    output while it runs: stdout and stderr are merged and written to `out` (default sys.stdout) line by line.
    Returns the exit code: 127 when docker is not found, 126 when it is not executable, 124 after `timeout`
    seconds (the docker CLI then gets SIGTERM, never SIGKILL; a `docker pull` that was asked to stop leaves
    the daemon to finish or drop the download)."""
    _docker_check(args, allow_pull)
    out = out if out is not None else sys.stdout
    env = dict(os.environ if environ is None else environ)
    try:
        proc = subprocess.Popen(["docker"] + list(args), env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, close_fds=True)
    except FileNotFoundError:
        out.write("docker not found\n")
        return 127
    except PermissionError as exc:
        out.write("docker not executable: %s\n" % exc)
        return 126
    timed_out = []

    def _stop():
        timed_out.append(True)
        try:
            proc.terminate()
        except OSError:
            pass

    timer = threading.Timer(timeout, _stop)
    timer.daemon = True
    timer.start()
    try:
        for raw in iter(proc.stdout.readline, b""):
            out.write(raw.decode("utf-8", "replace"))
            try:
                out.flush()
            except (AttributeError, ValueError):
                pass
        rc = proc.wait()
    finally:
        timer.cancel()
        proc.stdout.close()
    if timed_out:
        out.write("docker %s timed out after %s s and was asked to stop\n" % (args[0], timeout))
        return 124
    return rc


# ----------------------------------------------------------------------------------------------- mini CLI
def _table(headers, rows):
    widths = [len(h) for h in headers]
    for row in rows:
        for i, cell in enumerate(row):
            widths[i] = max(widths[i], len(cell))
    lines = ["  ".join(h.ljust(widths[i]) for i, h in enumerate(headers)).rstrip()]
    for row in rows:
        lines.append("  ".join(c.ljust(widths[i]) for i, c in enumerate(row)).rstrip())
    return lines


def _show(cfg):
    out = ["config:  %s" % cfg.path,
           "layout:  %s (concurrent=%s, enabled=%s)" % (cfg.layout, "yes" if cfg.concurrent else "no",
                                                         " ".join(cfg.enabled) or "-"),
           "         %s" % cfg.description,
           "chips:   %s" % " ".join(str(c) for c in cfg.chips()),
           ""]
    rows = []
    for m in cfg.models.values():
        try:
            t = cfg.target(m.name)
        except ConfigError as exc:
            rows.append([m.name, m.serve_profile, "?", "?", str(exc), "", ""])
            continue
        rows.append([m.name, t.profile, str(t.chip), str(t.port), t.container, t.url, t.lock])
    out.extend(_table(["MODEL", "PROFILE", "CHIP", "PORT", "CONTAINER", "URL", "LOCK"], rows))
    out.append("")
    out.append("host:")
    for key in HOST_DEFAULTS:
        out.append("  %s = %s" % (key, cfg.host[key]))
    return out


def _usage_error(msg):
    sys.stderr.write("%s %s\n" % (PREFIX, msg))
    sys.stderr.write("usage: ttaw_config.py check|show [--layout L] [--config F] [--set K=V]... (-h for help)\n")
    return 2


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv:
        return _usage_error("a verb is required (check or show)")
    if argv[0] in ("-h", "--help"):
        sys.stdout.write(__doc__)
        return 0
    verb, rest = argv[0], argv[1:]
    if verb not in ("check", "show"):
        return _usage_error("unknown verb '%s'" % verb)
    layout = config = None
    sets = []
    i = 0
    while i < len(rest):
        arg = rest[i]
        if arg in ("-h", "--help"):
            sys.stdout.write(__doc__)
            return 0
        if arg.startswith("--") and "=" in arg:
            arg, inline = arg.split("=", 1)
            rest = rest[:i] + [arg, inline] + rest[i + 1:]
        if arg in ("--layout", "--config", "--set"):
            if i + 1 >= len(rest):
                return _usage_error("%s needs a value" % arg)
            value = rest[i + 1]
            if arg == "--layout":
                layout = value
            elif arg == "--config":
                config = value
            else:
                sets.append(value)
            i += 2
            continue
        return _usage_error("unknown option '%s'" % arg)
    try:
        cfg = load(config, layout, sets)
        if verb == "show":
            for line in _show(cfg):
                print(line)
            problems = cfg.problems()
            checked = [cfg.layout]
        else:
            explicit = layout or os.environ.get("AUTOWARE_TT_LAYOUT")
            checked = [cfg.layout] if explicit else list(cfg.layout_names)
            problems = []
            for name in checked:
                for p in load(config, name, sets).problems():
                    if p not in problems:
                        problems.append(p)
    except ConfigError as exc:
        sys.stderr.write("%s ERROR: %s\n" % (PREFIX, exc))
        return 2
    if problems:
        for p in problems:
            sys.stderr.write("%s PROBLEM: %s\n" % (PREFIX, p))
        sys.stderr.write("%s %d problem(s) in %s\n" % (PREFIX, len(problems), cfg.path))
        return 2
    print("%s config OK: %s layout=%s models=%d chips=%s"
          % (PREFIX, cfg.path, ",".join(checked), len(cfg.models), " ".join(str(c) for c in cfg.chips())))
    return 0


if __name__ == "__main__":
    sys.exit(main())
