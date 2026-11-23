#!/usr/bin/env python3
"""ttaw_cache.py - is this machine warm? Everything that can be decided WITHOUT a chip, plus the record a
real warm boot leaves behind and the list of prefetch steps.

Library for bin/autoware-tt (stdlib only, Python 3.8+). It never opens a device, never starts or stops a
server and never calls tt-model (except the weights helper below), the device tools or the ttserve script.
Docker is used only through ttaw_config.safe_docker and safe_docker_stream (the same allowlist: read-only verbs,
plus `pull` for the explicit --autoware prefetch step, whose output is streamed while it runs).
The cli lane renders the dicts returned here; nothing in this module prints a table.

Library
  scan_jit(model_dir, cold_bytes=65536)             size and file census of <cache_root>/<package>
  read_installed(cache_root) / read_pulled(cache_root, repo)
  verify_weights(model, pulled, hf_hub, hash_files=True)
  check_model(cfg, name, ...)                       image + pulled manifest + weights + JIT cache + verdict
  read_record / update_record / adopt               warm records under cfg.stamp_dir()
  stamp_dir_problem(cfg, stamp_dir=None, probe=True) None, or why the warm-record directory cannot be written
  prefetch_steps(cfg, names, ...) / run_step(step, environ, out)

VERDICT of check_model (first match wins; mtime is NEVER a signal, warm boots rewrite mtimes)
  COLD        the whole model directory <cache_root>/<package> holds fewer than [host] cold_cache_bytes
              (65536) apparent bytes, measured like `du -sb` (the rule ttserve uses to call a boot COLD).
  UNRECORDED  a JIT cache is present but no warm record exists (nobody measured a boot of this image on it).
  STALE       the record belongs to another image id, another package revision or another weights revision,
              or the cache SHRANK (fewer files or fewer bytes than recorded: files were lost). A different
              set_hash with at least as many files and bytes is growth and is only noted.
  PARTIAL     some warm_profile is missing from the record. The JIT cache is per package, not per profile:
              CenterPoint tiny after base hits only 66 of 153 kernels, so every warm profile must be booted
              once.
  WARM        a record exists for the same image, revision and weights, its files and bytes are not larger
              than the cache today, and every warm profile is recorded.
  `ok` is True only for WARM with no FAIL-level problem. Problems (FAIL level): the image is missing or is
  not the pinned tag, the pulled manifest is missing, unreadable or at another revision, the weights are
  missing, incomplete, corrupt or at another revision, *.tmp / *.partial files sit in the JIT cache.

Warm record <stamp_dir>/<package>.json (schema 1, written atomically, never inside the repo):
  {"schema":1, "package", "source":"warm|adopted", "written_utc", "image_id", "image_tag", "revision",
   "weights_revision", "chip", "profiles":{"<profile>":{"ready_s","boot_kind":"COLD|WARM|ADOPTED",
   "jit_bytes_start","jit_bytes_ready"}}, "jit":{"bytes","files","kernel_dirs","elf","set_hash"}}
  An ADOPTED profile was not measured: ready_s and jit_bytes_start are null. Adopting records the current
  cache as warm on the owner's word (the cache is not proof); a profile already recorded by a real boot is
  kept as it is.

Command line (a debugging aid that prints JSON, nothing else)
  python3 -B -I scripts/tt/ttaw_cache.py scan DIR
  python3 -B -I scripts/tt/ttaw_cache.py check [MODEL...] [--layout L] [--config F] [--no-docker] [--no-hash]
  python3 -B -I scripts/tt/ttaw_cache.py steps [MODEL...] [--layout L] [--config F] [--autoware] [--force-pull]
                                                [--no-images] [--no-weights]
  Exit codes: 0 ok (check: 1 when a model is not WARM or has a problem), 2 usage or config error.
"""
import fnmatch
import hashlib
import json
import os
import re
import shlex
import stat
import subprocess
import sys
import tempfile
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ttaw_config  # noqa: E402
from ttaw_config import ConfigError, GuardError, safe_docker, safe_docker_stream  # noqa: E402

PREFIX = "autoware-tt:"

VERDICTS = ("COLD", "UNRECORDED", "STALE", "PARTIAL", "WARM")
BOOT_KINDS = ("COLD", "WARM", "ADOPTED")
RECORD_SOURCES = ("warm", "adopted")
RECORD_SCHEMA = 1
# ttserve state phases that mean a holder or a container may still be alive
LIVE_PHASES = ("waiting_lock", "preflight", "spawned", "serving", "ready", "stopping", "boot_timeout")

HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
HEX40_RE = re.compile(r"^[0-9a-f]{40}$")
HELPER_ELIDED = "<WEIGHTS_HELPER>"
_HASH_CHUNK = 4 * 1024 * 1024
_TMP_LIST_MAX = 200
_STEP_SCRIPTS = ("install_tt_tooling.sh", "build_derived_image.sh")
_PYTHON_RE = re.compile(r"^python[0-9.]*$")


class CacheError(Exception):
    """A cache, record or manifest operation cannot be done (unreadable file, refused write, unsafe state)."""


# ----------------------------------------------------------------------------------------------- helpers
def _env(cfg, environ):
    return environ if environ is not None else cfg.environ


def _as_model(cfg, name):
    """Model from a Model, a model name, an alias, a package or 'model:profile'."""
    if isinstance(name, str) and ":" in name and name not in cfg.models:
        name = name.split(":", 1)[0]
    return cfg.find(name)


def _utc(now=None):
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(time.time() if now is None else now))


def _read_json(path):
    """Parsed JSON file; None when the file does not exist; CacheError when it exists but is unusable."""
    try:
        with open(path, "r", encoding="utf-8") as fh:
            return json.load(fh)
    except FileNotFoundError:
        return None
    except (OSError, ValueError) as exc:
        raise CacheError("cannot read %s: %s" % (path, exc))


def _repo_dir_name(repo):
    return repo.replace("/", "__")


def _pulled_path(cache_root, repo):
    return os.path.join(cache_root, "pulled", _repo_dir_name(repo), "tt_kernel_manifest.json")


def _hub_repo_dir(hf_hub, repo_id):
    return os.path.join(hf_hub, "models--" + repo_id.replace("/", "--"))


def _model_dir(cfg, model, cache_root=None):
    return os.path.join(cache_root or cfg.cache_root(), model.package)


def _inside(path, root):
    path = os.path.realpath(path)
    root = os.path.realpath(root)
    return path == root or path.startswith(root + os.sep)


def _refuse_inside_repo(path):
    if _inside(path, ttaw_config.repo_root()):
        raise CacheError("refusing to write inside the repository: %s (records live under $TTAW_HOME)" % path)


# ----------------------------------------------------------------------------------------------- scan_jit
def scan_jit(model_dir, cold_bytes=65536):
    """Census of the model directory <cache_root>/<package> and its JIT cache <model_dir>/cache.

    bytes        apparent size of everything under model_dir, root included, hard links counted once:
                 `du -sb model_dir` (every file, directory and symlink by lstat)
    cache_bytes  the same for <model_dir>/cache
    files        regular files under cache/
    kernel_dirs  directories two levels below cache/tt-metal-cache*/kernels (kernels/<name>/<hash>)
    elf          *.elf files under cache/
    pch          pch/<hash>/pch.h.gch files under cache/
    tmp_files    relative paths of *.tmp and *.partial files under cache/ (at most 200)
    set_hash     'sha256:' over the lines '<relpath under cache/> <size>' of every regular file, sorted bytewise;
                 equals `cd cache && find . -type f -printf '%P %s\\n' | LC_ALL=C sort | sha256sum`
    exists       model_dir is a directory; errors: entries that could not be read.
    cold_bytes is accepted for symmetry with the verdict rule; the census itself does not depend on it."""
    res = {"bytes": 0, "cache_bytes": 0, "files": 0, "kernel_dirs": 0, "elf": 0, "pch": 0, "tmp_files": [],
           "set_hash": None, "exists": False, "errors": 0}
    lines = []
    try:
        top_st = os.lstat(model_dir)
    except OSError:
        top_st = None
    if top_st is not None and stat.S_ISDIR(top_st.st_mode):
        res["exists"] = True
        seen_all = set()
        seen_cache = set()

        def add(st, in_cache):
            if st.st_nlink > 1 and not stat.S_ISDIR(st.st_mode):
                key = (st.st_dev, st.st_ino)
                if key not in seen_all:
                    seen_all.add(key)
                    res["bytes"] += st.st_size
                if in_cache and key not in seen_cache:
                    seen_cache.add(key)
                    res["cache_bytes"] += st.st_size
                return
            res["bytes"] += st.st_size
            if in_cache:
                res["cache_bytes"] += st.st_size

        def onerror(_exc):
            res["errors"] += 1

        add(top_st, False)
        for dirpath, dirnames, filenames in os.walk(model_dir, onerror=onerror, followlinks=False):
            rel = os.path.relpath(dirpath, model_dir)
            parts = [] if rel == "." else rel.split(os.sep)
            for name in dirnames:
                eparts = parts + [name]
                in_cache = eparts[0] == "cache"
                try:
                    st = os.lstat(os.path.join(dirpath, name))
                except OSError:
                    res["errors"] += 1
                    continue
                add(st, in_cache)
                if in_cache and stat.S_ISDIR(st.st_mode):
                    crel = eparts[1:]
                    if len(crel) == 4 and crel[0].startswith("tt-metal-cache") and crel[1] == "kernels":
                        res["kernel_dirs"] += 1
            for name in filenames:
                eparts = parts + [name]
                in_cache = eparts[0] == "cache"
                try:
                    st = os.lstat(os.path.join(dirpath, name))
                except OSError:
                    res["errors"] += 1
                    continue
                add(st, in_cache)
                if not in_cache:
                    continue
                crel = eparts[1:]
                if stat.S_ISREG(st.st_mode):
                    res["files"] += 1
                    lines.append(os.fsencode("/".join(crel)) + b" " + str(st.st_size).encode("ascii"))
                    if name.endswith(".elf"):
                        res["elf"] += 1
                    if name == "pch.h.gch" and len(crel) >= 3 and crel[-3] == "pch":
                        res["pch"] += 1
                if (name.endswith(".tmp") or name.endswith(".partial")) and len(res["tmp_files"]) < _TMP_LIST_MAX:
                    res["tmp_files"].append("/".join(crel))
    digest = hashlib.sha256()
    for line in sorted(lines):
        digest.update(line + b"\n")
    res["set_hash"] = "sha256:" + digest.hexdigest()
    res["tmp_files"].sort()
    return res


# ----------------------------------------------------------------------------------------------- manifests
def read_installed(cache_root):
    """<cache_root>/installed.json as a dict keyed by repo ('changh95/<package>'); each entry holds revision,
    image, image_loaded_id, profiles, manifest. {} when the file does not exist; CacheError when unreadable."""
    data = _read_json(os.path.join(cache_root, "installed.json"))
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise CacheError("%s: expected a JSON object" % os.path.join(cache_root, "installed.json"))
    return data


def _norm_weights(blk):
    if not isinstance(blk, dict) or not blk.get("repo_id"):
        return None

    def listed(value):
        if value is None:
            return None
        if isinstance(value, str):
            return [value]
        return [str(v) for v in value]

    return {"repo_id": blk.get("repo_id"), "revision": blk.get("revision"),
            "allow_patterns": listed(blk.get("allow_patterns")),
            "ignore_patterns": listed(blk.get("ignore_patterns")),
            "repo_type": blk.get("repo_type") or "model"}


def read_pulled(cache_root, repo):
    """The pulled package manifest <cache_root>/pulled/<repo with '/' -> '__'>/tt_kernel_manifest.json, reduced
    to what this module needs: {path, name, weights{repo_id, revision, allow_patterns, ignore_patterns},
    auxiliary_weights[...], image_tag, image_digest}. None when the file does not exist; CacheError when it
    is unreadable. `repo` is 'changh95/<package>' (a Model is accepted)."""
    if hasattr(repo, "repo"):
        repo = repo.repo
    path = _pulled_path(cache_root, repo)
    data = _read_json(path)
    if data is None:
        return None
    if not isinstance(data, dict):
        raise CacheError("%s: expected a JSON object" % path)
    container = data.get("container") if isinstance(data.get("container"), dict) else {}
    image = container.get("image") if isinstance(container.get("image"), dict) else {}
    aux = []
    for blk in data.get("auxiliary_weights") or []:
        norm = _norm_weights(blk)
        if norm:
            aux.append(norm)
    return {"path": path, "name": data.get("name"), "weights": _norm_weights(data.get("weights")),
            "auxiliary_weights": aux, "image_tag": image.get("tag"), "image_digest": image.get("digest")}


# ----------------------------------------------------------------------------------------------- weights
def _sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            chunk = fh.read(_HASH_CHUNK)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _git_blob_sha1(path, size):
    h = hashlib.sha1()
    h.update(("blob %d\0" % size).encode("ascii"))
    with open(path, "rb") as fh:
        while True:
            chunk = fh.read(_HASH_CHUNK)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


_WEIGHT_SEVERITY = ("missing", "wrong-revision", "incomplete", "corrupt", "unknown")


def _verify_ref(ref, want_repo, want_rev, hf_hub, hash_files, res):
    """Check one weights reference; returns its status and appends to res['bad'], res['files'], res['bytes'].
    want_repo / want_rev are the ini pins for the primary reference (None for auxiliaries)."""
    repo_id = ref.get("repo_id")
    mrev = ref.get("revision")
    tag = "%s@%s" % (repo_id, (mrev or "unpinned")[:8])
    if want_repo and repo_id != want_repo:
        res["bad"].append("%s: the manifest names weights repo %s but the ini pins %s" % (tag, repo_id, want_repo))
        return "wrong-revision"
    if want_rev and mrev != want_rev:
        res["bad"].append("%s: the manifest pins revision %s but the ini pins %s" % (tag, mrev, want_rev))
        return "wrong-revision"
    rev = want_rev or mrev
    if not rev:
        res["bad"].append("%s: the manifest pins no weights revision, nothing to verify against" % tag)
        return "unknown"
    repo_dir = _hub_repo_dir(hf_hub, repo_id)
    snap = os.path.join(repo_dir, "snapshots", rev)
    res["snapshot"] = snap
    if not os.path.isdir(snap):
        others = []
        try:
            others = sorted(os.listdir(os.path.join(repo_dir, "snapshots")))
        except OSError:
            pass
        if others:
            res["bad"].append("%s: no snapshot %s in %s (found: %s)" % (tag, rev[:8], repo_dir, " ".join(o[:8] for o in others)))
            return "wrong-revision"
        res["bad"].append("%s: no snapshot in %s" % (tag, repo_dir))
        return "missing"

    found = []
    for dirpath, _dirs, filenames in os.walk(snap, followlinks=False):
        for name in filenames:
            full = os.path.join(dirpath, name)
            found.append((os.path.relpath(full, snap).replace(os.sep, "/"), full))
    found.sort()
    allow = ref.get("allow_patterns")
    ignore = ref.get("ignore_patterns") or []
    status = []
    if allow:
        for pat in allow:
            if not any(fnmatch.fnmatchcase(rel, pat) for rel, _ in found):
                res["bad"].append("%s: allow pattern '%s' matches no file in the snapshot" % (tag, pat))
                status.append("incomplete")
    matched = []
    for rel, full in found:
        if allow and not any(fnmatch.fnmatchcase(rel, pat) for pat in allow):
            continue
        if any(fnmatch.fnmatchcase(rel, pat) for pat in ignore):
            continue
        matched.append((rel, full))

    partial = []
    for dirpath, _dirs, filenames in os.walk(os.path.join(repo_dir, "blobs"), followlinks=False):
        for name in filenames:
            if name.endswith(".incomplete"):
                partial.append(name)
    if partial:
        res["bad"].append("%s: unfinished download in blobs/ (%s)" % (tag, " ".join(sorted(partial)[:3])))
        status.append("incomplete")

    done = {}
    for rel, full in matched:
        res["files"] += 1
        try:
            st = os.stat(full)
        except OSError:
            res["bad"].append("%s: %s is a dangling link (blob missing)" % (tag, rel))
            status.append("incomplete")
            continue
        res["bytes"] += st.st_size
        if not hash_files:
            continue
        blob = os.path.basename(os.readlink(full)) if os.path.islink(full) else None
        try:
            if blob and HEX64_RE.match(blob):
                key = ("sha256", blob)
                if key not in done:
                    done[key] = _sha256_file(full)
                if done[key] != blob:
                    res["bad"].append("%s: %s content sha256 %s differs from blob name %s" % (tag, rel, done[key][:12], blob[:12]))
                    status.append("corrupt")
            elif blob and HEX40_RE.match(blob):
                key = ("sha1", blob)
                if key not in done:
                    done[key] = _git_blob_sha1(full, st.st_size)
                if done[key] != blob:
                    res["bad"].append("%s: %s git blob sha1 %s differs from blob name %s" % (tag, rel, done[key][:12], blob[:12]))
                    status.append("corrupt")
            else:
                res["bad"].append("%s: %s has no verifiable blob name (%s)" % (tag, rel, blob or "not a symlink"))
                status.append("unknown")
        except OSError as exc:
            res["bad"].append("%s: %s cannot be read: %s" % (tag, rel, exc))
            status.append("incomplete")
    for sev in _WEIGHT_SEVERITY:
        if sev in status:
            return sev
    return "ok"


def verify_weights(model, pulled, hf_hub, hash_files=True):
    """Offline check of the pinned weights in the Hugging Face hub cache.

    pulled is read_pulled()'s dict (or a raw manifest dict with the same 'weights' block). The snapshot
    <hf_hub>/models--<org>--<repo>/snapshots/<weights_revision> must exist and equal the manifest revision,
    every allow_patterns entry must match at least one file, blobs/ must hold no *.incomplete file and every
    matched file must hash to its blob name (a 64-hex name is sha256(content), a 40-hex name is the git blob
    sha1). Returns {status, files, bad[list], bytes, hashed, snapshot, repo_id, revision} with status ok |
    missing | incomplete | corrupt | wrong-revision | unknown | skipped. 'skipped' means nothing could be
    checked (no manifest); 'unknown' means a file has no blob name that can be verified. hash_files=False
    skips the hashing (status ok then means present, not verified; 'hashed' says which)."""
    res = {"status": "skipped", "files": 0, "bad": [], "bytes": 0, "hashed": bool(hash_files),
           "snapshot": None, "repo_id": None, "revision": None}
    primary = pulled.get("weights") if isinstance(pulled, dict) else None
    if not primary:
        res["bad"].append("no weights block in the pulled manifest, nothing to verify")
        return res
    res["repo_id"] = primary.get("repo_id")
    res["revision"] = primary.get("revision")
    want_repo = getattr(model, "weights_repo", None) or None
    want_rev = getattr(model, "weights_revision", None) or None
    refs = [(primary, want_repo, want_rev)]
    for aux in pulled.get("auxiliary_weights") or []:
        refs.append((aux, None, None))
    statuses = []
    for ref, repo, rev in refs:
        statuses.append(_verify_ref(ref, repo, rev, hf_hub, hash_files, res))
    for sev in _WEIGHT_SEVERITY:
        if sev in statuses:
            res["status"] = sev
            return res
    res["status"] = "ok"
    return res


# ----------------------------------------------------------------------------------------------- image
def _image_info(cfg, model, entry, environ, docker):
    """{status ok|missing|mismatch|skipped, tag, id, expected_tag, source docker|installed.json|None, error}.
    tag is the image tag tt-model pulled (installed.json), expected_tag the ini pin."""
    expected = model.image
    inst_tag = entry.get("image") if isinstance(entry, dict) else None
    inst_id = entry.get("image_loaded_id") if isinstance(entry, dict) else None
    info = {"status": "skipped", "tag": inst_tag or expected, "id": None, "expected_tag": expected,
            "source": None, "error": ""}
    mismatch = bool(inst_tag) and inst_tag != expected
    if docker:
        rc, out, err = safe_docker(["image", "inspect", "--format", "{{.Id}}", expected], environ=environ)
        text = (out or "").strip().splitlines()
        if rc == 0 and text:
            info["id"] = text[0].strip()
            info["source"] = "docker"
            info["status"] = "mismatch" if mismatch else "ok"
            if mismatch:
                info["error"] = "tt-model pulled %s but the ini pins %s" % (inst_tag, expected)
            return info
        low = (err or "").lower()
        if rc == 1 and ("no such image" in low or "no such object" in low):
            info["status"] = "mismatch" if mismatch else "missing"
            info["error"] = ("tt-model pulled %s but the ini pins %s" % (inst_tag, expected)) if mismatch \
                else "image %s is not loaded in Docker" % expected
            return info
        info["error"] = "docker image inspect failed (rc %d): %s" % (rc, (err or "").strip()[:200])
        if inst_id:
            info["id"] = inst_id
            info["source"] = "installed.json"
        return info   # status stays 'skipped': the daemon could not be asked
    if inst_id and entry is not None:
        info["id"] = inst_id
        info["source"] = "installed.json"
        info["status"] = "mismatch" if mismatch else "ok"
        if mismatch:
            info["error"] = "tt-model pulled %s but the ini pins %s" % (inst_tag, expected)
    return info


# ----------------------------------------------------------------------------------------------- records
def _record_path(cfg, package, stamp_dir=None):
    return os.path.join(stamp_dir or cfg.stamp_dir(), "%s.json" % package)


def read_record(cfg, package, stamp_dir=None):
    """The warm record of a package (a Model or its package name), or None when there is none.
    CacheError when the file exists but is unusable."""
    if hasattr(package, "package"):
        package = package.package
    path = _record_path(cfg, package, stamp_dir)
    data = _read_json(path)
    if data is None:
        return None
    if not isinstance(data, dict) or data.get("schema") != RECORD_SCHEMA or not isinstance(data.get("profiles"), dict):
        raise CacheError("%s: not a schema %d warm record" % (path, RECORD_SCHEMA))
    return data


def _write_json_atomic(path, data):
    d = os.path.dirname(path)
    try:
        os.makedirs(d, exist_ok=True)
        fd, tmp = tempfile.mkstemp(prefix=".%s." % os.path.basename(path), suffix=".tmp", dir=d)
    except OSError as exc:
        raise CacheError("cannot write the warm record %s: %s (the record directory must be writable by this user; "
                         "set TTAW_STAMP_DIR to another directory or fix the permissions of %s)"
                         % (path, exc.strerror or exc, d))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(data, fh, indent=2)
            fh.write("\n")
            fh.flush()
            os.fsync(fh.fileno())
        os.chmod(tmp, 0o644)
        os.replace(tmp, path)
    except BaseException as exc:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        if isinstance(exc, OSError):
            raise CacheError("cannot write the warm record %s: %s" % (path, exc.strerror or exc))
        raise


def stamp_dir_problem(cfg, stamp_dir=None, probe=True):
    """None when warm records can be written to the stamp directory (default cfg.stamp_dir()), else one line saying
    why not. Call it BEFORE a boot whose measurement would be lost, and before any write.

    probe=True (a real run) creates the directory if it is missing and writes and removes one throw-away file in
    it, the only test that is right for ACLs and read-only mounts. probe=False (a --dry-run) writes nothing: it
    walks up to the nearest directory that exists and asks os.access for write and search permission there."""
    sdir = stamp_dir or cfg.stamp_dir()
    if _inside(sdir, ttaw_config.repo_root()):
        return "the record directory %s is inside the repository (records live under $TTAW_HOME)" % sdir
    hint = ("; set TTAW_STAMP_DIR to a directory this user can write, or fix the permissions of %s" % sdir)
    if not probe:
        d = os.path.abspath(sdir)
        while not os.path.exists(d) and os.path.dirname(d) != d:
            d = os.path.dirname(d)
        if not os.path.isdir(d):
            return "%s is not a directory%s" % (d, hint)
        if not os.access(d, os.W_OK | os.X_OK):
            return "%s is not writable by this user%s" % (d, hint)
        return None
    try:
        os.makedirs(sdir, exist_ok=True)
        fd, tmp = tempfile.mkstemp(prefix=".probe.", suffix=".tmp", dir=sdir)
    except OSError as exc:
        return "cannot write to %s: %s%s" % (sdir, exc.strerror or exc, hint)
    os.close(fd)
    try:
        os.unlink(tmp)
    except OSError:
        pass
    return None


def _jit_summary(scan):
    return {"bytes": scan["bytes"], "files": scan["files"], "kernel_dirs": scan["kernel_dirs"],
            "elf": scan["elf"], "set_hash": scan["set_hash"]}


def _write_record(cfg, model, updates, source, chip, image_id, stamp_dir, cache_root, now, keep_existing):
    """Merge `updates` ({profile: entry}) into the package record (or start a new one) and write it."""
    sdir = stamp_dir or cfg.stamp_dir()
    _refuse_inside_repo(sdir)
    try:
        existing = read_record(cfg, model.package, sdir)
    except CacheError:
        existing = None   # an unreadable record is replaced, not extended
    compatible = (existing is not None and existing.get("image_id") == image_id
                  and existing.get("revision") == model.revision
                  and existing.get("weights_revision") == model.weights_revision)
    profiles = dict(existing["profiles"]) if compatible else {}
    for prof, entry in updates.items():
        if keep_existing and prof in profiles:
            continue
        profiles[prof] = entry
    new_source = source
    if compatible and existing.get("source") == "warm" and source == "adopted":
        new_source = "warm"
    scan = scan_jit(_model_dir(cfg, model, cache_root), cfg.host["cold_cache_bytes"])
    record = {
        "schema": RECORD_SCHEMA,
        "package": model.package,
        "source": new_source,
        "written_utc": _utc(now),
        "image_id": image_id,
        "image_tag": model.image,
        "revision": model.revision,
        "weights_revision": model.weights_revision,
        "chip": int(chip),
        "profiles": profiles,
        "jit": _jit_summary(scan),
    }
    _write_json_atomic(_record_path(cfg, model.package, sdir), record)
    return record


def update_record(cfg, name, profile, ready_s, boot_kind, jit_bytes_start, jit_bytes_ready, source, chip,
                  environ=None, docker=True, stamp_dir=None, cache_root=None, now=None, image_id=None):
    """Record one measured boot of (model, profile) and return the record.

    Merges the profile into the existing record only when image id, package revision and weights revision are
    unchanged, otherwise starts a new record. Always refreshes the jit summary from the cache as it is now.
    boot_kind follows ttserve: COLD when jit_bytes_start < cold_cache_bytes, else WARM (ADOPTED for adopt()).
    The image id is taken from Docker (docker=True) or installed.json unless image_id is given. Writes only
    under stamp_dir (default cfg.stamp_dir()) and never inside the repository."""
    model = _as_model(cfg, name)
    if profile not in model.profiles:
        raise CacheError("model %s has no profile '%s' (profiles: %s)" % (model.name, profile, " ".join(model.profiles)))
    if boot_kind not in BOOT_KINDS:
        raise CacheError("boot_kind must be one of %s, got '%s'" % ("|".join(BOOT_KINDS), boot_kind))
    if source not in RECORD_SOURCES:
        raise CacheError("source must be one of %s, got '%s'" % ("|".join(RECORD_SOURCES), source))
    env = _env(cfg, environ)
    root = cache_root or cfg.cache_root()
    if image_id is None:
        try:
            entry = read_installed(root).get(model.repo)
        except CacheError:
            entry = None
        image_id = _image_info(cfg, model, entry, env, docker)["id"]
    entry = {
        "ready_s": None if ready_s is None else round(float(ready_s), 1),
        "boot_kind": boot_kind,
        "jit_bytes_start": None if jit_bytes_start is None else int(jit_bytes_start),
        "jit_bytes_ready": None if jit_bytes_ready is None else int(jit_bytes_ready),
    }
    return _write_record(cfg, model, {profile: entry}, source, chip, image_id, stamp_dir, root, now, False)


def _require_real_docker(cfg, environ=None):
    """CacheError when `docker` on PATH is positively the podman shim (or otherwise not a Docker engine).

    The shim answers `docker ps` with rc 0 and an empty list while the real rootless Docker may have a
    tt-model container running, so an answer from it proves nothing. Detection (one read-only
    `docker version`, the same query ttserve.sh pre-flight uses): the word podman in the output, or the
    template error the shim gives for `.Server` (podman has no server). Anything else is accepted; a
    stub or a real engine prints a version."""
    rc, out, err = safe_docker(["version", "--format", "{{.Server.Version}}|{{.Server.Platform.Name}}"],
                               environ=_env(cfg, environ))
    text = ("%s\n%s" % (out or "", err or "")).lower()
    if "podman" in text or "evaluate field server" in text or "define.version" in text:
        raise CacheError("`docker` on PATH is the podman shim, not a Docker engine, so it cannot tell whether a "
                         "server is running; source scripts/env.sh (real rootless Docker first on PATH) and retry")


def running_containers(cfg, package, environ=None):
    """Names of running containers tt-model-<package>-* (one read-only `docker ps`). CacheError when Docker
    cannot be asked or `docker` is the podman shim (which always answers with an empty list)."""
    pkg = package.package if hasattr(package, "package") else package
    rc, out, err = safe_docker(["ps", "--format", "{{.Names}}"], environ=_env(cfg, environ))
    if rc != 0:
        raise CacheError("cannot list running containers (docker rc %d: %s)" % (rc, (err or "").strip()[:200]))
    _require_real_docker(cfg, environ)
    prefix = "tt-model-%s-" % pkg
    return [n for n in out.split() if n.startswith(prefix)]


def _live_state_files(cfg, model):
    """Containers of this package whose ttserve state file says a holder may be alive (phase in LIVE_PHASES)."""
    live = []
    for prof in model.profiles:
        container = "tt-model-%s-%s" % (model.package, prof)
        path = os.path.join(cfg.ttaw_home, "run", "ttserve", container + ".state")
        try:
            with open(path, "r", encoding="utf-8", errors="replace") as fh:
                for line in fh:
                    if line.startswith("phase="):
                        if line.strip().split("=", 1)[1] in LIVE_PHASES:
                            live.append(container)
                        break
        except OSError:
            continue
    return live


def adopt(cfg, name, environ=None, docker=True, stamp_dir=None, cache_root=None, now=None, chip=None):
    """Record the CURRENT JIT cache of a model as warm for every warm_profile (boot_kind ADOPTED, source
    adopted) without booting anything, and return the record.

    For a cache that is known to be warm from earlier sessions, so `warm` need not repeat the 1 to 2 minute
    boots. Refused with CacheError when: a container tt-model-<package>-* is running or a ttserve state file
    of that package is in a live phase (a live server writes that cache; both are always consulted, Docker
    only when docker=True, and the podman shim is refused); the image or the pulled
    manifest is missing or is not the pinned one; the cache is COLD; *.tmp files are present. A profile that
    a real boot already recorded is kept."""
    model = _as_model(cfg, name)
    env = _env(cfg, environ)
    root = cache_root or cfg.cache_root()
    # Union of both sources, never one instead of the other: Docker may be the wrong daemon or unreachable
    # in a way that looks empty, and a state file may be stale; either alone can fail open.
    live = []
    if docker:
        live.extend(running_containers(cfg, model, env))
    for container in _live_state_files(cfg, model):
        if container not in live:
            live.append(container)
    if live:
        raise CacheError("a server that uses the %s cache is running (%s); stop it first, then adopt "
                         "(a container or ttserve state file in a live phase; for a stale state file see "
                         "`scripts/tt/ttserve.sh status`)" % (model.package, " ".join(live)))
    parts = _gather(cfg, model, env, docker, False, root, None)
    if parts["pulled"]["status"] != "ok":
        raise CacheError("cannot adopt %s: pulled manifest %s (%s)" % (model.name, parts["pulled"]["status"],
                                                                      parts["pulled"].get("error") or "see cache-check"))
    if parts["image"]["status"] in ("missing", "mismatch"):
        raise CacheError("cannot adopt %s: image %s (%s)" % (model.name, parts["image"]["status"], parts["image"]["error"]))
    if not parts["image"]["id"]:
        raise CacheError("cannot adopt %s: the image id is unknown (Docker unreachable and no installed.json id)" % model.name)
    jit = parts["jit"]
    if jit["bytes"] < cfg.host["cold_cache_bytes"]:
        raise CacheError("cannot adopt %s: the JIT cache holds %d bytes (< %d), the verdict would be COLD"
                         % (model.name, jit["bytes"], cfg.host["cold_cache_bytes"]))
    if jit["tmp_files"]:
        raise CacheError("cannot adopt %s: unfinished files in the JIT cache (%s)" % (model.name, " ".join(jit["tmp_files"][:3])))
    if chip is None:
        chip = cfg.rows[model.name][0] if model.name in cfg.rows else 0
    entries = {}
    for prof in model.warm_profiles:
        entries[prof] = {"ready_s": None, "boot_kind": "ADOPTED", "jit_bytes_start": None,
                         "jit_bytes_ready": jit["bytes"]}
    return _write_record(cfg, model, entries, "adopted", chip, parts["image"]["id"], stamp_dir, root, now, True)


# ----------------------------------------------------------------------------------------------- check_model
def _gather(cfg, model, env, docker, hash_weights, cache_root, hf_hub, check_weights=True):
    """The image, pulled, weights and jit parts of check_model."""
    root = cache_root or cfg.cache_root()
    hub = hf_hub or cfg.hf_hub()
    installed_err = ""
    try:
        installed = read_installed(root)
    except CacheError as exc:
        installed, installed_err = {}, str(exc)
    entry = installed.get(model.repo)

    pulled = {"status": "missing", "revision": None, "expected": model.revision,
              "manifest": _pulled_path(root, model.repo), "error": ""}
    manifest = None
    if installed_err:
        pulled["status"] = "unreadable"
        pulled["error"] = installed_err
    else:
        try:
            manifest = read_pulled(root, model.repo)
        except CacheError as exc:
            pulled["status"] = "unreadable"
            pulled["error"] = str(exc)
        else:
            if entry is None or manifest is None:
                pulled["error"] = "package %s is not pulled (no %s)" % (
                    model.repo, "installed.json entry" if entry is None else "manifest file")
            else:
                pulled["revision"] = entry.get("revision")
                if pulled["revision"] != model.revision:
                    pulled["status"] = "mismatch"
                    pulled["error"] = "pulled revision %s, the ini pins %s" % (pulled["revision"], model.revision)
                else:
                    pulled["status"] = "ok"

    image = _image_info(cfg, model, entry, env, docker)
    if check_weights:
        weights = verify_weights(model, manifest, hub, hash_files=hash_weights)
        if manifest is None:
            weights["status"] = "skipped"
    else:
        weights = {"status": "skipped", "files": 0, "bad": [], "bytes": 0, "hashed": False,
                   "snapshot": None, "repo_id": None, "revision": None}
    mdir = _model_dir(cfg, model, root)
    jit = scan_jit(mdir, cfg.host["cold_cache_bytes"])
    jit["dir"] = mdir
    return {"image": image, "pulled": pulled, "weights": weights, "jit": jit}


def _verdict(cfg, model, jit, record, image, record_error):
    """(verdict, reason, notes) by the ladder in the module docstring."""
    notes = []
    cold = cfg.host["cold_cache_bytes"]
    if jit["bytes"] < cold:
        return "COLD", "%s holds %d bytes, below cold_cache_bytes %d" % (jit["dir"], jit["bytes"], cold), notes
    if record is None:
        reason = "no warm record for %s" % model.package
        if record_error:
            reason = "warm record unusable: %s" % record_error
        return "UNRECORDED", reason + " (a JIT cache is present; run warm, or cache-check --adopt if it is known warm)", notes
    stale = []
    rid, cid = record.get("image_id"), image.get("id")
    if rid and cid and rid != cid:
        stale.append("image id changed (%s -> %s)" % (rid[:19], cid[:19]))
    if record.get("revision") != model.revision:
        stale.append("package revision differs from the ini pin")
    if record.get("weights_revision") != model.weights_revision:
        stale.append("weights revision differs from the ini pin")
    rj = record.get("jit") or {}
    if isinstance(rj.get("files"), int) and jit["files"] < rj["files"]:
        stale.append("cache lost files (%d now, %d recorded)" % (jit["files"], rj["files"]))
    if isinstance(rj.get("bytes"), int) and jit["bytes"] < rj["bytes"]:
        stale.append("cache shrank (%d bytes now, %d recorded)" % (jit["bytes"], rj["bytes"]))
    if stale:
        return "STALE", "; ".join(stale), notes
    if rj.get("set_hash") and rj.get("set_hash") != jit["set_hash"]:
        notes.append("cache grew since the record (file set differs, files %d -> %d, bytes %d -> %d)"
                     % (rj.get("files", 0), jit["files"], rj.get("bytes", 0), jit["bytes"]))
    missing = [p for p in model.warm_profiles if p not in record.get("profiles", {})]
    if missing:
        return "PARTIAL", "warm profile(s) not booted yet: %s (recorded: %s)" % (
            " ".join(missing), " ".join(sorted(record.get("profiles", {}))) or "none"), notes
    return "WARM", "record %s from %s covers %s" % (record.get("source"), record.get("written_utc"),
                                                    " ".join(model.warm_profiles)), notes


def check_model(cfg, name, environ=None, docker=True, hash_weights=True, cache_root=None, hf_hub=None, stamp_dir=None):
    """Everything chip-free that decides whether a model can start warm. Returns
    {model, package, image{status ok|missing|mismatch|skipped, tag, id, expected_tag, source, error},
     pulled{status ok|missing|mismatch|unreadable, revision, expected, manifest, error},
     weights{status, files, bad, bytes, hashed, ...}, jit{dir, bytes, cache_bytes, files, kernel_dirs, elf, pch,
     tmp_files, set_hash, ...}, record(dict|None), verdict, verdict_reason, notes[list], problems[list], ok}.
    Docker is asked with one `docker image inspect` (docker=True); docker=False uses the image id of
    installed.json (image.source says which). hash_weights=False skips hashing the ~1 GB of weights."""
    model = _as_model(cfg, name)
    env = _env(cfg, environ)
    parts = _gather(cfg, model, env, docker, hash_weights, cache_root, hf_hub)
    record, record_error = None, ""
    try:
        record = read_record(cfg, model.package, stamp_dir)
    except CacheError as exc:
        record_error = str(exc)
    verdict, reason, notes = _verdict(cfg, model, parts["jit"], record, parts["image"], record_error)

    problems = []
    image, pulled, weights, jit = parts["image"], parts["pulled"], parts["weights"], parts["jit"]
    if image["status"] in ("missing", "mismatch"):
        problems.append("image %s: %s" % (image["status"], image["error"] or image["expected_tag"]))
    if pulled["status"] != "ok":
        problems.append("pulled manifest %s: %s" % (pulled["status"], pulled["error"] or "see installed.json"))
    if weights["status"] in ("missing", "incomplete", "corrupt", "wrong-revision"):
        problems.append("weights %s: %s" % (weights["status"], "; ".join(weights["bad"][:3])))
    if jit["tmp_files"]:
        problems.append("unfinished files in the JIT cache: %s" % " ".join(jit["tmp_files"][:3]))
    if record_error:
        notes.append("warm record unusable: %s" % record_error)
    if image["status"] == "skipped" and image.get("error"):
        notes.append(image["error"])
    return {"model": model.name, "package": model.package, "image": image, "pulled": pulled, "weights": weights,
            "jit": jit, "record": record, "verdict": verdict, "verdict_reason": reason, "notes": notes,
            "problems": problems, "ok": verdict == "WARM" and not problems}


# ----------------------------------------------------------------------------------------------- prefetch
# Runs inside the tt-model venv python (python -I -c WEIGHTS_HELPER MANIFEST [--offline-check]). It calls the
# pinned tt-model's own tt_kernel.container_cli.ensure_weights (PRIVATE API of tt-model-manager 0ca9e40, the
# same code path the container start uses), and falls back to huggingface_hub.snapshot_download plus a
# refs/main pointer when that API is not importable or has another signature. ensure_weights treats a failed
# download as a warning, so the result is always re-checked against the local cache. --offline-check never
# touches the network and never writes (a missing refs/main skips the call).
WEIGHTS_HELPER = r'''
import json, os, sys

argv = sys.argv[1:]
offline = "--offline-check" in argv
args = [a for a in argv if a != "--offline-check"]
if len(args) != 1:
    sys.stderr.write("autoware-tt: usage: python -I -c <helper> MANIFEST.json [--offline-check]\n")
    sys.exit(2)
path = args[0]
try:
    with open(path, "r") as fh:
        text = fh.read()
    data = json.loads(text)
except (OSError, ValueError) as exc:
    sys.stderr.write("autoware-tt: weights: cannot read manifest %s (%s); run the images prefetch first\n" % (path, exc))
    sys.exit(1)
refs = []
for blk in [data.get("weights")] + list(data.get("auxiliary_weights") or []):
    if isinstance(blk, dict) and blk.get("repo_id"):
        refs.append(blk)
if not refs:
    print("autoware-tt: weights: manifest names no weights, nothing to do")
    sys.exit(0)
target = os.path.basename(os.path.dirname(os.path.abspath(path))).replace("__", "/", 1)


def hub_dir(blk):
    from huggingface_hub.constants import HF_HUB_CACHE
    return os.path.join(HF_HUB_CACHE, "models--" + blk["repo_id"].replace("/", "--"))


def local_snapshot(blk):
    from huggingface_hub import snapshot_download
    try:
        return snapshot_download(repo_id=blk["repo_id"], revision=blk.get("revision"),
                                 allow_patterns=blk.get("allow_patterns"),
                                 ignore_patterns=blk.get("ignore_patterns"), local_files_only=True)
    except Exception:
        return None


def partial(blk):
    try:
        return any(n.endswith(".incomplete") for n in os.listdir(os.path.join(hub_dir(blk), "blobs")))
    except OSError:
        return False


def unmatched(snap, blk):
    import fnmatch
    rels = []
    for dp, _dirs, fns in os.walk(snap):
        for fn in fns:
            rels.append(os.path.relpath(os.path.join(dp, fn), snap).replace(os.sep, "/"))
    return [p for p in (blk.get("allow_patterns") or []) if not any(fnmatch.fnmatchcase(r, p) for r in rels)]


def ensure_ref_main(snap):
    snaps = os.path.dirname(snap)
    rev = os.path.basename(snap)
    if os.path.basename(snaps) != "snapshots" or not rev or any(c not in "0123456789abcdef" for c in rev):
        return
    ref = os.path.join(os.path.dirname(snaps), "refs", "main")
    if os.path.exists(ref):
        return
    os.makedirs(os.path.dirname(ref), exist_ok=True)
    with open(ref, "w") as fh:
        fh.write(rev)


used = "huggingface_hub.snapshot_download"
manifest = None
skip_call = offline and any(not os.path.exists(os.path.join(hub_dir(b), "refs", "main")) for b in refs)
if skip_call:
    print("autoware-tt: weights: refs/main is missing for a repo; the offline check skips ensure_weights (it would create it)")
else:
    try:
        from tt_kernel import container_cli
        from tt_kernel.manifest import Manifest
        manifest = Manifest.from_json(text)
        container_cli.ensure_weights(manifest, target, local_only=offline)
        used = "tt-model ensure_weights"
    except (ImportError, TypeError, AttributeError) as exc:
        manifest = None
        print("autoware-tt: weights: tt-model ensure_weights is not usable (%s: %s); using snapshot_download" % (type(exc).__name__, exc))
    except Exception as exc:
        sys.stderr.write("autoware-tt: weights FAILED in ensure_weights: %s: %s\n" % (type(exc).__name__, exc))
        sys.exit(1)

if manifest is None and not offline:
    from huggingface_hub import snapshot_download
    for blk in refs:
        try:
            snapshot_download(repo_id=blk["repo_id"], revision=blk.get("revision"),
                              allow_patterns=blk.get("allow_patterns"), ignore_patterns=blk.get("ignore_patterns"))
        except Exception as exc:
            sys.stderr.write("autoware-tt: weights FAILED for %s: %s: %s\n" % (blk["repo_id"], type(exc).__name__, exc))
            sys.exit(1)

failed = 0
for blk in refs:
    snap = local_snapshot(blk)
    at = (blk.get("revision") or "unpinned")[:8]
    if snap is None:
        sys.stderr.write("autoware-tt: weights MISSING: %s@%s is not in the local HF cache\n" % (blk["repo_id"], at))
        failed += 1
    elif partial(blk):
        sys.stderr.write("autoware-tt: weights INCOMPLETE: %s@%s has an unfinished download (*.incomplete)\n" % (blk["repo_id"], at))
        failed += 1
    elif unmatched(snap, blk):
        sys.stderr.write("autoware-tt: weights INCOMPLETE: %s@%s has no file for pattern %s\n" % (blk["repo_id"], at, " ".join(unmatched(snap, blk))))
        failed += 1
    else:
        if not offline:
            ensure_ref_main(snap)
        print("autoware-tt: weights OK: %s@%s -> %s (via %s)" % (blk["repo_id"], at, snap, used))
sys.exit(1 if failed else 0)
'''


def _models_for(cfg, names):
    """Models of `names` ('model' or 'model:profile'; None or empty = every model) without duplicates."""
    if not names:
        return list(cfg.models.values())
    out = []
    for n in names:
        m = _as_model(cfg, n)
        if m not in out:
            out.append(m)
    return out


def venv_python(cfg):
    """The python of the tt-model venv (next to the tt-model binary)."""
    return os.path.join(os.path.dirname(cfg.ttm_bin()), "python")


def _shell_line(argv):
    """argv as one copy-pasteable shell line (every element quoted, so shlex.split(line) == argv)."""
    return " ".join(shlex.quote(a) for a in argv)


def weights_step(cfg, model, offline_check=False, cache_root=None):
    """One weights step: the tt-model venv python running WEIGHTS_HELPER on the pulled manifest of `model`."""
    manifest = _pulled_path(cache_root or cfg.cache_root(), model.repo)
    argv = [venv_python(cfg), "-I", "-c", WEIGHTS_HELPER, manifest]
    if offline_check:
        argv.append("--offline-check")
    return {"id": "weights:%s" % model.name, "argv": argv, "env": {}, "network": not offline_check,
            "why": "fetch the pinned weights %s@%s into the Hugging Face cache (tt-model's own ensure_weights, "
                   "verified against the local cache afterwards)" % (model.weights_repo, model.weights_revision[:8]),
            "display": " ".join([shlex.quote(argv[0]), "-I", "-c", HELPER_ELIDED, shlex.quote(manifest)]
                                + (["--offline-check"] if offline_check else []))}


def prefetch_steps(cfg, names, images=True, weights=True, autoware=False, force_pull=False, environ=None):
    """The ordered steps that bring a new machine to 'everything downloaded', as
    [{id, argv, env, network, why, display}]. env holds only the variables to ADD to the caller's environment.

      images    ONE step: scripts/tt/install_tt_tooling.sh --models "changh95/<pkg> ..." for every selected model,
                with TTAW_MODEL_REVISIONS="changh95/<pkg>@<revision> ..." from the ini. The installer reads that
                variable with ${VAR-default}, and its own default list pulls only the planner and CenterPoint
                and pins only the planner, CenterPoint and BEVDet, so without this YOLOX and BEVFormer would
                follow the Hub main. --force-pull is added when force_pull is set.
      weights   one step per model: see weights_step / WEIGHTS_HELPER.
      autoware  `docker pull <autoware_image>` (run by run_step through safe_docker_stream with allow_pull) and
                scripts/autoware/build_derived_image.sh.
    The weights download is never run by this module, only described."""
    models = _models_for(cfg, names)
    steps = []
    root = cfg.repo_root()
    if images and models:
        pins = " ".join("%s@%s" % (m.repo, m.revision) for m in models)
        argv = [os.path.join(root, "scripts", "tt", "install_tt_tooling.sh"), "--models",
                " ".join(m.repo for m in models)]
        if force_pull:
            argv.append("--force-pull")
        steps.append({"id": "images", "argv": argv, "env": {"TTAW_MODEL_REVISIONS": pins}, "network": True,
                      "why": "install tt-model and load the pinned images (%s); ~1 GB per model, a re-run with "
                             "everything in place takes seconds" % " ".join(m.name for m in models),
                      "display": "TTAW_MODEL_REVISIONS=%s %s" % (shlex.quote(pins), _shell_line(argv))})
    if weights:
        for m in models:
            steps.append(weights_step(cfg, m))
    if autoware:
        img = cfg.host["autoware_image"]
        steps.append({"id": "autoware:pull", "argv": ["docker", "pull", img], "env": {}, "network": True,
                      "why": "pull the Autoware base image (several GB)", "display": _shell_line(["docker", "pull", img])})
        argv = [os.path.join(root, "scripts", "autoware", "build_derived_image.sh")]
        steps.append({"id": "autoware:derived", "argv": argv, "env": {}, "network": True,
                      "why": "build the derived image %s (needs the network once for apt)" % cfg.host["derived_image"],
                      "display": _shell_line(argv)})
    return steps


def run_step(step, environ=None, out=None):
    """Run one prefetch step and return its exit code. Output goes to `out` (default stdout), merged
    stdout+stderr, line by line while the step runs. A docker step goes through safe_docker_stream (allow_pull;
    the allowlist of safe_docker), anything else must be one of the repo's install / build scripts or a python
    interpreter, otherwise GuardError is raised before spawning."""
    out = out or sys.stdout
    env = dict(os.environ if environ is None else environ)
    env.update(step.get("env") or {})
    argv = list(step["argv"])
    if not argv or not all(isinstance(a, str) for a in argv):
        raise GuardError("run_step: argv must be a non-empty list of strings")
    if argv[0] == "docker":
        # the same allowlist as safe_docker, but the output (the layer progress of a 12 GB pull) is shown while it runs
        return safe_docker_stream(argv[1:], environ=env, timeout=7200, allow_pull=True, out=out)
    base = os.path.basename(argv[0])
    if base not in _STEP_SCRIPTS and not _PYTHON_RE.match(base):
        raise GuardError("run_step: '%s' is not an allowed prefetch executable (allowed: %s, python)"
                         % (base, ", ".join(_STEP_SCRIPTS)))
    proc = subprocess.Popen(argv, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, close_fds=True)
    for raw in iter(proc.stdout.readline, b""):
        out.write(raw.decode("utf-8", "replace"))
        try:
            out.flush()
        except (AttributeError, ValueError):
            pass
    return proc.wait()


# ----------------------------------------------------------------------------------------------- mini CLI
def _usage_error(msg):
    sys.stderr.write("%s %s\n" % (PREFIX, msg))
    sys.stderr.write("usage: ttaw_cache.py scan DIR | check|steps [MODEL...] [options] (-h for help)\n")
    return 2


def _jsonable(obj):
    if isinstance(obj, dict):
        return dict((k, _jsonable(v)) for k, v in obj.items() if k != "argv" or not _is_helper_argv(obj))
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    return obj


def _is_helper_argv(step):
    return isinstance(step, dict) and "display" in step


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv:
        return _usage_error("a verb is required (scan, check or steps)")
    if argv[0] in ("-h", "--help"):
        sys.stdout.write(__doc__)
        return 0
    verb, rest = argv[0], argv[1:]
    if verb not in ("scan", "check", "steps"):
        return _usage_error("unknown verb '%s'" % verb)
    layout = config = None
    flags = set()
    pos = []
    i = 0
    while i < len(rest):
        arg = rest[i]
        if arg in ("-h", "--help"):
            sys.stdout.write(__doc__)
            return 0
        if arg in ("--layout", "--config"):
            if i + 1 >= len(rest):
                return _usage_error("%s needs a value" % arg)
            if arg == "--layout":
                layout = rest[i + 1]
            else:
                config = rest[i + 1]
            i += 2
            continue
        if arg in ("--no-docker", "--no-hash", "--autoware", "--force-pull", "--no-images", "--no-weights"):
            flags.add(arg)
            i += 1
            continue
        if arg.startswith("-"):
            return _usage_error("unknown option '%s'" % arg)
        pos.append(arg)
        i += 1
    if verb == "scan":
        if len(pos) != 1:
            return _usage_error("scan needs exactly one directory")
        print(json.dumps(scan_jit(pos[0]), indent=2))
        return 0
    try:
        cfg = ttaw_config.load(config, layout)
        if verb == "steps":
            steps = prefetch_steps(cfg, pos or None, images="--no-images" not in flags,
                                   weights="--no-weights" not in flags, autoware="--autoware" in flags,
                                   force_pull="--force-pull" in flags)
            print(json.dumps(_jsonable(steps), indent=2))
            return 0
        names = [m.name for m in _models_for(cfg, pos or None)]
        results = [check_model(cfg, n, docker="--no-docker" not in flags, hash_weights="--no-hash" not in flags)
                   for n in names]
    except (ConfigError, CacheError) as exc:
        sys.stderr.write("%s ERROR: %s\n" % (PREFIX, exc))
        return 2
    print(json.dumps(results, indent=2))
    return 0 if all(r["ok"] for r in results) else 1


if __name__ == "__main__":
    sys.exit(main())
