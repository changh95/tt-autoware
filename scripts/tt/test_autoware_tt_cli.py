#!/usr/bin/env python3
"""test_autoware_tt_cli.py - black-box tests of bin/autoware-tt, chip-free.

  python3 -B -I scripts/tt/test_autoware_tt_cli.py

Hand-run, no pytest. One line per check: `PASS <what>` / `FAIL <what>` / `SKIP <what>: reason`, then a last line
`test_autoware_tt_cli: N checks passed` (or `M FAILED`). Exit 0 when nothing FAILed, else 1.

Every call goes through bin/autoware-tt with a temporary HOME and TTAW_HOME and a stub kit first on PATH:
  docker       logs every call, answers read-only verbs, answers anything else with FORBIDDEN and exit 99
  tt-smi       logs the call and exits 97 (no test run may ever call it)
  tt-model     logs the call and exits 98 unless the argv holds `serve --print` (it then prints a container line)
  ttserve.sh   (AUTOWARE_TT_TTSERVE) logs argv, the TTSERVE_* environment and every open file descriptor, then exits
               with the code and text the test asks for
  run_planning_sim.sh / run_logging_p3.sh   (AUTOWARE_TT_RUN_PLANNING_SIM / AUTOWARE_TT_RUN_LOGGING_P3) log their argv
A tiny local HTTP server answers GET /health where a test needs a "running server".
No real chip, container, server, workspace or cache is touched; nothing is written into the repository. The library
level tests are in scripts/tt/test_autoware_tt.py.
"""
import hashlib
import http.server
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import threading
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
import ttaw_config  # noqa: E402  (read-only: the ini is the source of the pins the fixtures need)

BIN = os.path.join(REPO, "bin", "autoware-tt")
INI = os.path.join(REPO, "config", "autoware_tt.ini")
SNAPSHOT = os.path.join(REPO, "docs", "phase4", "backend-switch-diff.md")
PY = sys.executable or "python3"
TMP = tempfile.mkdtemp(prefix="autoware-tt-cli-test-")

MODELS = ["diffusion-planner", "centerpoint", "yolox", "bevdet", "bevformer"]
VERBS = ["doctor", "plan", "url", "prefetch", "cache-check", "warm", "up", "switch", "down", "status", "backend", "launch", "demo-diff"]
PLANNER_C = "tt-model-diffusion-planner-p150-default"
CP_BASE_C = "tt-model-centerpoint-p150-base"
DERIVED = "ttaw-autoware:humble-2.0.0-dp"
DEAD_PID = 2 ** 22 + 12345      # above pid_max on Linux defaults: no such process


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


# warm_requests is tested on a copy of the ini with this value for YOLOX, never on the shipped stopgap value
# (test_autoware_tt.py pins that one in its check labelled SHIPPED STOPGAP PIN)
WARM_TEST_N = "7"


def warm_ini(value=WARM_TEST_N):
    """A copy of the shipped ini whose [model.yolox] has warm_requests = value (replaced or inserted), written under TMP
    (outside every kit root, so Kit.tree() never sees it); for AUTOWARE_TT_CONFIG."""
    head = "[model.yolox]\n"
    pre, body = read(INI).split(head, 1)
    sec, sep, rest = body.partition("\n[")
    if re.search(r"(?m)^warm_requests\s*=", sec):
        sec = re.sub(r"(?m)^warm_requests\s*=.*$", "warm_requests = %s" % value, sec)
    else:
        sec = "warm_requests = %s\n" % value + sec
    return write(os.path.join(TMP, "warm_test_%s.ini" % value), pre + head + sec + sep + rest)


# ----------------------------------------------------------------------------------------------- the stub kit
STUB_HEADER = "#!%s\nimport json, os, sys\n" % (sys.executable or "/usr/bin/python3")

STUB_DOCKER = STUB_HEADER + r'''
argv = sys.argv[1:]
verb = argv[0] if argv else ""
sub = argv[1] if len(argv) > 1 else ""
ro = (verb in ("ps", "inspect", "images", "version", "info")
      or (verb == "image" and sub == "inspect") or (verb == "network" and sub in ("ls", "inspect")))
write_ok = (verb == "network" and sub == "create") or verb == "pull"
forbidden = not (ro or write_ok)
with open(os.environ["STUB_DOCKER_LOG"], "a") as fh:
    fh.write(json.dumps({"argv": argv, "forbidden": forbidden, "write": write_ok}) + "\n")
if forbidden:
    sys.stderr.write("FORBIDDEN docker %s\n" % " ".join(argv))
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
    ids = {}
    path = os.environ.get("STUB_IMAGES")
    if path and os.path.isfile(path):
        for line in open(path):
            parts = line.split()
            if len(parts) == 2:
                ids[parts[0]] = parts[1]
    if argv[-1] in ids:
        print(ids[argv[-1]])
    else:
        sys.stderr.write("Error: No such image: %s\n" % argv[-1])
        sys.exit(1)
elif verb == "network" and sub in ("ls", "inspect"):
    if os.environ.get("STUB_NET") == "missing":
        sys.stderr.write("Error: No such network\n")
        sys.exit(1)
elif verb == "network" and sub == "create":
    print(argv[-1])
sys.exit(0)
'''

STUB_TTSMI = STUB_HEADER + r'''
with open(os.environ["STUB_TTSMI_LOG"], "a") as fh:
    fh.write(json.dumps({"argv": sys.argv[1:]}) + "\n")
sys.stderr.write("tt-smi must never be called by the autoware-tt tools\n")
sys.exit(97)
'''

STUB_TTMODEL = STUB_HEADER + r'''
argv = sys.argv[1:]
with open(os.environ["STUB_TTMODEL_LOG"], "a") as fh:
    fh.write(json.dumps({"argv": argv}) + "\n")
if not ("serve" in argv and "--print" in argv):
    sys.stderr.write("stub tt-model: only `serve --print` is allowed\n")
    sys.exit(98)


def val(flag):
    return argv[argv.index(flag) + 1] if flag in argv else ""


repo = argv[-1]
pkg = repo.split("/")[-1]
chip, port, prof = val("--device-id"), val("--port"), val("--profile")
shown = os.environ.get("STUB_TTMODEL_DEVICE", chip)
print("docker run --name tt-model-%s-%s --user 0:0 --label org.tenstorrent.tt-model.devices=%s "
      "--device /dev/tenstorrent/%s:/dev/tenstorrent/%s --ipc host --publish %s:%s --env TT_METAL_VISIBLE_DEVICES=0 tt-model/%s:x"
      % (pkg, prof, chip, shown, shown, port, port, pkg))
sys.exit(0)
'''

STUB_TTSERVE = STUB_HEADER + r'''
argv = sys.argv[1:]
verb = argv[0] if argv else ""
fds = []
for name in sorted(os.listdir("/proc/self/fd")):
    try:
        fds.append(os.readlink("/proc/self/fd/" + name))
    except OSError:
        pass
keys = ("TTSERVE_DEVICE_ID", "TTSERVE_PORT", "TTAW_CHIP_LOCK", "TTSERVE_LOCK_WAIT", "TTSERVE_NS", "TTSERVE_EXPECT_KMD",
        "TTSERVE_EXPECT_FW", "TTSERVE_BOOT_TIMEOUT")
with open(os.environ["STUB_TTSERVE_LOG"], "a") as fh:
    fh.write(json.dumps({"argv0": sys.argv[0], "verb": verb, "argv": argv, "env": dict((k, os.environ.get(k)) for k in keys), "fds": fds}) + "\n")
up = verb.upper()
if verb == "start" and os.environ.get("STUB_TTSERVE_STATE_DIR") and len(argv) > 2:
    # like the real ttserve.sh: a start that spawns a holder rewrites the state file with a fresh t_spawn
    import time
    cont = "tt-model-%s-%s" % (argv[1], argv[2])
    with open(os.path.join(os.environ["STUB_TTSERVE_STATE_DIR"], cont + ".state"), "w") as sf:
        sf.write("phase=ready\ncontainer=%s\ndevice=%s\nport=%s\nholder_pid=%d\nt_spawn=%.9f\n"
                 % (cont, os.environ.get("TTSERVE_DEVICE_ID"), os.environ.get("TTSERVE_PORT"), os.getppid(), time.time()))
out = os.environ.get("STUB_TTSERVE_OUT_" + up, os.environ.get("STUB_TTSERVE_OUT", ""))
if out:
    sys.stdout.write(out if out.endswith("\n") else out + "\n")
sys.exit(int(os.environ.get("STUB_TTSERVE_RC_" + up, os.environ.get("STUB_TTSERVE_RC", "0"))))
'''

STUB_DELEGATE = STUB_HEADER + r'''
with open(os.environ["STUB_DELEGATE_LOG"], "a") as fh:
    fh.write(json.dumps({"script": os.path.basename(sys.argv[0]), "argv": sys.argv[1:], "aw_image": os.environ.get("TTAW_AW_IMAGE")}) + "\n")
sys.exit(int(os.environ.get("STUB_DELEGATE_RC", "0")))
'''


class Res(object):
    def __init__(self, rc, out, err):
        self.rc, self.out, self.err = rc, out, err
        self.text = out + err
        self.low = self.text.lower()

    def __repr__(self):
        return "rc=%d\n--- stdout\n%s--- stderr\n%s" % (self.rc, self.out, self.err)


def jlines(path):
    out = []
    try:
        with open(path) as fh:
            for line in fh:
                if line.strip():
                    out.append(json.loads(line))
    except OSError:
        pass
    return out


def free_port():
    """A loopback port nothing listens on (bound and released right away)."""
    import socket
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()
    return port


class Health(object):
    """A tiny server answering GET /health with 200 on an ephemeral loopback port."""

    def __init__(self):
        class H(http.server.BaseHTTPRequestHandler):
            def do_GET(self):               # noqa: N802
                code = 200 if self.path.rstrip("/") == "/health" else 404
                self.send_response(code)
                self.send_header("Content-Length", "2")
                self.end_headers()
                self.wfile.write(b"ok")

            def log_message(self, *a):
                pass
        self.srv = http.server.HTTPServer(("127.0.0.1", 0), H)
        self.port = self.srv.server_address[1]
        self.thread = threading.Thread(target=self.srv.serve_forever, daemon=True)
        self.thread.start()

    def close(self):
        self.srv.shutdown()
        self.srv.server_close()


class Kit(object):
    def __init__(self, tag):
        self.root = os.path.join(TMP, tag)
        self.home = os.path.join(self.root, "home")
        self.ttaw = os.path.join(self.root, "ttaw")
        self.ttm = os.path.join(self.root, "ttm")
        self.stamps = os.path.join(self.root, "stamps")
        self.hf = os.path.join(self.root, "hf")
        self.data = os.path.join(self.root, "data")
        self.stubs = os.path.join(self.root, "stubs")
        self.logs = os.path.join(self.root, "stublogs")
        self.lock = os.path.join(self.root, "locks", "chip.lock")
        for d in (self.home, self.ttaw, self.ttm, self.stamps, self.hf, self.data, self.stubs, self.logs, os.path.dirname(self.lock)):
            os.makedirs(d, exist_ok=True)
        write(self.lock, "")
        for name, body in (("docker", STUB_DOCKER), ("tt-smi", STUB_TTSMI), ("tt-model", STUB_TTMODEL), ("ttserve.sh", STUB_TTSERVE),
                           ("run_planning_sim.sh", STUB_DELEGATE), ("run_logging_p3.sh", STUB_DELEGATE)):
            p = write(os.path.join(self.stubs, name), body)
            os.chmod(p, 0o755)
        self.ps_file = os.path.join(self.root, "ps.txt")
        self.images_file = os.path.join(self.root, "images.txt")
        self.extra = {}
        self.cfg = ttaw_config.load(environ={"HOME": self.home, "TTAW_HOME": self.ttaw, "TTAW_TTM_CACHE_ROOT": self.ttm,
                                             "TTAW_CHIP_LOCK": self.lock})

    # ------------------------------------------------------------------ environment and calls
    def log(self, name):
        return os.path.join(self.logs, name + ".jsonl")

    def env(self, extra=None):
        e = {
            "PATH": self.stubs + os.pathsep + os.environ.get("PATH", "/usr/bin:/bin"), "HOME": self.home, "LANG": "C.UTF-8",
            "TTAW_HOME": self.ttaw, "TTAW_CHIP_LOCK": self.lock, "TTAW_TTM_CACHE_ROOT": self.ttm, "TTAW_STAMP_DIR": self.stamps,
            "HF_HUB_CACHE": self.hf, "AUTOWARE_DATA": self.data, "TTAW_DATA": os.path.join(self.root, "ttawdata"),
            "AUTOWARE_TT_TTSERVE": os.path.join(self.stubs, "ttserve.sh"),
            "AUTOWARE_TT_RUN_PLANNING_SIM": os.path.join(self.stubs, "run_planning_sim.sh"),
            "AUTOWARE_TT_RUN_LOGGING_P3": os.path.join(self.stubs, "run_logging_p3.sh"),
            "STUB_DOCKER_LOG": self.log("docker"), "STUB_TTSMI_LOG": self.log("ttsmi"), "STUB_TTMODEL_LOG": self.log("ttmodel"),
            "STUB_TTSERVE_LOG": self.log("ttserve"), "STUB_DELEGATE_LOG": self.log("delegate"),
            "STUB_PS": self.ps_file, "STUB_IMAGES": self.images_file,
        }
        e.update(self.extra)
        e.update(extra or {})
        return dict((k, v) for k, v in e.items() if v is not None)

    def run(self, *args, **kw):
        env = self.env(kw.pop("env", None))
        p = subprocess.run(["bash", BIN] + list(args), env=env, cwd=kw.pop("cwd", self.root), stdin=subprocess.DEVNULL,
                           stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=kw.pop("timeout", 180), universal_newlines=True)
        return Res(p.returncode, p.stdout, p.stderr)

    def reset(self):
        for name in ("docker", "ttsmi", "ttmodel", "ttserve", "delegate"):
            try:
                os.unlink(self.log(name))
            except OSError:
                pass

    def docker(self):
        return jlines(self.log("docker"))

    def ttserve(self):
        return jlines(self.log("ttserve"))

    def delegate(self):
        return jlines(self.log("delegate"))

    def ttsmi(self):
        return jlines(self.log("ttsmi"))

    def ttmodel(self):
        return jlines(self.log("ttmodel"))

    def docker_bad(self):
        return [c for c in self.docker() if c["forbidden"] or c["write"]]

    def ps(self, *rows):
        write(self.ps_file, "".join("%s\t%s\n" % r for r in rows))

    def images(self, **ids):
        write(self.images_file, "".join("%s %s\n" % (t.replace("__", ":"), i) for t, i in ids.items()))

    def images_map(self, mapping):
        write(self.images_file, "".join("%s %s\n" % kv for kv in mapping.items()))

    def state(self, container, phase="ready", device=0, port=20000, pid=None, name=None, mine=True, spawn="1795000000.123456789"):
        """A ttserve state file. The holder pid is this test process (alive) unless pid is given (DEAD_PID: no such process).
        mine=True also leaves the record that `up` writes ($TTAW_HOME/run/autoware_tt/started/<container>.json) for this
        start, so that down and switch treat the server as one this tool started; mine=False is a server started by hand
        (the owner's); mine="stale" is a record of an EARLIER start (another t_spawn)."""
        write(os.path.join(self.ttaw, "run", "ttserve", container + ".state"),
              "phase=%s\ncontainer=%s\ndevice=%s\nport=%s\nholder_pid=%s\nt_spawn=%s\n"
              % (phase, name or container, device, port, pid or os.getpid(), spawn))
        marker = os.path.join(self.ttaw, "run", "autoware_tt", "started", container + ".json")
        if mine:
            write(marker, json.dumps({"container": container, "t_spawn": spawn if mine is True else "1794000000.0"}))
        elif os.path.exists(marker):
            os.unlink(marker)

    def marker(self, container):
        """The started-by-this-tool record of a container, or None."""
        try:
            with open(os.path.join(self.ttaw, "run", "autoware_tt", "started", container + ".json")) as fh:
                return json.load(fh)
        except (OSError, ValueError):
            return None

    def ws(self, texts=None):
        """A synthetic stock workspace at $TTAW_HOME/aw_ws/src (five stock files)."""
        for name, m in self.cfg.models.items():
            write(os.path.join(self.ttaw, "aw_ws", "src", m.stock), (texts or FIXTURES)[name])
        return os.path.join(self.ttaw, "aw_ws")

    def tree(self):
        out = []
        for dp, dn, fs in os.walk(self.root):
            if os.path.abspath(dp).startswith(self.logs):
                continue
            for n in dn + fs:
                out.append(os.path.relpath(os.path.join(dp, n), self.root))
        return sorted(out)


# The five stock parameter files as small synthetic fixtures (the real shapes: sync-params header, nested model block with
# a trailing comment, ros__parameters at indent 2 and 4, comments and blank lines before and after the anchor).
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

# ================================================================================================ cache fixtures
def build_cache(kit, name, jit=True, record=False, image_id=None):
    """installed.json entry, pulled manifest, HF snapshot and JIT cache of one model, under the kit's temp dirs."""
    m = kit.cfg.find(name)
    image_id = image_id or ("sha256:" + hashlib.sha256(m.package.encode()).hexdigest())
    inst_path = os.path.join(kit.ttm, "installed.json")
    inst = json.loads(read(inst_path)) if os.path.isfile(inst_path) else {}
    manifest = os.path.join(kit.ttm, "pulled", m.repo.replace("/", "__"), "tt_kernel_manifest.json")
    inst[m.repo] = {"repo_id": m.repo, "container": True, "image": m.image, "revision": m.revision, "manifest": manifest,
                    "image_loaded_id": image_id, "profile": m.serve_profile, "profiles": list(m.profiles)}
    write(inst_path, json.dumps(inst))
    write(manifest, json.dumps({"schema_version": 1, "name": m.package, "weights": {
        "repo_id": m.weights_repo, "revision": m.weights_revision, "allow_patterns": ["data/*"], "ignore_patterns": None,
        "repo_type": "model"}, "auxiliary_weights": []}))
    data = ("weights of %s" % name).encode() * 20
    blob_name = sha256_bytes(data)
    repo_dir = os.path.join(kit.hf, "models--" + m.weights_repo.replace("/", "--"))
    write(os.path.join(repo_dir, "blobs", blob_name), data)
    link = os.path.join(repo_dir, "snapshots", m.weights_revision, "data", "w.bin")
    os.makedirs(os.path.dirname(link), exist_ok=True)
    if not os.path.lexists(link):
        os.symlink(os.path.relpath(os.path.join(repo_dir, "blobs", blob_name), os.path.dirname(link)), link)
    if jit:
        for i in range(4):
            write(os.path.join(kit.ttm, m.package, "cache", "tt-metal-cache", "kernels", "k%d" % i, "h", "k.elf"), b"E" * 20000)
    return image_id


def cache_dir(kit, name):
    return os.path.join(kit.ttm, kit.cfg.find(name).package, "cache")


# ================================================================================================ 1. zero-chip guarantee
def sec_no_chip_guarantee():
    k = Kit("nochip")
    k.ws()
    k.extra = {"AUTOWARE_TT_NO_CHIP": "1", "TTM_BIN": os.path.join(k.stubs, "tt-model")}
    chip_cases = [
        ("up", ["up", "diffusion-planner"]), ("warm", ["warm"]), ("switch", ["switch", "centerpoint", "--yes"]), ("down", ["down", "--all"]),
        ("down model", ["down", "centerpoint"]), ("launch planning tt", ["launch", "planning", "--backend", "tt", "--no-server-check"]),
        ("launch planning tensorrt", ["launch", "planning", "--backend", "tensorrt"]), ("launch logging", ["launch", "logging", "--backend", "tt", "--no-server-check"]),
        ("up qb2", ["--layout", "qb2", "up", "--allow-untested-chip"]),
    ]
    for label, args in chip_cases:
        r = k.run(*args)
        check(r.rc == 3 and "AUTOWARE_TT_NO_CHIP" in r.text, "AUTOWARE_TT_NO_CHIP=1: `%s` exits 3 and says why" % " ".join(args), repr(r))
    check(k.ttserve() == [] and k.docker() == [] and k.delegate() == [] and k.ttsmi() == [] and k.ttmodel() == [],
          "NO_CHIP: zero ttserve, docker, delegate, tt-smi and tt-model calls were made",
          "ttserve=%d docker=%d delegate=%d ttsmi=%d ttmodel=%d" % (len(k.ttserve()), len(k.docker()), len(k.delegate()), len(k.ttsmi()), len(k.ttmodel())))
    # chip-free verbs and every --dry-run under NO_CHIP=1
    k.reset()
    k.ps()
    out_dir = os.path.join(k.root, "renderout")
    build_cache(k, "centerpoint")
    free = [
        (["doctor"], (0, 1)), (["plan"], (0,)), (["plan", "--argv"], (0,)), (["--layout", "qb2", "plan", "--argv"], (0,)), (["url", "centerpoint"], (0,)),
        (["url", "bevformer", "--host"], (0,)), (["cache-check", "centerpoint", "--no-docker"], (0, 1)), (["cache-check", "centerpoint"], (0, 1)),
        (["backend", "verify"], (0,)), (["backend", "diff", "planner"], (0,)), (["backend", "render", "--dry-run", "--out", out_dir], (0,)),
        (["demo-diff"], (0,)), (["demo-diff", "--width", "80"], (0,)),
        (["launch", "planning", "--backend", "tt", "--dry-run"], (0,)), (["launch", "logging", "--backend", "tt", "--dry-run"], (0,)),
        (["prefetch", "--dry-run"], (0,)), (["prefetch", "--autoware", "--dry-run"], (0,)),
        (["up", "diffusion-planner", "--dry-run"], (0,)), (["warm", "--dry-run"], (0,)), (["switch", "centerpoint", "--dry-run"], (0,)),
        (["down", "--all", "--dry-run"], (0,)), (["--layout", "qb2", "up", "--allow-untested-chip", "--dry-run"], (0,)),
        (["--dry-run", "up", "yolox"], (0,)), (["cache-check", "centerpoint", "--adopt", "--dry-run"], (0, 1)),
    ]
    before = k.tree()
    for args, ok in free:
        r = k.run(*args)
        check(r.rc in ok, "NO_CHIP: `%s` is chip-free and exits %s" % (" ".join(args), "/".join(str(x) for x in ok)), repr(r))
    check(k.ttserve() == [], "chip-free verbs and --dry-run made no ttserve call", str(k.ttserve()[:2]))
    check(k.ttsmi() == [], "chip-free verbs made no tt-smi call")
    tm = k.ttmodel()
    check(all("serve" in c["argv"] and "--print" in c["argv"] for c in tm), "the only tt-model calls are `serve --print` (%d seen)" % len(tm), str(tm[:2]))
    check(len(tm) >= 5, "plan --argv did compose the container lines through the stub (%d calls)" % len(tm))
    dk = k.docker()
    check(not [c for c in dk if c["forbidden"]], "docker saw only read-only subcommands (no FORBIDDEN)", str([c for c in dk if c["forbidden"]][:3]))
    check(not k.docker_bad(), "docker saw no write call (no network create, no pull) in the chip-free sweep", str(k.docker_bad()[:3]))
    check(all(c["argv"][0] in ("ps", "inspect", "images", "version", "info", "image", "network") for c in dk), "docker subcommands are all in the read-only set")
    check(k.tree() == before, "the sweep created no file under HOME, TTAW_HOME, the caches or the stamp dir (--dry-run writes nothing)",
          str(sorted(set(k.tree()) ^ set(before))[:8]))
    check(not os.path.exists(out_dir), "backend render --dry-run did not create its output directory")
    check(k.delegate() == [], "launch --dry-run did not start the delegate")


# ================================================================================================ 2. per-call env and argv
def start_call(calls, i=0):
    return [c for c in calls if c["verb"] == "start"][i]


def sec_up_per_call():
    k = Kit("up1")
    r = k.run("up", "diffusion-planner", env={"TTSERVE_DEVICE_ID": "7", "TTSERVE_PORT": "1234"})
    calls = k.ttserve()
    check(r.rc == 0, "machine1: `up diffusion-planner` exits 0", repr(r))
    check([c["verb"] for c in calls] == ["start", "smoke"], "up runs ttserve start then smoke", str([c["verb"] for c in calls]))
    if len(calls) == 2:
        s, sm = calls
        check(s["argv"] == ["start", "diffusion-planner-p150", "default", "--wait", "1500", "--attach-net", "ttaw"],
              "start argv: start diffusion-planner-p150 default --wait 1500 --attach-net ttaw", str(s["argv"]))
        check(sm["argv"] == ["smoke", "diffusion-planner-p150", "default", "-n", "1"], "smoke argv: smoke diffusion-planner-p150 default -n 1", str(sm["argv"]))
        check(s["env"]["TTSERVE_DEVICE_ID"] == "0" and s["env"]["TTSERVE_PORT"] == "20000",
              "TTSERVE_DEVICE_ID and TTSERVE_PORT come from the layout (the caller's values 7 and 1234 are overridden)", str(s["env"]))
        check(s["env"]["TTAW_CHIP_LOCK"] == k.lock and sm["env"]["TTAW_CHIP_LOCK"] == k.lock, "TTAW_CHIP_LOCK is exactly the caller's lock file")
        check(s["env"]["TTSERVE_NS"] == "changh95" and s["env"]["TTSERVE_EXPECT_KMD"] == "2.11.0" and s["env"]["TTSERVE_EXPECT_FW"] == "19.15.0.0"
              and s["env"]["TTSERVE_BOOT_TIMEOUT"] == "1500", "TTSERVE_NS / EXPECT_KMD / EXPECT_FW / BOOT_TIMEOUT default from [host] when unset", str(s["env"]))
        check(s["env"]["TTSERVE_LOCK_WAIT"] is None, "TTSERVE_LOCK_WAIT is not set for up")
        check(s["argv0"] == os.path.join(k.stubs, "ttserve.sh"), "argv[0] is the ttserve path itself (no flock wrapper, no shell)", s["argv0"])
        held = [fd for c in calls for fd in c["fds"] if fd == k.lock or fd.endswith(".lock")]
        check(not held, "no open file descriptor of a ttserve call points at a lock file", str(held))
    k.reset()
    r = k.run("up", "diffusion-planner", env={"TTSERVE_EXPECT_KMD": "9.9.9", "TTSERVE_EXPECT_FW": "", "TTSERVE_NS": "mine"})
    s = start_call(k.ttserve())
    check(s["env"]["TTSERVE_EXPECT_KMD"] == "9.9.9" and s["env"]["TTSERVE_EXPECT_FW"] == "" and s["env"]["TTSERVE_NS"] == "mine",
          "a TTSERVE_EXPECT_KMD / EXPECT_FW / NS the caller set wins (an empty pin stays empty)", str(s["env"]))
    k.reset()
    r = k.run("up", "centerpoint:tiny", "--wait", "99", "--no-request")
    calls = k.ttserve()
    check(r.rc == 0 and [c["verb"] for c in calls] == ["start"] and calls[0]["argv"][:3] == ["start", "centerpoint-p150", "tiny"]
          and calls[0]["argv"][3:5] == ["--wait", "99"], "up MODEL:PROFILE --wait 99 --no-request: one start of that profile, no smoke", str(calls))
    # warm_requests (on a test ini with YOLOX 7, never on the shipped stopgap value): YOLOX gets -n 7, every other model -n 1;
    # --no-request sends none
    wenv = {"AUTOWARE_TT_CONFIG": warm_ini()}
    k.reset()
    r = k.run("up", "yolox", env=wenv)
    calls = k.ttserve()
    check(r.rc == 0 and [c["verb"] for c in calls] == ["start", "smoke"] and calls[-1]["argv"] == ["smoke", "yolox-p150", "clip6", "-n", WARM_TEST_N],
          "up yolox (test ini warm_requests = %s): one start, then ONE smoke call `smoke yolox-p150 clip6 -n %s`" % (WARM_TEST_N, WARM_TEST_N),
          str([c["argv"] for c in calls]))
    k.reset()
    r = k.run("up", "yolox", "--no-request", env=wenv)
    check(r.rc == 0 and [c["verb"] for c in k.ttserve()] == ["start"], "up yolox --no-request: no smoke at all", str([c["argv"] for c in k.ttserve()]))
    for spec, n in (("yolox", WARM_TEST_N), ("diffusion-planner", "1")):
        k.reset()
        r = k.run("up", spec, "--dry-run", env=wenv)
        argv_lines = [l.strip() for l in r.out.split("\n") if l.strip().startswith("argv:") and " smoke " in l]
        check(r.rc == 0 and k.ttserve() == [] and len(argv_lines) == 1 and argv_lines[0].endswith(" -n %s" % n),
              "up %s --dry-run prints the smoke argv with -n %s and calls nothing" % (spec, n), repr(r)[:600])
    k.reset()
    r = k.run("up", "yolox", "--no-request", "--dry-run", env=wenv)
    check(r.rc == 0 and "ttserve smoke" not in r.out and "[dry-run] ttserve start" in r.out, "up yolox --no-request --dry-run prints no smoke call", repr(r)[:400])
    # the harness path: `up yolox` on a YOLOX server that is ALREADY running sends no start, only the full smoke burst
    k.reset()
    k.ps(("tt-model-yolox-p150-clip6", "0"))
    r = k.run("up", "yolox", env=wenv)
    check(r.rc == 0 and "already up" in r.low and [c["argv"] for c in k.ttserve()] == [["smoke", "yolox-p150", "clip6", "-n", WARM_TEST_N]],
          "up yolox on a YOLOX server that is already up: no start, ONE smoke call with -n %s" % WARM_TEST_N, repr(r)[:500])
    k.ps()
    # several models in one `up` (qb2, concurrent): each gets its own count
    k.reset()
    r = k.run("--layout", "qb2", "up", "yolox", "centerpoint", "--allow-untested-chip", env=wenv)
    smokes = [(c["argv"][1], c["argv"][3:]) for c in k.ttserve() if c["verb"] == "smoke"]
    check(r.rc == 0 and smokes == [("yolox-p150", ["-n", WARM_TEST_N]), ("centerpoint-p150", ["-n", "1"])],
          "qb2: `up yolox centerpoint` sends -n %s to YOLOX and -n 1 to CenterPoint" % WARM_TEST_N, "%s\n%r" % (smokes, r))
    k.reset()
    r = k.run("up", "bev")
    check(r.rc == 0 and k.ttserve()[0]["argv"][:3] == ["start", "bevformer-p150", "accurate"], "up with the alias `bev` starts bevformer on its accurate profile")
    # qb2
    k.reset()
    r = k.run("--layout", "qb2", "up", "diffusion-planner")
    check(r.rc == 3 and "untested" in r.low and k.ttserve() == [], "qb2: chip 3 without --allow-untested-chip exits 3 ('untested') and starts nothing", repr(r))
    r = k.run("--layout", "qb2", "up", "diffusion-planner", "--allow-untested-chip")
    calls = k.ttserve()
    check(r.rc == 0 and calls and calls[0]["env"]["TTSERVE_DEVICE_ID"] == "3" and calls[0]["env"]["TTSERVE_PORT"] == "20003",
          "qb2: `up diffusion-planner --allow-untested-chip` uses device 3 and port 20003", str(calls[:1]))
    want = k.lock[:-len(".lock")] + ".chip3.lock"
    check(calls and calls[0]["env"]["TTAW_CHIP_LOCK"] == want, "qb2: chip 3 lock is <lock base>.chip3.lock", str(calls[0]["env"]["TTAW_CHIP_LOCK"] if calls else None))
    k.reset()
    r = k.run("--layout", "qb2", "up", "diffusion-planner", "--allow-untested-chip", env={"AUTOWARE_TT_LOCK_3": "/tmp/custom3.lock"})
    check(k.ttserve() and k.ttserve()[0]["env"]["TTAW_CHIP_LOCK"] == "/tmp/custom3.lock", "AUTOWARE_TT_LOCK_3 overrides the chip 3 lock")
    k.reset()
    r = k.run("--layout", "qb2", "up", "--allow-untested-chip", "--no-request")
    calls = k.ttserve()
    got = [(c["argv"][1], c["argv"][2], c["env"]["TTSERVE_DEVICE_ID"], c["env"]["TTSERVE_PORT"]) for c in calls if c["verb"] == "start"]
    check(r.rc == 0 and got == [("centerpoint-p150", "base", "0", "20000"), ("bevformer-p150", "accurate", "1", "20001"),
                                 ("yolox-p150", "clip6", "2", "20002"), ("diffusion-planner-p150", "default", "3", "20003")],
          "qb2: `up` with no model starts the enabled set in chip order, each on its own chip and port", str(got))
    locks = set(c["env"]["TTAW_CHIP_LOCK"] for c in calls)
    check(len(locks) == 4 and k.lock in locks, "qb2: four different lock files, chip 0 on the caller's lock", str(locks))
    k.reset()
    r = k.run("--layout", "qb2", "plan")
    check(r.rc == 0 and k.ttserve() == [], "plan makes no ttserve call")


def sec_warm_per_call():
    k = Kit("warm1")
    build_cache(k, "centerpoint")
    r = k.run("warm", "centerpoint")
    calls = k.ttserve()
    seq = [(c["verb"], c["argv"][1], c["argv"][2]) for c in calls]
    check(r.rc == 0 and seq == [("start", "centerpoint-p150", "base"), ("smoke", "centerpoint-p150", "base"), ("stop", "centerpoint-p150", "base"),
                                 ("start", "centerpoint-p150", "tiny"), ("smoke", "centerpoint-p150", "tiny"), ("stop", "centerpoint-p150", "tiny")],
          "warm centerpoint: base then tiny, each start -> smoke -> stop", "%s\n%r" % (seq, r))
    check(all(c["env"]["TTSERVE_LOCK_WAIT"] == "20" for c in calls), "warm passes TTSERVE_LOCK_WAIT=20 (warm_lock_wait_s) on every call")
    st = [c for c in calls if c["verb"] == "start"]
    check(all(c["argv"][3:] == ["--wait", "1500", "--attach-net", "ttaw"] for c in st), "warm start waits boot_timeout_s and attaches the network")
    check(all(c["env"]["TTSERVE_DEVICE_ID"] == "0" and c["env"]["TTSERVE_PORT"] == "20000" for c in calls), "warm calls use the layout chip and port")
    check([c["argv"][-2:] for c in calls if c["verb"] == "smoke"] == [["-n", "1"], ["-n", "1"]], "the warm-up request is `smoke -n 1`")
    kw = Kit("warm_yolox")
    r = kw.run("warm", "yolox", env={"AUTOWARE_TT_CONFIG": warm_ini()})
    check(r.rc == 0 and [(c["verb"], c["argv"][3:]) for c in kw.ttserve() if c["verb"] == "smoke"] == [("smoke", ["-n", "1"])],
          "warm yolox still sends `smoke -n 1` with warm_requests = %s in the ini (up and switch only: warm stops the server right after)"
          % WARM_TEST_N, "%s\n%r" % ([c["argv"] for c in kw.ttserve()], r))
    rec = os.path.join(k.stamps, "centerpoint-p150.json")
    check(os.path.isfile(rec) and sorted(json.loads(read(rec))["profiles"]) == ["base", "tiny"] and json.loads(read(rec))["source"] == "warm",
          "warm wrote a source=warm record with both profiles under the temp stamp dir", str(os.listdir(k.stamps)))
    check(os.listdir(k.stamps) == ["centerpoint-p150.json"], "nothing else is written to the stamp dir")
    check(not [c for c in k.docker() if c["forbidden"]], "warm calls no docker subcommand beyond the read-only set and network create")
    k.reset()
    r = k.run("warm", "bevformer", "--lock-wait", "5", "--no-request")
    calls = k.ttserve()
    check([(c["verb"], c["argv"][2]) for c in calls] == [("start", "accurate"), ("stop", "accurate"), ("start", "fast"), ("stop", "fast")]
          and all(c["env"]["TTSERVE_LOCK_WAIT"] == "5" for c in calls), "warm bevformer --lock-wait 5 --no-request: accurate then fast, no smoke, lock wait 5",
          str([(c["verb"], c["argv"][2], c["env"]["TTSERVE_LOCK_WAIT"]) for c in calls]))
    k.reset()
    r = k.run("warm", "--no-request")
    order = [(c["argv"][1], c["argv"][2]) for c in k.ttserve() if c["verb"] == "start"]
    check(order == [("diffusion-planner-p150", "default"), ("centerpoint-p150", "base"), ("centerpoint-p150", "tiny"), ("yolox-p150", "clip6"),
                    ("bevdet-p150", "default"), ("bevformer-p150", "accurate"), ("bevformer-p150", "fast")],
          "warm with no model boots every warm profile of every model in chip, ini and profile order", str(order))
    k.reset()
    k.ps(("tt-model-yolox-p150-clip6", "0"))
    r = k.run("warm", "centerpoint")
    check(r.rc == 3 and k.ttserve() == [] and "yolox" in r.low, "warm refuses (3) while any tt-model-* container runs, and starts nothing", repr(r))
    k.ps()
    k.reset()
    r = k.run("warm", "--dry-run")
    check(r.rc == 0 and k.ttserve() == [] and "[dry-run]" in r.text and "TTSERVE_LOCK_WAIT=20" in r.text, "warm --dry-run prints the env and argv and calls nothing", repr(r)[:600])
    # the estimate: one figure per warm profile, summed (the old whole-package figure repeated per profile gave 507 s)
    ke = Kit("warmest")       # no JIT cache at all: every boot is expected to be COLD
    r = ke.run("warm", "--dry-run", cwd=REPO)
    check("estimate if every JIT cache were empty: about 361 s (about 6 min)" in r.text and "507" not in r.text,
          "warm --dry-run prints one total: 361 s, about 6 minutes, the sum of the seven per-boot figures", repr(r)[:500])
    est_lines = [l for l in r.out.split("\n") if "estimate for this boot with an empty cache" in l]
    check(len(est_lines) == 7 and [re.search(r"about (\d+) s", l).group(1) for l in est_lines] == ["120", "30", "18", "55", "52", "54", "32"],
          "on empty caches each boot line carries its own profile's figure (120 30 18 55 52 54 32)", "\n".join(est_lines))
    r = ke.run("warm", "centerpoint", "--dry-run")
    check("about 48 s (about 1 min)" in r.text, "warm centerpoint --dry-run: 30 + 18 = 48 s", repr(r)[:400])
    r = k.run("warm", "--dry-run")      # centerpoint's cache exists here: its two boots are WARM, so no per-boot estimate; the total stays
    check("about 361 s" in r.text and len([l for l in r.out.split("\n") if "estimate for this boot" in l]) == 5, "a warm cache has no per-boot estimate, the total line still says 'if every JIT cache were empty'")
    # a running server: a dry run says so where the reader looks, then still lists the plan, and exits 3
    k.reset()
    k.ps((PLANNER_C, "0"))
    r = k.run("warm", "centerpoint", "--dry-run")
    lines = r.text.split("\n")
    first_refusal = next((i for i, l in enumerate(lines) if "WOULD BE REFUSED" in l), -1)
    first_plan = next((i for i, l in enumerate(lines) if "warm plan for layout" in l), -1)
    check(r.rc == 3 and k.ttserve() == [] and 0 <= first_refusal < first_plan and PLANNER_C in lines[first_refusal]
          and "a real run would be refused now" in r.text and "[dry-run] ttserve start" in r.text,
          "warm --dry-run while a tt-model-* container runs: WOULD BE REFUSED before the plan, the plan, exit 3, nothing called", repr(r)[:700])
    k.ps()
    # an unwritable warm-record directory is refused before the first boot (a boot would lose its measurement)
    if os.geteuid() == 0:
        skip("warm with an unwritable record directory", "running as root: permissions do not apply")
    else:
        ro = os.path.join(k.root, "ro_stamps")
        os.makedirs(ro, exist_ok=True)
        os.chmod(ro, 0o555)
        try:
            k.reset()
            r = k.run("warm", "centerpoint", env={"TTAW_STAMP_DIR": ro})
            check(r.rc == 3 and k.ttserve() == [] and "warm cannot record its result" in r.text and "TTAW_STAMP_DIR" in r.text and "Traceback" not in r.text,
                  "warm with a read-only record directory: refused (3) before ttserve start, one clear message naming TTAW_STAMP_DIR, no traceback", repr(r)[:600])
            check(r.rc == 3 and k.ttserve() == [] and "warm cannot record its result" in r.text and "Traceback" not in r.text and not any(c["argv"][:2] == ["network", "create"] for c in k.docker()),
                  "the refusal comes before anything is changed: no ttserve call, no docker network create", repr(r)[:600])
            k.reset()
            r = k.run("warm", "centerpoint", "--dry-run", env={"TTAW_STAMP_DIR": ro})
            check(r.rc == 3 and k.ttserve() == [] and "WOULD BE REFUSED: warm cannot record its result" in r.text and os.listdir(ro) == [],
                  "warm --dry-run with a read-only record directory: WOULD BE REFUSED, exit 3, nothing written", repr(r)[:600])
        finally:
            os.chmod(ro, 0o755)
    # a failing start: one graceful stop, exit 4
    k.reset()
    r = k.run("warm", "centerpoint", env={"STUB_TTSERVE_RC_START": "1", "STUB_TTSERVE_OUT_START": "boot failed"})
    verbs = [c["verb"] for c in k.ttserve()]
    check(r.rc == 4 and verbs == ["start", "stop"], "warm: a failed start runs ONE graceful stop and exits 4 (never anything harder)", "%s\n%r" % (verbs, r))
    check(not [c for c in k.docker() if c["argv"][0] in ("kill", "stop", "rm")], "warm never calls docker stop, kill or rm")
    k.reset()
    r = k.run("warm", "centerpoint", env={"STUB_TTSERVE_RC_SMOKE": "1"})
    verbs = [c["verb"] for c in k.ttserve()]
    check(r.rc == 4 and verbs == ["start", "smoke", "stop"], "warm: a failed warm-up request runs one graceful stop and exits 4", str(verbs))


def sec_down_status():
    k = Kit("down1")
    k.ps((PLANNER_C, "0"))
    k.state(PLANNER_C, device=0, port=20042)
    r = k.run("down", "diffusion-planner")
    calls = k.ttserve()
    check(r.rc == 0 and [c["verb"] for c in calls] == ["stop"] and calls[0]["argv"] == ["stop", "diffusion-planner-p150", "default"],
          "down: one `ttserve stop` and nothing else", "%s\n%r" % (calls, r))
    check(calls and calls[0]["env"]["TTSERVE_PORT"] == "20042" and calls[0]["env"]["TTSERVE_DEVICE_ID"] == "0",
          "down stops with the incumbent's OWN recorded device and port (state file: 20042)", str(calls[:1]))
    check(not [c for c in k.docker() if c["argv"][0] in ("stop", "kill", "rm", "restart")] and not k.docker_bad(), "down never calls docker stop or kill")
    k.reset()
    k.ps((PLANNER_C, "0"))
    k.state(PLANNER_C, device=0, port=20042)
    r = k.run("down", "--all")
    check(r.rc == 0 and [c["verb"] for c in k.ttserve()] == ["stop"], "down --all stops the running container that has a live state file")
    k.reset()
    r = k.run("down", "centerpoint")
    check(r.rc == 0 and "not running" in r.low and k.ttserve() == [], "down of a model that is not running: 'not running', exit 0, no call", repr(r))
    k.reset()
    os.unlink(os.path.join(k.ttaw, "run", "ttserve", PLANNER_C + ".state"))
    r = k.run("down", "diffusion-planner")
    check(r.rc == 3 and k.ttserve() == [], "down: a running container WITHOUT a state file exits 3 and is not touched", repr(r))
    k.reset()
    k.ps(("tt-model-mystery-p150-x", "0"))
    r = k.run("down", "--all")
    check(r.rc == 3 and k.ttserve() == [], "down --all: a running container the ini does not know exits 3 and is not touched", repr(r))
    k.reset()
    k.ps((PLANNER_C, "0"))
    k.state(PLANNER_C, phase="exited", device=0, port=20042, pid=DEAD_PID)
    r = k.run("down", "diffusion-planner")
    check(r.rc == 3 and k.ttserve() == [], "down: a state file that says exited with no live holder means not our server (3)", repr(r))
    k.reset()
    k.ps()
    r = k.run("down", "diffusion-planner", "--dry-run")
    check(r.rc == 0 and "not running" in r.low and k.ttserve() == [], "down --dry-run (nothing running) says 'not running' and calls nothing", repr(r))
    k.ps((PLANNER_C, "0"))
    k.state(PLANNER_C, device=0, port=20042)
    r = k.run("down", "diffusion-planner", "--dry-run")
    check(r.rc == 0 and k.ttserve() == [] and "[dry-run]" in r.text and "TTSERVE_PORT=20042" in r.text,
          "down --dry-run with a live server prints the stop call (with the recorded port) and calls nothing", repr(r)[:500])

    # status
    s = Kit("status1")
    h = Health()
    try:
        s.state(PLANNER_C, phase="ready", device=0, port=h.port)
        quiet = free_port()
        s.state("tt-model-centerpoint-p150-tiny", phase="exited", device=0, port=quiet, pid=DEAD_PID)
        r = s.run("--set", "port.diffusion-planner=%d" % h.port, "--set", "port.centerpoint=%d" % quiet, "status")
        calls = s.ttserve()
        check(r.rc == 0 and sorted((c["verb"], c["argv"][1], c["argv"][2]) for c in calls) ==
              [("status", "centerpoint-p150", "tiny"), ("status", "diffusion-planner-p150", "default")],
              "status calls `ttserve status <pkg> <profile>` once per target that has a state file, never a bare status", "%s\n%r" % (calls, r))
        ports = dict((c["argv"][1], c["env"]["TTSERVE_PORT"]) for c in calls)
        check(ports.get("diffusion-planner-p150") == str(h.port) and ports.get("centerpoint-p150") == str(quiet),
              "each status call carries THAT target's own TTSERVE_PORT", str(ports))
        check(re.search(r"diffusion-planner\s+default\s+0\s+%d\s+ready\s+ok" % h.port, r.out) is not None, "the table shows phase ready and /health ok for the live one", r.out)
        check(re.search(r"centerpoint\s+tiny\s+0\s+%d\s+exited\s+down" % quiet, r.out) is not None, "and /health down for the one nobody serves", r.out)
        s.reset()
        r = s.run("--set", "port.diffusion-planner=%d" % h.port, "--set", "port.centerpoint=%d" % quiet, "--json", "status")
        try:
            data = json.loads(r.out)
        except ValueError:
            data = {}
        rows = data.get("rows") or []
        check(set(data) >= {"layout", "rows", "notes"} and rows and set(rows[0]) >= {"model", "profile", "chip", "port", "phase", "health", "container"},
              "status --json: layout, rows (model profile chip port phase health container), notes", r.out[:300])
        s.reset()
        r = s.run("status", "yolox")
        check(r.rc == 0 and s.ttserve() == [] and "no ttserve state file" in r.low, "status of a model without a state file: says so, calls nothing", repr(r))
        s.reset()
        r = s.run("--set", "port.diffusion-planner=%d" % h.port, "status", "diffusion-planner",
                  env={"STUB_TTSERVE_RC_STATUS": "3", "STUB_TTSERVE_OUT_STATUS": "!!! ORPHAN: %s is RUNNING but its lock-holder is dead; recover with stop" % PLANNER_C})
        check(r.rc == 3 and "ORPHAN" in r.text, "an ORPHAN answer of ttserve status exits 3 and prints the recovery hint", repr(r))
    finally:
        h.close()


# ================================================================================================ 3. refusals and mapping
def sec_refusals():
    k = Kit("refuse")
    check(k.run("up").rc == 2, "machine1: `up` with no model exits 2")
    r = k.run("up")
    check("name a model" in r.low and k.ttserve() == [], "the message tells you to name a model", repr(r))
    check(k.run("up", "all").rc == 2, "`up all` exits 2 (all is not a model)")
    check(k.run("up", "nomodel").rc == 2 and k.run("url", "nomodel").rc == 2, "an unknown model exits 2")
    check(k.run("frobnicate").rc == 2, "an unknown verb exits 2")
    check(k.run().rc == 2, "no verb exits 2")
    check(k.run("up", "centerpoint", "--bogus").rc == 2, "an unknown flag exits 2")
    check(k.run("doctor", "--only", "nonsense").rc == 2, "an invalid option value exits 2")
    check(k.run("--layout", "nolayout", "plan").rc == 2, "an unknown layout exits 2")
    check(k.run("--set", "bogus", "plan").rc == 2 and k.run("--set", "chip.nomodel=1", "plan").rc == 2, "a bad --set exits 2")
    check(k.run("--config", os.path.join(k.root, "none.ini"), "plan").rc == 2, "a missing --config file exits 2")
    check(k.run("--set", "port.yolox=20000", "--layout", "qb2", "plan").rc == 2, "a layout invariant violation (two chips on one port) exits 2")
    check(k.run("up", "centerpoint", "--", "x").rc == 2, "arguments after `--` are refused outside launch (2)")
    check(k.run("up", "centerpoint", "--layout").rc == 2, "a global option without its value exits 2")
    check(k.ttserve() == [], "none of the refusals reached ttserve")
    # busy chip
    k.reset()
    k.ps((PLANNER_C, "0"))
    r = k.run("up", "centerpoint")
    check(r.rc == 3 and "switch" in r.low and k.ttserve() == [], "machine1: a start while another server runs exits 3 with the 'use switch' hint", repr(r))
    k.ps((CP_BASE_C, "0"))
    r = k.run("--layout", "qb2", "up", "centerpoint:tiny", "--allow-untested-chip")
    check(r.rc == 3 and "switch" in r.low and k.ttserve() == [], "qb2: a second server on a busy chip exits 3 with the 'use switch' hint", repr(r))
    k.ps((CP_BASE_C, "0"))
    k.reset()
    r = k.run("up", "centerpoint")
    check(r.rc == 0 and "already up" in r.low and [c["verb"] for c in k.ttserve()] == ["smoke"], "the same container already up: 'already up', no start, still one smoke", repr(r))
    k.reset()
    r = k.run("up", "centerpoint", "--no-request")
    check(r.rc == 0 and k.ttserve() == [], "already up with --no-request: nothing is called")
    k.ps()
    # ttserve exit mapping
    for rc, text, want, label in ((1, "pre-flight failed: the chip is busy", 3, "exit 1 with 'pre-flight failed'"), (1, "docker run failed", 4, "exit 1 without that text"),
                                  (2, "gave up waiting", 4, "exit 2"), (4, "READY but attach failed", 4, "exit 4"), (5, "weird", 4, "exit 5")):
        k.reset()
        r = k.run("up", "diffusion-planner", env={"STUB_TTSERVE_RC_START": str(rc), "STUB_TTSERVE_OUT_START": text})
        check(r.rc == want, "ttserve start %s maps to CLI exit %d" % (label, want), repr(r))
        check([c["verb"] for c in k.ttserve()] == ["start"], "after a failed start there is no smoke and no stop (%s)" % label, str([c["verb"] for c in k.ttserve()]))
    r = k.run("up", "diffusion-planner", env={"STUB_TTSERVE_RC_START": "4", "STUB_TTSERVE_OUT_START": "net attach failed"})
    check("ready" in r.low and "attach" in r.low, "exit 4 keeps the 'READY but the network attach failed' note", repr(r))
    k.reset()
    k.ps((CP_BASE_C, "0"))
    r = k.run("--layout", "qb2", "up", "bevformer", "--allow-untested-chip", env={"STUB_TTSERVE_RC_START": "1", "STUB_TTSERVE_OUT_START": "pre-flight failed: another tt-model-* container is running"})
    check(r.rc == 3 and "known blocker" in r.low, "a pre-flight refusal next to a running second server prints the known-blocker hint", repr(r))
    k.ps()
    k.reset()
    r = k.run("up", "diffusion-planner", env={"STUB_TTSERVE_RC_SMOKE": "1"})
    check(r.rc == 1 and [c["verb"] for c in k.ttserve()] == ["start", "smoke"], "a failed smoke request exits 1 and leaves the server as it is (no stop)", repr(r))
    # docker network
    k.reset()
    r = k.run("up", "diffusion-planner", env={"STUB_NET": "missing"})
    dk = k.docker()
    check(r.rc == 0 and ["network", "create", "ttaw"] in [c["argv"] for c in dk], "network 'ttaw' missing: `docker network create ttaw`, then the start proceeds", repr(r))
    check(not [c for c in dk if c["forbidden"]] and [c["verb"] for c in k.ttserve()] == ["start", "smoke"], "and nothing else was forbidden")
    k.reset()
    r = k.run("--set", "host.network=othernet", "up", "diffusion-planner", env={"STUB_NET": "missing"})
    check(r.rc == 3 and k.ttserve() == [] and not any(c["argv"][:2] == ["network", "create"] for c in k.docker()),
          "a missing network whose name does not start with 'ttaw' exits 3 and is not created", repr(r))
    # unreachable server tool
    r = k.run("up", "diffusion-planner", env={"AUTOWARE_TT_TTSERVE": os.path.join(k.root, "nothere.sh")})
    check(r.rc == 2, "a missing ttserve.sh exits 2")
    r = k.run("up", "diffusion-planner", env={"STUB_DOCKER_SHIM": "1"})
    check(r.rc == 3 and k.ttserve() == [], "`up` refuses (3) when docker is the podman shim: it cannot tell what is running", repr(r))


def sec_switch():
    k = Kit("switch1")
    # no state file
    k.ps((PLANNER_C, "0"))
    r = k.run("switch", "centerpoint", "--yes")
    check(r.rc == 3 and k.ttserve() == [] and "not our server" in r.low, "switch: an incumbent without a state file exits 3 (not our server), nothing stopped", repr(r))
    k.reset()
    k.ps(("tt-model-mystery-p150-x", "0"))
    r = k.run("switch", "centerpoint", "--yes")
    check(r.rc == 3 and k.ttserve() == [], "switch: an incumbent with a container name the ini does not know exits 3", repr(r))
    k.reset()
    k.ps((CP_BASE_C, "0"))
    r = k.run("switch", "centerpoint", "--yes")
    check(r.rc == 0 and k.ttserve() == [] and "nothing to do" in r.low, "switch to the container that already runs is a no-op", repr(r))
    k.reset()
    k.ps((PLANNER_C, "0"))
    k.state(PLANNER_C, device=0, port=20055)
    r = k.run("switch", "centerpoint")
    check(r.rc == 3 and k.ttserve() == [] and "--yes" in r.text, "switch without --yes exits 3 and names --yes, nothing stopped", repr(r))
    r = k.run("switch", "centerpoint", env={"AUTOWARE_TT_ASSUME_YES": "1"})
    check(r.rc == 0 and [c["verb"] for c in k.ttserve()] == ["stop", "start", "smoke"], "AUTOWARE_TT_ASSUME_YES=1 counts as --yes", repr(r))
    k.reset()
    k.state(PLANNER_C, device=0, port=20055)     # the previous switch stopped it and dropped its record: a fresh server of ours
    r = k.run("switch", "centerpoint", "--yes")
    calls = k.ttserve()
    check(r.rc == 0 and [c["verb"] for c in calls] == ["stop", "start", "smoke"], "switch --yes: stop the incumbent, then start the target, then smoke", "%s\n%r" % ([c["verb"] for c in calls], r))
    if len(calls) == 3:
        check(calls[0]["argv"] == ["stop", "diffusion-planner-p150", "default"] and calls[0]["env"]["TTSERVE_PORT"] == "20055"
              and calls[0]["env"]["TTSERVE_DEVICE_ID"] == "0", "the stop uses the incumbent's own package/profile and its RECORDED port (20055)", str(calls[0]))
        check(calls[1]["argv"][:3] == ["start", "centerpoint-p150", "base"] and calls[1]["env"]["TTSERVE_PORT"] == "20000",
              "the start uses the target's own package, profile and layout port", str(calls[1]))
        check(calls[0]["env"]["TTAW_CHIP_LOCK"] == k.lock and calls[1]["env"]["TTAW_CHIP_LOCK"] == k.lock, "both calls hold the lock of chip 0")
    check(not [c for c in k.docker() if c["forbidden"]], "switch calls no forbidden docker subcommand")
    # the network is checked before anything is stopped
    k.reset()
    k.state(PLANNER_C, device=0, port=20055)
    r = k.run("--set", "host.network=othernet", "switch", "centerpoint", "--yes", env={"STUB_NET": "missing"})
    check(r.rc == 3 and k.ttserve() == [] and "nothing was stopped" in r.low, "switch: a missing, non-'ttaw' network exits 3 BEFORE the incumbent is stopped", repr(r))
    k.reset()
    k.state(PLANNER_C, device=0, port=20055)
    r = k.run("switch", "centerpoint", "--yes", env={"STUB_NET": "missing"})
    dk = [c["argv"] for c in k.docker()]
    check(r.rc == 0 and ["network", "create", "ttaw"] in dk and [c["verb"] for c in k.ttserve()] == ["stop", "start", "smoke"],
          "switch: a missing 'ttaw' network is created, then the incumbent is replaced")
    k.reset()
    k.state(PLANNER_C, device=0, port=20055)
    r = k.run("switch", "centerpoint", "--yes", env={"STUB_TTSERVE_RC_START": "1", "STUB_TTSERVE_OUT_START": "pre-flight failed: busy"})
    check(r.rc == 3 and "already stopped" in r.low, "switch: a pre-flight refusal after the stop is reported with 'already stopped' and a way back", repr(r))
    check("when the start of %s was refused" % CP_BASE_C in r.text and "before this refusal" not in r.text and "up diffusion-planner:default" in r.text,
          "the warning names the refusal of the new server and the command that brings the old one back", repr(r)[:600])
    k.reset()
    k.state(PLANNER_C, device=0, port=20055)
    r = k.run("switch", "centerpoint", "--yes", env={"STUB_TTSERVE_RC_START": "2", "STUB_TTSERVE_OUT_START": "gave up waiting for READY"})
    check(r.rc == 4 and "already stopped" in r.low and "when the start of %s failed" % CP_BASE_C in r.text and "refus" not in r.text.split("WARNING")[-1].lower(),
          "switch: a start that FAILED (exit 4) after the stop says 'failed', not 'refused'", repr(r)[:600])
    k.reset()
    k.state(PLANNER_C, device=0, port=20055)
    r = k.run("switch", "centerpoint", "--yes", env={"STUB_TTSERVE_RC_STOP": "1"})
    check(r.rc == 1 and [c["verb"] for c in k.ttserve()] == ["stop"], "switch: when the stop fails nothing is started (exit 1)", repr(r))
    k.reset()
    k.ps()
    r = k.run("switch", "centerpoint")
    check(r.rc == 0 and [c["verb"] for c in k.ttserve()] == ["start", "smoke"], "switch onto a free chip is a plain up (no --yes needed)", repr(r))
    k.reset()
    k.ps((PLANNER_C, "0"))
    k.state(PLANNER_C, device=0, port=20055)
    r = k.run("switch", "centerpoint", "--dry-run")
    check(r.rc == 0 and k.ttserve() == [] and "[dry-run]" in r.text, "switch --dry-run prints the stop and start calls and calls nothing", repr(r)[:500])
    # warm_requests (test ini, YOLOX 7): switch sends the same smoke requests as up (YOLOX 7, every other model 1); --no-request none
    wenv = {"AUTOWARE_TT_CONFIG": warm_ini()}
    for spec, n in (("yolox", WARM_TEST_N), ("centerpoint", "1")):
        r = k.run("switch", spec, "--dry-run", env=wenv)
        argv_lines = [l.strip() for l in r.out.split("\n") if l.strip().startswith("argv:") and " smoke " in l]
        check(r.rc == 0 and k.ttserve() == [] and len(argv_lines) == 1 and argv_lines[0].endswith(" -n %s" % n),
              "switch %s --dry-run prints the smoke argv with -n %s and calls nothing" % (spec, n), repr(r)[:600])
    r = k.run("switch", "yolox", "--yes", env=wenv)
    calls = k.ttserve()
    check(r.rc == 0 and [c["verb"] for c in calls] == ["stop", "start", "smoke"]
          and calls[-1]["argv"] == ["smoke", "yolox-p150", "clip6", "-n", WARM_TEST_N],
          "switch yolox --yes: stop, start, then ONE smoke call with -n %s" % WARM_TEST_N, "%s\n%r" % ([c["argv"] for c in calls], r))
    k.reset()
    k.state(PLANNER_C, device=0, port=20055)
    r = k.run("switch", "yolox", "--yes", "--no-request", env=wenv)
    check(r.rc == 0 and [c["verb"] for c in k.ttserve()] == ["stop", "start"], "switch yolox --yes --no-request: stop and start, no smoke",
          str([c["argv"] for c in k.ttserve()]))
    # qb2: only the incumbent of the target's own chip is stopped
    k.reset()
    k.ps((CP_BASE_C, "0"), (PLANNER_C, "3"))
    k.state(CP_BASE_C, device=0, port=20000)
    k.state(PLANNER_C, device=3, port=20003)
    r = k.run("--layout", "qb2", "switch", "centerpoint:tiny", "--yes")
    calls = k.ttserve()
    check(r.rc == 0 and [(c["verb"], c["argv"][1], c["argv"][2]) for c in calls] == [("stop", "centerpoint-p150", "base"), ("start", "centerpoint-p150", "tiny"),
                                                                                  ("smoke", "centerpoint-p150", "tiny")],
          "qb2: switch stops only the server on the target's chip (the planner on chip 3 keeps running), then starts the target",
          "%s\n%r" % ([(c["verb"], c["argv"][1]) for c in calls], r))
    k.reset()
    r = k.run("--layout", "qb2", "switch", "yolox", "--yes")
    check(r.rc == 3 and "untested" in r.low and k.ttserve() == [], "qb2: switch onto chip 2 needs --allow-untested-chip too", repr(r)[:300])
    r = k.run("--layout", "qb2", "switch", "yolox", "--yes", "--allow-untested-chip")
    check(r.rc == 0 and [(c["verb"], c["argv"][1]) for c in k.ttserve()] == [("start", "yolox-p150"), ("smoke", "yolox-p150")],
          "qb2: switching to a free chip is a plain start; the running servers on chips 0 and 3 are untouched", repr(r)[:300])


# ================================================================================================ 3b. who started the server
def sec_ownership():
    """down and switch stop only a server that `up` or `switch` of this tool spawned (a record matched against the
    t_spawn of the ttserve state file); a server someone else started (the owner's) needs --include-foreign."""
    k = Kit("owner1")
    state_dir = os.path.join(k.ttaw, "run", "ttserve")
    os.makedirs(state_dir, exist_ok=True)
    # a foreign server (a state file, no record): refused by down MODEL and switch, left alone by down --all
    k.ps((PLANNER_C, "0"))
    k.state(PLANNER_C, device=0, port=20000, mine=False)
    r = k.run("down", "diffusion-planner")
    check(r.rc == 3 and k.ttserve() == [] and "not started by this tool" in r.low and "--include-foreign" in r.text,
          "down MODEL: a server this tool did not start exits 3, names --include-foreign, nothing stopped", repr(r)[:500])
    r = k.run("down", "--all")
    check(r.rc == 0 and k.ttserve() == [] and "left running" in r.low and PLANNER_C in r.text,
          "down --all: a foreign server is left running and listed (exit 0, nothing stopped)", repr(r)[:500])
    r = k.run("--json", "status")
    try:
        rows = json.loads(r.out).get("rows") or []
    except ValueError:
        rows = []
    check(rows and rows[0].get("started_by_this_tool") is False and "not started by this tool" in r.low,
          "status: a running server this tool did not start is flagged (note and started_by_this_tool=false in --json)", r.text[:400])
    k.reset()
    r = k.run("switch", "centerpoint", "--yes")
    check(r.rc == 3 and k.ttserve() == [] and "not started by this tool" in r.low and "--include-foreign" in r.text,
          "switch --yes: a foreign incumbent exits 3 and is not stopped (the owner's server on Machine 1)", repr(r)[:500])
    before = k.tree()
    r = k.run("switch", "centerpoint", "--dry-run")
    check(r.rc == 3 and k.ttserve() == [] and k.tree() == before, "switch --dry-run shows the same refusal and writes nothing", repr(r)[:300])
    # --include-foreign is the explicit way
    r = k.run("down", "diffusion-planner", "--include-foreign")
    check(r.rc == 0 and [c["verb"] for c in k.ttserve()] == ["stop"] and "not started by this tool" in r.low,
          "down MODEL --include-foreign stops it (graceful stop) and says it was foreign", repr(r)[:500])
    k.reset()
    k.state(PLANNER_C, device=0, port=20000, mine=False)
    r = k.run("switch", "centerpoint", "--yes", "--include-foreign")
    check(r.rc == 0 and [c["verb"] for c in k.ttserve()] == ["stop", "start", "smoke"] and "not started by this tool" in r.low,
          "switch --yes --include-foreign replaces a foreign incumbent and says so", repr(r)[:500])
    k.reset()
    k.state(PLANNER_C, device=0, port=20000, mine=False)
    r = k.run("down", "--all", "--include-foreign")
    check(r.rc == 0 and [c["verb"] for c in k.ttserve()] == ["stop"], "down --all --include-foreign stops a foreign server too", repr(r)[:300])
    # a record of an EARLIER start does not make a later start (by hand) ours
    k.reset()
    k.state(PLANNER_C, device=0, port=20000, mine="stale")
    r = k.run("down", "diffusion-planner")
    check(r.rc == 3 and k.ttserve() == [] and "earlier start" in r.low, "a record whose t_spawn differs from the state file's is refused (an earlier start)", repr(r)[:400])
    # ours: stopped, and the record goes with it
    k.reset()
    k.state(PLANNER_C, device=0, port=20000)
    r = k.run("--json", "status")
    try:
        rows = json.loads(r.out).get("rows") or []
    except ValueError:
        rows = []
    check(rows and rows[0].get("started_by_this_tool") is True and "not started by this tool" not in r.low,
          "status: a server of ours is not flagged (started_by_this_tool=true)", r.text[:400])
    k.reset()
    r = k.run("down", "diffusion-planner", "--dry-run")
    check(r.rc == 0 and k.ttserve() == [] and k.marker(PLANNER_C) is not None, "down --dry-run of our server calls nothing and keeps the record", repr(r)[:300])
    r = k.run("down", "diffusion-planner", env={"STUB_TTSERVE_RC_STOP": "1"})
    check(r.rc == 1 and k.marker(PLANNER_C) is not None, "a failed stop keeps the record (the server may still run)", repr(r)[:300])
    k.reset()
    r = k.run("down", "diffusion-planner")
    check(r.rc == 0 and [c["verb"] for c in k.ttserve()] == ["stop"] and k.marker(PLANNER_C) is None and "left running" not in r.low,
          "down of our own server stops it and removes the record", repr(r)[:300])
    # qb2: down --all stops ours and leaves the foreign one
    k.reset()
    k.ps((CP_BASE_C, "0"), (PLANNER_C, "3"))
    k.state(CP_BASE_C, device=0, port=20000)
    k.state(PLANNER_C, device=3, port=20003, mine=False)
    r = k.run("--layout", "qb2", "down", "--all")
    calls = k.ttserve()
    check(r.rc == 0 and [(c["verb"], c["argv"][1], c["argv"][2]) for c in calls] == [("stop", "centerpoint-p150", "base")]
          and "left running" in r.low and "diffusion-planner" in r.text,
          "qb2: down --all stops the server of ours and leaves the foreign one running, listed", ("%s\n%r" % (calls, r))[:600])
    # an unknown container and one without a state file still end down --all with exit 3 (unchanged)
    k.reset()
    k.ps(("tt-model-mystery-p150-x", "0"))
    r = k.run("down", "--all")
    check(r.rc == 3 and k.ttserve() == [], "down --all: an unknown container still exits 3", repr(r)[:300])

    # up writes the record only when ttserve really spawned a holder (a new t_spawn in the state file)
    k2 = Kit("owner2")
    sdir = os.path.join(k2.ttaw, "run", "ttserve")
    os.makedirs(sdir, exist_ok=True)
    k2.ps()
    env = {"STUB_TTSERVE_STATE_DIR": sdir}
    r = k2.run("up", "diffusion-planner", env=env)
    rec = k2.marker(PLANNER_C)
    st = read(os.path.join(sdir, PLANNER_C + ".state")) if os.path.isfile(os.path.join(sdir, PLANNER_C + ".state")) else ""
    spawn = re.search(r"^t_spawn=(.*)$", st, re.M)
    check(r.rc == 0 and rec and spawn and rec.get("t_spawn") == spawn.group(1) and rec.get("container") == PLANNER_C,
          "up: after a start that spawned a holder, the record names the container and the t_spawn of the state file", "%r\n%s\n%s" % (r, rec, st))
    k2.ps((PLANNER_C, "0"))
    k2.reset()
    r = k2.run("down", "diffusion-planner")
    check(r.rc == 0 and [c["verb"] for c in k2.ttserve()] == ["stop"] and k2.marker(PLANNER_C) is None, "up then down: the server `up` started is stopped by `down`", repr(r)[:300])
    # the same server started again by someone else (a new t_spawn) is no longer ours
    k2.reset()
    k2.state(PLANNER_C, device=0, port=20000, mine=False, spawn="1796000000.5")
    write(os.path.join(k2.ttaw, "run", "autoware_tt", "started", PLANNER_C + ".json"), json.dumps({"container": PLANNER_C, "t_spawn": "1795000000.123456789"}))
    r = k2.run("down", "diffusion-planner")
    check(r.rc == 3 and k2.ttserve() == [], "a restart by hand (new t_spawn) after our record makes the server foreign", repr(r)[:300])
    # `up` of a server that already runs (not ours) writes no record; a refused start writes none either
    k3 = Kit("owner3")
    k3.ps((PLANNER_C, "0"))
    k3.state(PLANNER_C, device=0, port=20000, mine=False)
    r = k3.run("up", "diffusion-planner", env={"STUB_TTSERVE_STATE_DIR": os.path.join(k3.ttaw, "run", "ttserve")})
    check(r.rc == 0 and [c["verb"] for c in k3.ttserve()] == ["smoke"] and k3.marker(PLANNER_C) is None,
          "up of a server that is already up (not ours) sends only the smoke request and writes no record", repr(r)[:400])
    k3.ps()
    k3.reset()
    r = k3.run("up", "diffusion-planner", env={"STUB_TTSERVE_RC_START": "1", "STUB_TTSERVE_OUT_START": "pre-flight failed: busy"})
    check(r.rc == 3 and k3.marker(PLANNER_C) is None, "up refused by the pre-flight (no new t_spawn) writes no record", repr(r)[:300])
    before = k3.tree()
    r = k3.run("up", "diffusion-planner", "--dry-run", env={"STUB_TTSERVE_STATE_DIR": os.path.join(k3.ttaw, "run", "ttserve")})
    check(r.rc == 0 and k3.marker(PLANNER_C) is None and k3.tree() == before, "up --dry-run writes no record", repr(r)[:300])
    # a boot that fails after the spawn still left a server of ours behind: it is recorded (down can stop it)
    k4 = Kit("owner4")
    k4.ps()
    os.makedirs(os.path.join(k4.ttaw, "run", "ttserve"), exist_ok=True)
    r = k4.run("up", "diffusion-planner", env={"STUB_TTSERVE_STATE_DIR": os.path.join(k4.ttaw, "run", "ttserve"),
                                               "STUB_TTSERVE_RC_START": "2", "STUB_TTSERVE_OUT_START": "gave up waiting"})
    check(r.rc == 4 and k4.marker(PLANNER_C) is not None, "up that timed out after the spawn (exit 4) still records the server as ours", repr(r)[:300])


# ================================================================================================ 4. launch
def sec_launch():
    k = Kit("launch1")
    r = k.run("launch", "planning", "--backend", "tensorrt", "--dry-run")
    check(r.rc == 0 and "run_planning_sim.sh --backend tensorrt" in r.text and k.delegate() == [], "launch planning --dry-run prints the delegate command and starts nothing", repr(r))
    r = k.run("launch", "planning", "--backend", "tt", "--dry-run")
    check(r.rc == 0 and "--backend tt --tt-url http://tt-model-diffusion-planner-p150-default:20000" in r.text, "launch planning --backend tt: --tt-url is the layout URL", repr(r))
    r = k.run("--layout", "qb2", "launch", "planning", "--backend", "tt", "--dry-run")
    check("--tt-url http://tt-model-diffusion-planner-p150-default:20003" in r.text, "qb2: the planner URL carries port 20003")
    r = k.run("launch", "logging", "--backend", "tt", "--profile", "tiny", "--dry-run")
    check("--backend tt --profile tiny --tt-url http://tt-model-centerpoint-p150-tiny:20000 --tt-timeout-ms 150" in r.text,
          "launch logging --backend tt --profile tiny: profile, layout URL and the model's timeout_ms", repr(r))
    check(k.delegate() == [] and k.ttserve() == [], "dry runs started no delegate")
    # real delegation against the stub delegates
    r = k.run("launch", "planning", "--backend", "tt", "--no-server-check")
    d = k.delegate()
    check(r.rc == 0 and len(d) == 1 and d[0]["argv"] == ["--backend", "tt", "--tt-url", "http://tt-model-diffusion-planner-p150-default:20000"],
          "launch planning --backend tt delegates with --backend tt --tt-url <url>", str(d))
    k.reset()
    r = k.run("launch", "planning", "--backend", "tensorrt")
    d = k.delegate()
    check(r.rc == 0 and d and d[0]["argv"] == ["--backend", "tensorrt"], "launch planning --backend tensorrt passes no tt flag and needs no server check", str(d))
    k.reset()
    r = k.run("launch", "logging", "--backend", "tt", "--profile", "tiny", "--no-server-check", "--", "--foo", "bar")
    d = k.delegate()
    check(r.rc == 0 and d and d[0]["script"] == "run_logging_p3.sh" and d[0]["argv"] == ["--backend", "tt", "--profile", "tiny", "--tt-url",
                                                                                    "http://tt-model-centerpoint-p150-tiny:20000", "--tt-timeout-ms", "150", "--foo", "bar"],
          "launch logging forwards --backend --profile --tt-url --tt-timeout-ms and the arguments after `--` unchanged", str(d))
    k.reset()
    r = k.run("launch", "logging", "--backend", "tensorrt")
    d = k.delegate()
    check(r.rc == 0 and d and "--tt-url" not in d[0]["argv"] and "--tt-timeout-ms" not in d[0]["argv"] and d[0]["argv"][:2] == ["--backend", "tensorrt"],
          "launch logging --backend tensorrt passes no tt flags", str(d))
    k.reset()
    r = k.run("launch", "planning", "--backend", "tt", "--no-server-check", env={"STUB_DELEGATE_RC": "7"})
    check(r.rc == 7, "the delegate's exit code is returned unchanged (7)", repr(r))
    # server check
    k.reset()
    h = Health()
    try:
        r = k.run("--set", "port.diffusion-planner=%d" % free_port(), "launch", "planning", "--backend", "tt")
        check(r.rc == 3 and "autoware-tt up diffusion-planner" in r.text and k.delegate() == [],
              "tt without a healthy server exits 3 with the `bin/autoware-tt up <model>` hint and starts no delegate", repr(r))
        r = k.run("--set", "port.diffusion-planner=%d" % h.port, "launch", "planning", "--backend", "tt")
        d = k.delegate()
        check(r.rc == 0 and d and d[0]["argv"][-1] == "http://tt-model-diffusion-planner-p150-default:%d" % h.port,
              "with a server answering /health the delegate starts, with the layout's in-network URL", "%s\n%r" % (d, r))
        k.reset()
        r = k.run("--set", "port.centerpoint=%d" % h.port, "launch", "logging", "--backend", "tt")
        check(r.rc == 0 and k.delegate(), "launch logging --backend tt passes the server check when /health answers", repr(r))
    finally:
        h.close()
    # TTAW_AW_IMAGE
    k.reset()
    k.images_map({DERIVED: "sha256:" + "e" * 64})
    r = k.run("launch", "planning", "--backend", "tensorrt")
    check(k.delegate() and k.delegate()[0]["aw_image"] == DERIVED, "TTAW_AW_IMAGE is exported when the derived image exists locally", str(k.delegate()))
    check(any(c["argv"][:2] == ["image", "inspect"] and c["argv"][-1] == DERIVED for c in k.docker()) and not k.docker_bad(),
          "the derived image is found with one read-only `docker image inspect`")
    k.reset()
    r = k.run("launch", "planning", "--backend", "tensorrt", env={"TTAW_AW_IMAGE": "mine:1"})
    check(k.delegate() and k.delegate()[0]["aw_image"] == "mine:1", "a TTAW_AW_IMAGE the caller set is left alone", str(k.delegate()))
    check(not any(c["argv"][:2] == ["image", "inspect"] for c in k.docker()), "and docker is not even asked for the derived image then")
    k.reset()
    k.images_map({})
    r = k.run("launch", "planning", "--backend", "tensorrt")
    check(k.delegate() and k.delegate()[0]["aw_image"] is None, "no derived image: TTAW_AW_IMAGE is not exported", str(k.delegate()))
    r = k.run("launch", "planning", "--backend", "tensorrt", "--dry-run")
    check(DERIVED not in r.text, "a dry run without the derived image does not mention it")
    k.images_map({DERIVED: "sha256:" + "e" * 64})
    r = k.run("launch", "planning", "--backend", "tensorrt", "--dry-run")
    check("TTAW_AW_IMAGE=%s" % DERIVED in r.text, "a dry run shows the TTAW_AW_IMAGE it would export", repr(r))
    # refusals
    for sim in ("yolox", "bevdet", "bevformer"):
        r = k.run("launch", sim, "--backend", "tt")
        check(r.rc == 2 and "no integrated launch" in r.low and "replay" in r.low, "launch %s: exit 2, says there is no integrated launch (replay scripts only)" % sim, repr(r))
    check(k.run("launch", "planning").rc == 2, "launch without --backend exits 2")
    check(k.run("launch", "planning", "--backend", "onnx").rc == 2, "launch with an invalid --backend exits 2")
    check(k.run("launch", "nothing", "--backend", "tt").rc == 2, "launch of an unknown simulator exits 2")
    check(k.run("launch", "planning", "--backend", "tt", "--profile", "tiny", "--dry-run").rc == 2, "--profile belongs to logging (2)")
    r = k.run("launch", "planning", "--backend", "tt", "--no-server-check", env={"AUTOWARE_TT_RUN_PLANNING_SIM": os.path.join(k.root, "nothere.sh")})
    check(r.rc == 2, "a missing delegate script exits 2")


# ================================================================================================ 5. doctor, cache-check, backend, demo-diff
HOST_INSTALL_NEXT = ("apt-get install -y ", "curl -LsSf https://astral.sh/uv/install.sh | sh", "export PATH=")


def next_problem(kit, cmd):
    cmd = cmd.split("    #", 1)[0].strip()
    if cmd.startswith(HOST_INSTALL_NEXT):   # host.tools: the package manager line, the uv installer, a PATH line
        return None
    paths, verbs = [], []
    for part in re.split(r"\s*&&\s*", cmd):
        try:
            toks = shlex.split(part)
        except ValueError:
            return "cannot parse %r" % part
        for i, tok in enumerate(toks):
            if tok.startswith(REPO + os.sep) or re.match(r"^(scripts|bin)/", tok):
                paths.append(tok if tok.startswith("/") else os.path.join(REPO, tok))
                if os.path.basename(tok) == "autoware-tt":
                    verbs.append(toks[i + 1] if i + 1 < len(toks) else "")
    if not paths:
        return "names no repo script or verb"
    for p in paths:
        if not os.path.exists(p):
            return "%s does not exist" % p
    for v in verbs:
        if v not in VERBS:
            return "'%s' is not a verb" % v
        if kit.run(v, "--help").rc != 0:
            return "verb %s does not parse with --help" % v
    return None


def parse_doctor(text):
    """[(status, id, [next commands])] in order, from the human readable output."""
    items = []
    for line in text.split("\n"):
        m = re.match(r"^(PASS|WARN|FAIL|SKIP) (\S+) ", line)
        if m:
            items.append([m.group(1), m.group(2), []])
        elif line.startswith("NEXT: ") and items:
            items[-1][2].append(line[len("NEXT: "):])
    return items


def sec_doctor_clean():
    k = Kit("cleandoc")
    empty_home = os.path.join(k.root, "emptyhome")
    os.makedirs(empty_home, exist_ok=True)
    env = {"HOME": empty_home, "TTAW_HOME": os.path.join(empty_home, "ttaw"), "AUTOWARE_TT_NO_CHIP": "1", "TTAW_TTM_CACHE_ROOT": None,
           "TTAW_STAMP_DIR": None, "HF_HUB_CACHE": None, "AUTOWARE_DATA": None, "TTAW_DATA": None, "TTAW_CHIP_LOCK": None}
    r = k.run("doctor", env=env)
    items = parse_doctor(r.out)
    check(r.rc == 1, "simulated clean environment (empty HOME and TTAW_HOME, NO_CHIP=1): doctor exits 1", repr(r)[:900])
    check(re.search(r"^doctor: \d+ pass, \d+ warn, \d+ fail, \d+ skip$", r.out, re.M) is not None, "doctor prints the summary line", r.out[-200:])
    bad = []
    lines = r.out.split("\n")
    for i, line in enumerate(lines):
        m = re.match(r"^(WARN|FAIL|SKIP) (\S+) ", line)
        if m and not (i + 1 < len(lines) and lines[i + 1].startswith("NEXT: ")):
            bad.append(line[:100])
    check(not bad, "every WARN, FAIL and SKIP line is directly followed by a NEXT line", "\n".join(bad[:6]))
    check(any(s != "PASS" for s, _, _ in items) and all(n for s, _, n in items if s != "PASS"), "every non-PASS item has at least one NEXT command")
    probs = []
    seen = set()
    for status, ident, nexts in items:
        for cmd in nexts:
            if cmd in seen:
                continue
            seen.add(cmd)
            p = next_problem(k, cmd)
            if p:
                probs.append("%s: %s -> %s" % (ident, cmd[:110], p))
    check(not probs, "every NEXT command names a repo script that exists or a verb that parses with --help (%d distinct commands)" % len(seen), "\n".join(probs[:6]))
    ids = [i for _, i, _ in items]
    want = ["host.env_local", "host.tools", "host.docker", "host.network", "host.chip.0", "host.hugepages", "host.kmd", "host.fw", "host.rmem_max", "host.disk", "chip.busy",
            "tt.venv", "aw.image", "aw.derived", "aw.ws", "aw.pkg.autoware_tt", "aw.ws_tt", "data.maps", "data.ml_models", "data.bag"]
    for n in MODELS:
        want += ["tt.image.%s" % n, "tt.pulled.%s" % n, "tt.weights.%s" % n, "cache.%s" % n]
    missing = [w for w in want if w not in ids]
    check(not missing, "doctor reports every documented item id", "missing: %s" % missing)
    by = dict((i, s) for s, i, _ in items)
    check(by.get("host.env_local") == "WARN" and by.get("tt.venv") == "FAIL" and by.get("aw.ws_tt") == "FAIL" and by.get("data.maps") == "FAIL"
          and by.get("host.fw") == "SKIP", "clean machine: env_local WARN, tt.venv FAIL, aw.ws_tt FAIL, data.maps FAIL, host.fw SKIP", str(by))
    check(all(by.get("cache.%s" % n) == "WARN" for n in MODELS), "clean machine: every cache.<model> is WARN (COLD) with a warm command", str([by.get("cache.%s" % n) for n in MODELS]))
    check(k.ttsmi() == [], "doctor never calls tt-smi")
    check(k.ttserve() == [] and k.ttmodel() == [] and k.delegate() == [], "doctor made no ttserve, tt-model or delegate call")
    check(not [c for c in k.docker() if c["forbidden"] or c["write"]], "doctor used only read-only docker subcommands", str(k.docker_bad()[:2]))
    check(not os.path.exists(os.path.join(empty_home, "ttaw")) and k.tree().count("emptyhome/ttaw") == 0, "doctor created nothing under the empty TTAW_HOME")
    # json shape
    k.reset()
    r = k.run("doctor", "--json", "--only", "data", env=env)
    try:
        data = json.loads(r.out)
    except ValueError:
        data = {}
    check(set(data) >= {"layout", "ttaw_home", "items", "summary"} and data.get("items") and all(set(i) >= {"group", "id", "status", "text", "next"} for i in data["items"])
          and set(data["summary"]) == {"PASS", "WARN", "FAIL", "SKIP"} and {i["id"] for i in data["items"]} == {"data.maps", "data.ml_models", "data.bag"},
          "doctor --json --only data: layout, ttaw_home, items(group id status text next), summary", r.out[:300])
    r = k.run("doctor", "--only", "host", env=env)
    ids = [i for _, i, _ in parse_doctor(r.out)]
    check(ids and all(i.startswith(("host.", "chip.")) for i in ids), "doctor --only host lists only host items", str(ids))
    r = k.run("--layout", "qb2", "doctor", "--only", "host", env=env)
    ids = [i for _, i, _ in parse_doctor(r.out)]
    check(all(("host.chip.%d" % n) in ids for n in (0, 1, 2, 3)), "doctor --layout qb2 checks the device node of chips 0 to 3", str(ids))
    r = k.run("doctor", "--only", "host", env=dict(env, STUB_DOCKER_SHIM="1"))
    by = dict((i, s) for s, i, _ in parse_doctor(r.out))
    check(by.get("host.docker") == "FAIL" and by.get("host.network") == "SKIP" and by.get("chip.busy") == "SKIP" and r.rc == 1,
          "doctor with the podman shim: host.docker FAIL, host.network and chip.busy SKIP", str(by))
    nx = dict((i, n) for s, i, n in parse_doctor(r.out))
    check(any("cp -n" in c for c in nx.get("host.docker", [])) and any("cp -n" in c for c in nx.get("host.env_local", [])),
          "no env.local.sh yet: the NEXT of host.docker and host.env_local is the copy command, and it is `cp -n` (never overwrites)", str(nx.get("host.docker")))
    # an env.local.sh that exists: copying the template again would only overwrite it, so the NEXT is an edit, not a loop
    write(os.path.join(empty_home, "ttaw", "env.local.sh"), "# written by the test\n")
    r = k.run("doctor", "--only", "host", env=dict(env, STUB_DOCKER_SHIM="1"))
    nx = dict((i, n) for s, i, n in parse_doctor(r.out))
    dn = nx.get("host.docker", [])
    check(len(dn) == 2 and dn[0].startswith("export PATH=") and "env.local.sh" in dn[0] and "REAL_DOCKER_DIR" in dn[0] and not any(" cp " in " %s " % c for c in dn)
          and dn[1].endswith("doctor --only host"),
          "host.docker FAIL with an existing env.local.sh: NEXT says which PATH line to add to which file, then re-check (not a bare loop, no overwrite)", str(dn))
    check(not next_problem(k, dn[0]) if dn else False, "that NEXT is accepted by the NEXT checker", str(dn))
    fwn = nx.get("host.fw", [])
    check(len(fwn) == 1 and "prefetch --images --weights" in fwn[0] and "--dry-run" not in fwn[0] and "first real server start" in fwn[0]
          and not next_problem(k, fwn[0]),
          "host.fw SKIP: the NEXT is `prefetch` (so a reader who follows NEXT lines in order does not warm before the images exist), "
          "and it says that only a real server start records a firmware reading", str(fwn))
    check("a --dry-run starts nothing" in r.out, "host.fw SKIP text says why a dry run does not help")
    check(not [c for c in k.docker() if c["forbidden"] or c["write"]], "doctor under the shim still used only read-only docker verbs")


def sec_repo_path_with_space():
    """Every command a message prints is shell-quoted: a checkout whose path holds a space still pastes."""
    k = Kit("spacepath")
    spaced = os.path.join(k.root, "repo copy")
    for rel in ("bin", "config", os.path.join("scripts", "tt")):
        shutil.copytree(os.path.join(REPO, rel), os.path.join(spaced, rel), ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    for rel in (os.path.join("scripts", "env.sh"), os.path.join("scripts", "env.local.sh.example")):
        shutil.copy(os.path.join(REPO, rel), os.path.join(spaced, rel))
    binp = os.path.join(spaced, "bin", "autoware-tt")

    def run_copy(*args):
        p = subprocess.run(["bash", binp] + list(args), env=k.env(), cwd=k.root, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                           stderr=subprocess.PIPE, timeout=120, universal_newlines=True)
        return Res(p.returncode, p.stdout, p.stderr)

    def words(cmd):
        out = []
        for part in re.split(r"\s*&&\s*", cmd.split("    #", 1)[0].strip()):
            out.extend(shlex.split(part))
        return out

    r = run_copy("doctor", "--only", "host")
    nexts = [n for _, _, ns in parse_doctor(r.out) for n in ns if spaced in n]
    check(nexts, "doctor run from a checkout with a space in its path prints NEXT commands that name it", r.out[:600])
    bad = []
    for cmd in nexts:
        try:
            ws = words(cmd)
        except ValueError as exc:
            bad.append("%s -> %s" % (cmd, exc))
            continue
        named = [w for w in ws if w.startswith(spaced)]
        if not named or not all(os.path.exists(w) for w in named) or any(w.startswith(os.path.dirname(spaced) + os.sep + "repo") and w != named[0] and " " not in w for w in []):
            bad.append("%s -> %s" % (cmd, ws))
    check(not bad, "each of those NEXT lines splits (shlex) into words whose repo path is ONE existing path", "\n".join(bad[:4]))
    check("'%s'" % os.path.join(spaced, "bin", "autoware-tt") in r.out and "'%s'" % os.path.join(spaced, "scripts", "env.local.sh.example") in r.out,
          "the repo paths are single-quoted in the printed commands", r.out[:500])
    r = run_copy("cache-check")
    last = [l for l in r.out.split("\n") if "cache-check:" in l][-1]
    cmds = re.findall(r"`([^`]*)`", last)
    check(cmds and all(os.path.isfile(words(c)[0]) for c in cmds) and shlex.split(cmds[0])[0] == os.path.join(spaced, "bin", "autoware-tt"),
          "the `prefetch`/`warm` hints of cache-check also quote the path", last)
    # an ordinary checkout path prints plain, relative commands from the repo root
    r = k.run("cache-check", cwd=REPO)
    last = [l for l in r.out.split("\n") if "cache-check:" in l][-1]
    check("`bin/autoware-tt prefetch --images`" in last and "'" not in last, "from the repo root the commands stay relative and unquoted", last)
    r = k.run("cache-check")
    last = [l for l in r.out.split("\n") if "cache-check:" in l][-1]
    check("`%s prefetch --images`" % os.path.join(REPO, "bin", "autoware-tt") in last or ("'" in last and REPO in last),
          "from another directory the commands use the absolute repo path", last)


def sec_doctor_tools():
    """host.tools: PASS with the tools on PATH, WARN with apt and uv commands on a PATH that has none of them."""
    k = Kit("doctools")
    by = dict((i, s) for s, i, _ in parse_doctor(k.run("doctor", "--only", "host").out))
    have = all(shutil.which(c) for c in ("git", "curl", "uv", "unzip", "sha256sum", "rsync", "flock"))
    check(by.get("host.tools") == ("PASS" if have else "WARN"), "host.tools is PASS when git curl uv unzip sha256sum rsync flock are on PATH", str(by.get("host.tools")))
    mini = os.path.join(k.root, "minbin")
    os.makedirs(mini, exist_ok=True)
    for c in ("python3", "bash", "env", "dirname", "readlink", "cat", "mkdir", "ls", "sed", "grep"):
        src = shutil.which(c)
        if src and not os.path.lexists(os.path.join(mini, c)):
            os.symlink(src, os.path.join(mini, c))
    env = {"PATH": k.stubs + os.pathsep + mini}
    r = k.run("doctor", "--only", "host", env=env)
    items = parse_doctor(r.out)
    entry = [it for it in items if it[1] == "host.tools"]
    named = all(c in r.out.split("host.tools", 1)[1].split("\n", 1)[0] for c in ("git", "curl", "uv", "unzip", "sha256sum", "rsync", "flock")) if entry else False
    check(entry and entry[0][0] == "WARN" and named, "host.tools WARN names every missing tool on a PATH without them", r.out[:600])
    nexts = entry[0][2] if entry else []
    check(any(n.startswith("apt-get install -y ") and all(p in n for p in ("git", "curl", "unzip", "rsync", "util-linux")) for n in nexts)
          and any("astral.sh/uv/install.sh" in n for n in nexts), "host.tools NEXT: the apt-get line and the uv installer line", str(nexts))
    check(not [n for n in nexts if next_problem(k, n)], "host.tools NEXT lines are accepted by the NEXT checker", str(nexts))
    # uv installed in ~/.local/bin but not on PATH: say so, do not suggest installing it again
    uvdir = os.path.join(k.home, ".local", "bin")
    os.makedirs(uvdir, exist_ok=True)
    uv = write(os.path.join(uvdir, "uv"), "#!/bin/sh\n")
    os.chmod(uv, 0o755)
    r = k.run("doctor", "--only", "host", env=env)
    entry = [it for it in parse_doctor(r.out) if it[1] == "host.tools"]
    check(entry and "uv is in" in r.out and not any("astral.sh" in n for n in entry[0][2]), "host.tools: a uv that is installed but off PATH gets a PATH hint, not an install line", r.out[:500])
    check(k.ttsmi() == [] and k.ttserve() == [], "doctor host.tools opened no device and started no server")


def sec_doctor_states():
    k = Kit("docstates")
    k.images_map({"ghcr.io/autowarefoundation/autoware:universe-devel-cuda-humble-2.0.0": "sha256:" + "1" * 64, DERIVED: "sha256:" + "2" * 64})
    maps = os.path.join(k.data, "maps", "sample-map-planning")
    write(os.path.join(maps, "lanelet2_map.osm"), "<osm/>")
    for d in ("diffusion_planner", "lidar_centerpoint", "tensorrt_yolox"):
        os.makedirs(os.path.join(k.data, "ml_models", d), exist_ok=True)
    write(os.path.join(k.data, "recordings", "bags", "sample-rosbag", "metadata.yaml"), "x: 1\n")
    r = k.run("doctor", "--only", "data")
    by = dict((i, s) for s, i, _ in parse_doctor(r.out))
    check(r.rc == 0 and set(by.values()) == {"PASS"} and len(by) == 3, "doctor --only data: PASS for maps, ml_models and the sample bag when present", str(by))
    r = k.run("doctor", "--only", "aw")
    by = dict((i, s) for s, i, _ in parse_doctor(r.out))
    check(by.get("aw.image") == "PASS" and by.get("aw.derived") == "PASS", "doctor --only aw: PASS for the Autoware image and the derived image when docker has them", str(by))
    k.images_map({})
    r = k.run("doctor", "--only", "aw")
    by = dict((i, s) for s, i, _ in parse_doctor(r.out))
    check(by.get("aw.image") == "FAIL" and by.get("aw.derived") == "WARN", "no images: aw.image FAIL, aw.derived WARN (the run-time apt install)", str(by))
    for pkg in ("autoware_tt_client", "autoware_diffusion_planner", "autoware_lidar_centerpoint", "autoware_tensorrt_yolox", "autoware_tensorrt_bevdet",
                "autoware_tensorrt_bevformer"):
        os.makedirs(os.path.join(k.ttaw, "aw_ws_tt", "install", pkg), exist_ok=True)
    r = k.run("doctor", "--only", "aw")
    by = dict((i, s) for s, i, _ in parse_doctor(r.out))
    check(by.get("aw.ws_tt") == "PASS", "aw.ws_tt PASS when install/ holds the six overlay packages", str(by))
    check(by.get("aw.pkg.autoware_tt") == "SKIP", "the optional launch package: SKIP while the workspace has no src yet", str(by))
    os.makedirs(os.path.join(k.ttaw, "aw_ws_tt", "src"), exist_ok=True)
    r = k.run("doctor", "--only", "aw")
    items = parse_doctor(r.out)
    by = dict((i, s) for s, i, _ in items)
    nexts = [n for s_, i, ns in items if i == "aw.pkg.autoware_tt" for n in ns]
    check(by.get("aw.pkg.autoware_tt") == "WARN" and any("overlay_sync.sh build --pin autoware_tt" in n for n in nexts)
          and by.get("aw.ws_tt") == "PASS", "aw.pkg.autoware_tt WARN with the `build --pin autoware_tt` command while it is not installed (optional: aw.ws_tt stays PASS)", str(items)[:500])
    os.makedirs(os.path.join(k.ttaw, "aw_ws_tt", "install", "autoware_tt"), exist_ok=True)
    by = dict((i, s) for s, i, _ in parse_doctor(k.run("doctor", "--only", "aw").out))
    check(by.get("aw.pkg.autoware_tt") == "PASS", "aw.pkg.autoware_tt PASS once install/autoware_tt exists", str(by))
    shutil.rmtree(os.path.join(k.ttaw, "aw_ws_tt", "install", "autoware_tt"))
    shutil.rmtree(os.path.join(k.ttaw, "aw_ws_tt", "install", "autoware_tensorrt_bevformer"))
    r = k.run("doctor", "--only", "aw")
    by = dict((i, s) for s, i, _ in parse_doctor(r.out))
    check(by.get("aw.ws_tt") == "FAIL" and "autoware_tensorrt_bevformer" in r.text, "aw.ws_tt FAIL names the missing package", str(by))
    # firmware reading
    fw = os.path.join(k.ttaw, "run", "ttserve", "tt-smi.last")
    write(fw, "1795367977;1;p150a:fw=19.15.0.0;19.15.0.0;TT-KMD 2.11.0\n")
    by = dict((i, s) for s, i, _ in parse_doctor(k.run("doctor", "--only", "host").out))
    check(by.get("host.fw") == "PASS", "host.fw PASS from the firmware reading in tt-smi.last (matches the pin)", str(by.get("host.fw")))
    write(fw, "1795367977;1;p150a:fw=18.0.0.0;18.0.0.0;TT-KMD 2.11.0\n")
    r = k.run("doctor", "--only", "host")
    by = dict((i, s) for s, i, _ in parse_doctor(r.out))
    check(by.get("host.fw") == "FAIL", "host.fw FAIL when the recorded firmware differs from the pin", str(by.get("host.fw")))
    write(fw, "garbage\n")
    by = dict((i, s) for s, i, _ in parse_doctor(k.run("doctor", "--only", "host").out))
    check(by.get("host.fw") == "WARN", "host.fw WARN for an unreadable reading", str(by.get("host.fw")))
    check(k.ttsmi() == [], "firmware is read from the file, tt-smi is never called")
    r = k.run("--set", "host.expect_fw=", "doctor", "--only", "host")
    write(fw, "1795367977;1;p150a:fw=19.15.0.0;19.15.0.0;TT-KMD 2.11.0\n")
    # busy chip
    k.ps((PLANNER_C, "0"))
    k.state(PLANNER_C, device=0, port=20000)
    by = dict((i, s) for s, i, _ in parse_doctor(k.run("doctor", "--only", "host").out))
    check(by.get("chip.busy") == "WARN", "chip.busy WARN names the container that holds the chip", str(by.get("chip.busy")))
    # cache group on fixtures
    build_cache(k, "centerpoint")
    r = k.run("doctor", "--only", "cache")
    by = dict((i, s) for s, i, _ in parse_doctor(r.out))
    check(by.get("cache.centerpoint") == "WARN" and "UNRECORDED" in r.text, "doctor cache: a cache with no warm record is WARN (UNRECORDED)", str(by))
    k.ps()
    r = k.run("cache-check", "centerpoint", "--adopt", "--no-docker")
    r = k.run("doctor", "--only", "cache")
    by = dict((i, s) for s, i, _ in parse_doctor(r.out))
    check(by.get("cache.centerpoint") == "PASS", "doctor cache: PASS once the cache is WARM", str(by))
    shutil.rmtree(os.path.join(cache_dir(k, "centerpoint"), "tt-metal-cache", "kernels", "k0"))
    r = k.run("doctor", "--only", "cache")
    items = dict((i, (s, n)) for s, i, n in parse_doctor(r.out))
    check(items.get("cache.centerpoint", ("", []))[0] == "FAIL" and any("warm" in c for c in items["cache.centerpoint"][1]),
          "doctor cache: a cache that lost files is STALE -> FAIL with a warm command", str(items.get("cache.centerpoint")))
    check(items.get("cache.yolox", ("", []))[0] == "WARN" and any("warm yolox" in c for c in items["cache.yolox"][1]), "doctor cache: a COLD cache is WARN with `warm <model>`", str(items.get("cache.yolox")))


def sec_cache_check():
    k = Kit("cachecheck")
    for n in MODELS:
        build_cache(k, n)
    r = k.run("cache-check", "centerpoint", "--no-docker")
    check(r.rc == 1 and "UNRECORDED" in r.out, "cache-check: a present cache with no record is UNRECORDED and exits 1", repr(r)[:500])
    k.reset()
    r = k.run("cache-check", "centerpoint", "--adopt", "--dry-run", "--no-docker")
    check(not os.listdir(k.stamps) and "would adopt" in r.low, "cache-check --adopt --dry-run says 'would adopt' and writes no record", repr(r)[:400])
    r = k.run("cache-check", "centerpoint", "--adopt", "--no-docker")
    rec_path = os.path.join(k.stamps, "centerpoint-p150.json")
    check(r.rc == 0 and os.path.isfile(rec_path) and json.loads(read(rec_path))["source"] == "adopted", "cache-check --adopt writes a source=adopted record and then reports WARM (exit 0)", repr(r)[:500])
    r = k.run("cache-check", "centerpoint", "--no-docker")
    check(r.rc == 0 and re.search(r"centerpoint\s+WARM", r.out) is not None, "cache-check exits 0 when the selected model is WARM", r.out)
    r = k.run("cache-check", "--no-docker")
    check(r.rc == 1, "cache-check over all five models exits 1 while four are not WARM", repr(r)[:400])
    r = k.run("cache-check", "--adopt", "--no-docker")
    check(r.rc == 0 and len(os.listdir(k.stamps)) == 5, "after adopting all five, cache-check --adopt over every model exits 0", repr(r)[:600])
    r = k.run("cache-check", "--no-docker")
    check(r.rc == 0 and len(re.findall(r"\bWARM\b", r.out.split("cache-check:")[0])) >= 5, "cache-check exits 0 only when every model is WARM", r.out)
    r = k.run("--json", "cache-check", "yolox", "centerpoint", "--no-docker")
    try:
        data = json.loads(r.out)
    except ValueError:
        data = {}
    ms = data.get("models") or []
    check(r.rc == 0 and set(data) >= {"layout", "models", "adopt_errors"} and sorted(m["model"] for m in ms) == ["centerpoint", "yolox"],
          "cache-check --json: layout, models, adopt_errors", r.out[:300])
    check(ms and set(ms[0]) >= {"model", "verdict", "ok", "image", "pulled", "weights", "jit", "problems"} and all(m["verdict"] == "WARM" and m["ok"] for m in ms),
          "--json models carry verdict, ok, image, pulled, weights, jit, problems", str(ms[:1])[:300])
    # break one
    os.unlink(os.path.join(cache_dir(k, "yolox"), "tt-metal-cache", "kernels", "k1", "h", "k.elf"))
    r = k.run("cache-check", "yolox", "--no-docker")
    check(r.rc == 1 and "STALE" in r.out, "a cache that lost a file is STALE and cache-check exits 1", r.out)
    # tmp file -> problem
    write(os.path.join(cache_dir(k, "bevdet"), "x.tmp"), "half")
    r = k.run("cache-check", "bevdet", "--no-docker")
    check(r.rc == 1 and "FAIL" in r.out and "unfinished" in r.low, "a *.tmp file in the cache makes cache-check exit 1 with a FAIL line", r.out)
    # weights corrupt
    m = k.cfg.find("bevformer")
    blob_dir = os.path.join(k.hf, "models--" + m.weights_repo.replace("/", "--"), "blobs")
    blob = os.path.join(blob_dir, os.listdir(blob_dir)[0])
    os.chmod(blob, 0o644)
    write(blob, b"flipped")
    r = k.run("cache-check", "bevformer", "--no-docker")
    check(r.rc == 1 and "corrupt" in r.out, "cache-check reports corrupt weights (exit 1)", r.out)
    r = k.run("cache-check", "bevformer", "--no-docker", "--no-hash")
    check("corrupt" not in r.out, "cache-check --no-hash skips the hashing")
    # adopt refusals
    k2 = Kit("cachecheck2")
    build_cache(k2, "centerpoint")
    k2.ps((CP_BASE_C, "0"))
    r = k2.run("cache-check", "centerpoint", "--adopt")
    check(r.rc == 3 and not os.listdir(k2.stamps), "cache-check --adopt while a container of that package runs exits 3 and writes no record", repr(r)[:500])
    k2.ps()
    k2.images_map({k2.cfg.find("centerpoint").image: "sha256:" + hashlib.sha256(b"centerpoint-p150").hexdigest()})
    r = k2.run("cache-check", "centerpoint", "--adopt")
    check(r.rc == 0 and os.listdir(k2.stamps) == ["centerpoint-p150.json"], "cache-check --adopt with docker answering: record written, WARM", repr(r)[:500])
    check(all(c["argv"][0] in ("ps", "version", "image") for c in k2.docker()) and not k2.docker_bad(), "adopt asks docker only with ps, version and image inspect")
    k3 = Kit("cachecheck3")
    build_cache(k3, "centerpoint")
    r = k3.run("cache-check", "centerpoint", "--adopt", env={"STUB_DOCKER_SHIM": "1"})
    check(r.rc == 3 and not os.listdir(k3.stamps), "cache-check --adopt under the podman shim is refused (3), nothing written", repr(r)[:400])
    k3.reset()
    r = k3.run("cache-check", "centerpoint", "--no-docker")
    check(k3.docker() == [], "cache-check --no-docker asks docker nothing", str(k3.docker()))
    # the last line says what to run next: prefetch when the image or the pulled manifest is missing, warm otherwise
    k5 = Kit("cachecheck5")
    r = k5.run("cache-check", cwd=REPO)
    last = [l for l in r.out.split("\n") if "cache-check:" in l][-1]
    check(r.rc == 1 and "0 of 5 WARM" in last and "`bin/autoware-tt prefetch --images`" in last and "`bin/autoware-tt warm`" in last
          and "--adopt" not in last and last.index("prefetch") < last.index("warm"),
          "cache-check on a machine with no images: the last line says `prefetch --images` first, then `warm`, and offers no --adopt", last)
    r = k5.run("cache-check", "centerpoint", "yolox", cwd=REPO)
    last = [l for l in r.out.split("\n") if "cache-check:" in l][-1]
    check("`bin/autoware-tt prefetch --images centerpoint yolox`" in last, "with a model selection the prefetch hint names those models", last)
    build_cache(k5, "centerpoint")
    k5.images_map({k5.cfg.find("centerpoint").image: "sha256:" + hashlib.sha256(b"centerpoint-p150").hexdigest()})
    r = k5.run("cache-check", "centerpoint", "yolox", cwd=REPO)
    last = [l for l in r.out.split("\n") if "cache-check:" in l][-1]
    check("prefetch --images yolox`" in last and "prefetch --images centerpoint" not in last,
          "the prefetch hint names only the models whose image or manifest is missing (here yolox)", last)
    r = k5.run("cache-check", "centerpoint", "--no-docker", cwd=REPO)
    last = [l for l in r.out.split("\n") if "cache-check:" in l][-1]
    check("prefetch" not in last and "`bin/autoware-tt warm`" in last and "`bin/autoware-tt cache-check --adopt`" in last,
          "a loaded image with only an UNRECORDED cache: the last line keeps the old advice (`warm`, or `cache-check --adopt`)", last)
    # an unwritable record directory ends cache-check --adopt with one clear line, not a traceback
    if os.geteuid() == 0:
        skip("cache-check --adopt with an unwritable record directory", "running as root: permissions do not apply")
    else:
        ro = os.path.join(k5.root, "ro_stamps")
        os.makedirs(ro, exist_ok=True)
        os.chmod(ro, 0o555)
        try:
            r = k5.run("cache-check", "centerpoint", "--adopt", "--no-docker", env={"TTAW_STAMP_DIR": ro})
            check(r.rc == 3 and "Traceback" not in r.text and "adopt refused" in r.text and "cannot write the warm record" in r.text and "TTAW_STAMP_DIR" in r.text
                  and os.listdir(ro) == [],
                  "cache-check --adopt into a read-only record directory: 'adopt refused: ... cannot write the warm record', exit 3, no traceback", repr(r)[:700])
        finally:
            os.chmod(ro, 0o755)


def sec_backend_demo():
    k = Kit("backend1")
    r = k.run("backend", "verify")
    check(r.rc == 1, "backend verify without a workspace exits 1", repr(r)[:300])
    ws = k.ws()
    r = k.run("backend", "verify")
    check(r.rc == 0 and len(re.findall(r"PASS \S+: (?:1 removed, 4 added|0 removed, 4 added)", r.out)) == 5, "backend verify: five PASS lines (planner 1+4, others 0+4)", repr(r)[:700])
    r = k.run("backend", "verify", "planner", "yolox")
    check(r.rc == 0 and r.out.count("PASS") == 2, "backend verify takes a model selection (aliases too)", r.out)
    r = k.run("backend", "diff", "planner")
    check(r.rc == 0 and '-      backend: "tensorrt"' in r.out and '+      backend: "tt"' in r.out
          and '+        server_url: "http://tt-model-diffusion-planner-p150-default:20000"' in r.out and "+        request_timeout_ms: 80" in r.out
          and "--- stock/diffusion-planner" in r.out and "+++ tt/diffusion-planner" in r.out, "backend diff planner: unified diff stock -> tt with the layout URL and timeout", r.out)
    r = k.run("backend", "diff", "bevformer")
    check("+    request_timeout_ms: 450" in r.out or "+      request_timeout_ms: 450" in r.out, "backend diff bevformer carries the explicit 450 ms request timeout", r.out)
    # demo-diff --part: only the 4-line diffs, so the screen fits a small booth terminal
    full = k.run("demo-diff", "--no-color")
    part_a = k.run("demo-diff", "--part", "a", "--no-color")
    check(full.rc == 0 and part_a.rc == 0 and "A. WHAT YOU CHANGE TO SWITCH" in part_a.out and "B. WHAT IT COST" not in part_a.out
          and "C. THE SENTENCE" not in part_a.out and part_a.out.count("(1 removed, 4 added)") == 1 and part_a.out.count("(0 removed, 4 added)") == 4
          and len(part_a.out.split("\n")) < len(full.out.split("\n")) * 0.6,
          "demo-diff --part a prints only section A (all five 4-line diffs), well under the full screen", "%d vs %d lines" % (len(part_a.out.split("\n")), len(full.out.split("\n"))))
    check("UNMEASURED DRAFT" in part_a.out and "**" not in full.out and "`" not in full.out,
          "the live screen marks the BEVDet 300 ms deadline as an unmeasured draft and has no ** or backtick", full.out[-400:])
    one = k.run("demo-diff", "--part", "A", "centerpoint", "--no-color")
    check(one.rc == 0 and len(one.out.strip().split("\n")) <= 16 and "H over" not in one.out and "centerpoint  handed over by" in one.out,
          "demo-diff --part A centerpoint: one module, at most 16 lines (the case of the letter does not matter)", one.out)
    cp = k.run("demo-diff", "centerpoint", "--no-color")
    check(cp.rc == 0 and "H of the module shown: 746 / 616" in cp.out and "H over the one" not in cp.out and "one modules" not in cp.out,
          "demo-diff centerpoint: 'H of the module shown: 746 / 616' (no 'H over the one modules')", cp.out)
    check(k.run("demo-diff", "--part", "d").rc == 2 and k.run("demo-diff", "--part", "a", "--check", SNAPSHOT).rc == 2
          and k.run("demo-diff", "--part", "a", "--write-doc", "--dry-run").rc == 2,
          "demo-diff --part: an unknown part exits 2, and --part with --check or --write-doc exits 2")
    bc = k.run("demo-diff", "--part", "c", "--part", "b", "--no-color")
    check(bc.rc == 0 and "A. WHAT YOU CHANGE" not in bc.out and bc.out.index("B. WHAT IT COST") < bc.out.index("C. THE SENTENCE"), "demo-diff --part c --part b: B then C (repeatable)")
    nows = k.run("demo-diff", "--part", "a", "--ws", os.path.join(k.root, "no_such_ws"))
    check(nows.rc == 0 and "IGNORED: --part a" in nows.out.split("\n", 1)[0], "demo-diff --part a without a stock workspace: the snapshot is shown as it is and --part is named as IGNORED", nows.out[:300])
    out_dir = os.path.join(k.root, "rendered")
    r = k.run("backend", "render", "--out", out_dir)
    files = sorted(os.listdir(out_dir)) if os.path.isdir(out_dir) else []
    check(r.rc == 0 and files == sorted(["%s.param.yaml" % n for n in MODELS] + ["render.json"]), "backend render --out writes five parameter files and render.json", "%s\n%r" % (files, r))
    meta = json.loads(read(os.path.join(out_dir, "render.json"))) if "render.json" in files else {}
    check(meta.get("layout") == "machine1" and set(meta.get("models", {})) == set(MODELS), "render.json names the layout and the five models")
    check("TTAW_TT_PARAM_DIR" in r.text, "backend render tells how the files reach the simulator (TTAW_TT_PARAM_DIR)")
    check(("TTAW_TT_PARAM_DIR=" + out_dir) not in r.text and "host directory: " + out_dir in r.text and "not below the simulator log root" in r.text,
          "backend render --out outside the simulator log root: prints the host directory, never as the value of TTAW_TT_PARAM_DIR, and says a mount is needed", r.text)
    k.reset()
    before = k.tree()
    out2 = os.path.join(k.root, "rendered2")
    r = k.run("backend", "render", "--dry-run", "--out", out2)
    check(r.rc == 0 and not os.path.exists(out2) and "would write" in r.low and k.tree() == before, "backend render --dry-run prints what it would write and writes nothing", repr(r)[:500])
    r = k.run("backend", "render")
    default = os.path.join(k.ttaw, "logs", "aw_sim", "autoware_tt_params", "machine1")
    check(r.rc == 0 and os.path.isfile(os.path.join(default, "render.json")), "backend render without --out writes under $TTAW_HOME/logs/aw_sim/autoware_tt_params/<layout>", repr(r)[:300])
    check("TTAW_TT_PARAM_DIR=/ttaw_logs/autoware_tt_params/machine1 " in r.text and ("TTAW_TT_PARAM_DIR=" + default) not in r.text,
          "backend render (default --out): TTAW_TT_PARAM_DIR is the CONTAINER path /ttaw_logs/autoware_tt_params/machine1, not the host path", r.text)
    simroot = os.path.join(k.root, "simlogs")
    r = k.run("backend", "render", "--out", os.path.join(simroot, "params", "x"), env={"SIM_LOG_ROOT": simroot})
    check(r.rc == 0 and "TTAW_TT_PARAM_DIR=/ttaw_logs/params/x " in r.text,
          "backend render follows SIM_LOG_ROOT: a directory below it is shown as /ttaw_logs/<relative path>", r.text)
    r = k.run("--layout", "qb2", "backend", "render")
    q = os.path.join(k.ttaw, "logs", "aw_sim", "autoware_tt_params", "qb2")
    cp = read(os.path.join(q, "yolox.param.yaml")) if os.path.isdir(q) else ""
    check(r.rc == 0 and ':20002"' in cp and ":20000" not in cp, "backend render --layout qb2 renders the qb2 URLs into a separate directory", cp[:300])
    check("TTAW_TT_PARAM_DIR=/ttaw_logs/autoware_tt_params/qb2 " in r.text, "backend render --layout qb2 names /ttaw_logs/autoware_tt_params/qb2", r.text)
    inside = os.path.join(REPO, "tmp-render-must-not-exist-%d" % os.getpid())
    r = k.run("backend", "render", "--out", inside)
    check(r.rc == 1 and not os.path.exists(inside), "backend render --out inside the repository is refused and creates nothing", repr(r)[:300])
    inws = os.path.join(k.ttaw, "aw_ws_tt", "x")
    r = k.run("backend", "render", "--out", inws)
    check(r.rc == 1 and not os.path.exists(inws), "backend render --out inside the overlay workspace is refused", repr(r)[:300])
    check(sha256_bytes(read(os.path.join(ws, "src", k.cfg.find("centerpoint").stock), "rb")) == sha256_bytes(
        CENTERPOINT.encode()), "the stock files of the workspace were not modified")
    r = k.run("backend", "render", "--out", os.path.join(k.root, "r3"), "--ws", os.path.join(k.root, "nowhere"))
    check(r.rc == 1, "backend render with --ws that holds no stock files exits 1")
    # a stock file that no longer fits the layout rules
    bad = dict(FIXTURES)
    bad["yolox"] = bad["yolox"].replace("  ros__parameters:", "  ros__parameters:\n    backend: tt")
    k4 = Kit("backend2")
    k4.ws(bad)
    r = k4.run("backend", "verify")
    check(r.rc == 1 and "backend" in r.low, "backend verify exits 1 when a stock file already sets backend", repr(r)[:400])

    # demo-diff
    r = k.run("demo-diff")
    lines = r.out.split("\n")
    check(r.rc == 0 and all(s in r.out for s in ("A. WHAT YOU CHANGE TO SWITCH", "B. WHAT IT COST TO ADD THE tt BACKEND", "C. THE SENTENCE FOR THE BOOTH"))
          and max(len(l) for l in lines) <= 100, "demo-diff prints sections A, B and C within 100 columns", repr(r)[:300])
    r = k.run("demo-diff", "--width", "80")
    check(r.rc == 0 and max(len(l) for l in r.out.split("\n")) <= 80 and not any(l.endswith("...") for l in r.out.split("\n")), "demo-diff --width 80 fits and cuts nothing")
    r = k.run("demo-diff", "centerpoint")
    check(r.rc == 0 and "centerpoint  handed over by" in r.out and "yolox  handed over by" not in r.out, "demo-diff MODEL limits section A")
    snap = os.path.join(k.root, "snap", "snapshot.md")
    r = k.run("demo-diff", "--write-doc", "--out", snap)
    check(r.rc == 0 and os.path.isfile(snap), "demo-diff --write-doc --out FILE writes the snapshot", repr(r)[:300])
    r = k.run("demo-diff", "--check", snap)
    check(r.rc == 0 and "PASS" in r.text, "demo-diff --check exits 0 on a fresh snapshot", repr(r)[:300])
    copy = os.path.join(k.root, "snap", "modified.md")
    data = bytearray(read(snap, "rb"))
    data[data.index(b"Layout:") + 8] ^= 0x01
    write(copy, bytes(data))
    r = k.run("demo-diff", "--check", copy)
    check(r.rc == 1 and "FAIL" in r.text, "demo-diff --check exits 1 on a modified snapshot copy", repr(r)[:300])
    r = k.run("demo-diff", "--check", os.path.join(k.root, "snap", "absent.md"))
    check(r.rc == 1, "demo-diff --check of a file that does not exist exits 1")
    stale_ws = dict(FIXTURES)
    stale_ws["bevdet"] += "      extra: 1\n"
    k5 = Kit("backend3")
    k5.ws(stale_ws)
    r = k5.run("demo-diff", "--check", snap)
    check(r.rc == 1, "demo-diff --check exits 1 when a stock file changed since the snapshot (staleness)", repr(r)[:300])
    k6 = Kit("backend4")
    r = k6.run("demo-diff", "--check", snap)
    check(r.rc == 3 and "NOT CHECKED" in r.text and "build_overlay.sh" in r.text and "PASS" not in r.text,
          "demo-diff --check exits 3 (never 0) and says NOT CHECKED, with the way out, when no stock file exists", repr(r)[:300])
    r = k6.run("demo-diff")
    if os.path.isfile(SNAPSHOT):
        first = r.out.split("\n", 1)[0]
        check(r.rc == 0 and "SKIP" in first and "committed snapshot" in r.text, "demo-diff without stock files falls back to the committed snapshot with a notice", repr(r)[:300])
        check("layout machine1" in first and "all models" in first and "100 columns" in first and "IGNORED" not in first,
              "the fallback notice says what the snapshot is (layout machine1, all models, 100 columns) and ignores nothing by default", first[:300])
        r = k6.run("demo-diff", "diffusion-planner", "--width", "80")
        first = r.out.split("\n", 1)[0]
        check(r.rc == 0 and "IGNORED: MODEL diffusion-planner, --width 80" in first and "Layout: machine1" in r.out,
              "the fallback notice names the MODEL and --width it ignored", first[:300])
        r = k6.run("--layout", "qb2", "demo-diff")
        check(r.rc == 2 and "layout machine1, not qb2" in r.text and "Layout: machine1" not in r.out and r.out == "",
              "demo-diff --layout qb2 without stock files is refused (2): the snapshot is for machine1, no machine1 URLs are shown", repr(r)[:400])
        r = k6.run("backend", "diff")
        check(r.rc == 1 and "build_overlay.sh" in r.text, "backend diff without stock files exits 1 and names the build step", repr(r)[:300])
        r = k6.run("demo-diff", "--write-doc", "--out", os.path.join(k6.root, "snap", "none.md"))
        check(r.rc == 1 and "build_overlay.sh" in r.text and not os.path.exists(os.path.join(k6.root, "snap", "none.md")),
              "demo-diff --write-doc without stock files exits 1, names the build step and writes nothing", repr(r)[:300])
    else:
        check(r.rc == 1, "demo-diff without stock files and without a committed snapshot exits 1", repr(r)[:300])
        skip("demo-diff fallback to the committed snapshot", "docs/phase4/backend-switch-diff.md does not exist yet")
    # dry-run of the write must not touch the committed snapshot
    before = (os.path.exists(SNAPSHOT), sha256_bytes(read(SNAPSHOT, "rb")) if os.path.exists(SNAPSHOT) else None)
    r = k.run("--dry-run", "demo-diff", "--write-doc")
    after = (os.path.exists(SNAPSHOT), sha256_bytes(read(SNAPSHOT, "rb")) if os.path.exists(SNAPSHOT) else None)
    check(r.rc == 0 and "would write" in r.low and before == after, "demo-diff --write-doc --dry-run prints what it would write and leaves the committed snapshot as it is", repr(r)[:400])
    r = k.run("--layout", "qb2", "demo-diff", "--write-doc")
    check(r.rc == 2 and before == (os.path.exists(SNAPSHOT), sha256_bytes(read(SNAPSHOT, "rb")) if os.path.exists(SNAPSHOT) else None),
          "demo-diff --write-doc for qb2 without --out is refused (2): the committed snapshot is for machine1", repr(r)[:300])


# ================================================================================================ plan, url, prefetch
def sec_plan_url_prefetch():
    k = Kit("plan1")
    k.extra = {"TTM_BIN": os.path.join(k.stubs, "tt-model")}
    r = k.run("plan")
    check(r.rc == 0 and all(m in r.out for m in MODELS) and "CHIP" in r.out and "URL" in r.out and "LOCK" in r.out, "plan prints the MODEL PROFILE CHIP PORT CONTAINER URL LOCK table", r.out[:600])
    rows = [l.split() for l in r.out.split("\n") if l.split()[:1] and l.split()[0] in MODELS]
    check(len(rows) == 5 and all(row[2] == "0" and row[3] == "20000" and row[6] == k.lock for row in rows), "machine1 plan: every model on chip 0, port 20000, lock = TTAW_CHIP_LOCK", str(rows))
    check({row[0]: row[5] for row in rows} == {
        "diffusion-planner": "http://tt-model-diffusion-planner-p150-default:20000", "centerpoint": "http://tt-model-centerpoint-p150-base:20000",
        "yolox": "http://tt-model-yolox-p150-clip6:20000", "bevdet": "http://tt-model-bevdet-p150-default:20000",
        "bevformer": "http://tt-model-bevformer-p150-accurate:20000"}, "plan URLs equal today's hard-coded defaults")
    check("one server at a time" in r.low and "no integrated simulator launch" in r.low and "layout checks OK" in r.out, "plan prints the layout notes and the invariant check")
    r = k.run("--layout", "qb2", "plan")
    q = [l.split() for l in r.out.split("\n") if l.split()[:1] and l.split()[0] in MODELS]
    check(r.rc == 0 and {row[0]: (row[2], row[3]) for row in q} == {"diffusion-planner": ("3", "20003"), "centerpoint": ("0", "20000"), "yolox": ("2", "20002"),
                                                                     "bevdet": ("1", "20001"), "bevformer": ("1", "20001")}, "qb2 plan: chips and ports of the layout", r.out[:800])
    check("UNVERIFIED" in r.text and ".chip3.lock" in r.out and "KNOWN BLOCKER" in r.text, "qb2 plan says chips above 0 are UNVERIFIED, shows the derived locks and the known blocker")
    r = k.run("--json", "plan")
    try:
        data = json.loads(r.out)
    except ValueError:
        data = {}
    check(set(data) >= {"layout", "rows", "notes", "problems", "chips", "enabled"} and len(data.get("rows", [])) == 5 and data["problems"] == [], "plan --json shape", r.out[:300])
    k.reset()
    r = k.run("plan", "--argv")
    calls = k.ttmodel()
    check(r.rc == 0 and len(calls) == 5 and all(c["argv"][:5] == ["serve", "--print", "--local-only", "--no-update-check", "--device-id"] for c in calls),
          "plan --argv composes one `tt-model serve --print --local-only --no-update-check --device-id N ...` per model through the stub", str(calls[:2]))
    cp = [c for c in calls if c["argv"][-1] == "changh95/centerpoint-p150"]
    check(cp and cp[0]["argv"] == ["serve", "--print", "--local-only", "--no-update-check", "--device-id", "0", "--port", "20000", "--profile", "base", "changh95/centerpoint-p150"],
          "the composed argv for centerpoint is --device-id 0 --port 20000 --profile base changh95/centerpoint-p150", str(cp))
    check(len(re.findall(r"^PASS argv ", r.out, re.M)) == 5, "plan --argv asserts --device, --publish and --name for every row (five PASS lines)", r.out)
    r = k.run("--layout", "qb2", "plan", "--argv")
    check(r.rc == 0 and "UNVERIFIED" in r.text and len(re.findall(r"^PASS argv ", r.out, re.M)) == 5, "qb2 plan --argv passes and notes that the baked-in TT_METAL_VISIBLE_DEVICES=0 is UNVERIFIED", r.out)
    r = k.run("plan", "--argv", env={"STUB_TTMODEL_DEVICE": "9"})
    check(r.rc == 1 and "FAIL argv" in r.out, "plan --argv exits 1 when the composed argv names another device than the layout", r.out)
    r = k.run("plan", "--argv", env={"TTM_BIN": os.path.join(k.root, "absent", "tt-model")})
    check(r.rc == 0 and r.out.count("SKIP argv") == 5, "plan --argv without tt-model prints SKIP per model (exit 0)", r.out)
    check(all("serve" in c["argv"] and "--print" in c["argv"] for c in k.ttmodel()), "tt-model was only ever called with serve --print")
    # url
    check(k.run("url", "diffusion-planner").out.strip() == "http://tt-model-diffusion-planner-p150-default:20000", "url diffusion-planner prints the in-network URL")
    check(k.run("url", "planner").out.strip() == "http://tt-model-diffusion-planner-p150-default:20000", "url accepts an alias")
    check(k.run("url", "centerpoint:tiny").out.strip() == "http://tt-model-centerpoint-p150-tiny:20000", "url MODEL:PROFILE")
    check(k.run("url", "yolox", "--host").out.strip() == "http://127.0.0.1:20000", "url --host prints the loopback URL")
    check(k.run("--layout", "qb2", "url", "bevformer").out.strip() == "http://tt-model-bevformer-p150-accurate:20001", "qb2 url bevformer carries port 20001 and the accurate container")
    check(k.run("--set", "port.yolox=20123", "url", "yolox").out.strip() == "http://tt-model-yolox-p150-clip6:20123", "url honours --set port.<model>")
    check(k.run("url", "centerpoint:nope").rc == 2, "url of an unknown profile exits 2")
    # prefetch
    k.reset()
    before = k.tree()
    r = k.run("prefetch", "--dry-run")
    check(r.rc == 0 and "TTAW_MODEL_REVISIONS=" in r.text and all(("changh95/%s" % p) in r.text for p in ("diffusion-planner-p150", "centerpoint-p150", "yolox-p150", "bevdet-p150", "bevformer-p150"))
          and "[dry-run] nothing was run" in r.text, "prefetch --dry-run prints the installer step with all five packages and pins, runs nothing", r.out[:700])
    check("c8ee921694fea76255660f79916ad02afa59213a" in r.text and "ebb837a0ae52c3e62e65eea55866f0f189842509" in r.text, "prefetch pins yolox and bevformer revisions")
    check(r.out.count("weights:") >= 5 and "import json, os, sys" not in r.text and "<WEIGHTS_HELPER>" in r.text, "prefetch prints five weights steps with the helper elided")
    check(k.docker() == [] and k.ttmodel() == [] and k.tree() == before, "prefetch --dry-run called nothing and wrote nothing")
    r = k.run("prefetch", "--images", "--force-pull", "--dry-run", "yolox")
    check("--force-pull" in r.text and "weights:" not in r.text and "changh95/yolox-p150" in r.text, "prefetch --images --force-pull yolox: one installer step")
    r = k.run("prefetch", "--weights", "--dry-run", "cp")
    check("weights:centerpoint" in r.text and "install_tt_tooling" not in r.text, "prefetch --weights cp: one weights step")
    r = k.run("prefetch", "--autoware", "--dry-run")
    check("docker pull ghcr.io/autowarefoundation/autoware:universe-devel-cuda-humble-2.0.0" in r.text and "build_derived_image.sh" in r.text and "install_tt_tooling" not in r.text,
          "prefetch --autoware: docker pull and build_derived_image.sh only", r.out[:600])
    check("NOTE: --autoware alone runs only the Autoware steps" in r.text and "no Tenstorrent image and no weights" in r.text,
          "prefetch --autoware alone says it runs only the Autoware steps (no Tenstorrent image, no weights)", r.out[:300])
    r = k.run("prefetch", "--images", "--weights", "--autoware", "--dry-run")
    check("NOTE: --autoware alone" not in r.text and "install_tt_tooling" in r.text and r.out.count("weights:") >= 5 and "autoware:pull" in r.text and "autoware:derived" in r.text
          and "[8/8]" in r.out,
          "prefetch --images --weights --autoware: installer, five weights steps and both Autoware steps in one call (8 steps), no NOTE", r.out[:300])
    check(k.docker_bad() == [] and k.docker() == [], "a dry-run prefetch never called docker")


def sec_global_flags():
    k = Kit("globals1")
    a = k.run("--layout", "qb2", "--json", "plan")
    b = k.run("plan", "--layout", "qb2", "--json")
    c = k.run("plan", "--json", "--layout=qb2")
    try:
        da, db, dc = json.loads(a.out), json.loads(b.out), json.loads(c.out)
    except ValueError:
        da = db = dc = {}
    check(a.rc == 0 and da.get("layout") == "qb2" and da == db == dc, "global flags (--layout, --json) work before and after the verb, with or without '='", a.out[:200] + b.out[:200])
    check(k.run("url", "bevformer", "--layout", "qb2").out.strip() == "http://tt-model-bevformer-p150-accurate:20001", "`url MODEL --layout L` (flag after the verb)")
    check(k.run("url", "yolox", "--set", "port.yolox=20222").out.strip() == "http://tt-model-yolox-p150-clip6:20222", "--set after the verb, repeatable")
    check(k.run("url", "yolox", "--set", "port.yolox=20222", "--set", "profile.yolox=clip6", "--no-color", "-q").rc == 0, "--no-color and -q are accepted after the verb")
    check(k.run("plan", env={"AUTOWARE_TT_LAYOUT": "qb2"}).out.count("20003") >= 1, "AUTOWARE_TT_LAYOUT picks the layout")
    check(k.run("--layout", "machine1", "plan", env={"AUTOWARE_TT_LAYOUT": "qb2"}).out.count("20003") == 0, "--layout beats AUTOWARE_TT_LAYOUT")
    alt = os.path.join(k.root, "alt.ini")
    write(alt, read(INI).replace("centerpoint = chip=0 port=20000\nyolox = chip=0 port=20000", "centerpoint = chip=0 port=20777\nyolox = chip=0 port=20000", 1))
    check(read(alt) != read(INI) and k.run("--config", alt, "url", "centerpoint", "--host").out.strip() == "http://127.0.0.1:20777", "--config picks another ini")
    check(k.run("url", "centerpoint", "--host", env={"AUTOWARE_TT_CONFIG": alt}).out.strip() == "http://127.0.0.1:20777", "AUTOWARE_TT_CONFIG picks another ini")
    check(k.run("--config", INI, "url", "centerpoint", "--host", env={"AUTOWARE_TT_CONFIG": alt}).out.strip() == "http://127.0.0.1:20000", "--config beats AUTOWARE_TT_CONFIG")
    # -q hides the PASS lines of doctor
    write(os.path.join(k.data, "maps", "sample-map-planning", "lanelet2_map.osm"), "<osm/>")
    for d in ("diffusion_planner", "lidar_centerpoint", "tensorrt_yolox"):
        os.makedirs(os.path.join(k.data, "ml_models", d), exist_ok=True)
    write(os.path.join(k.data, "recordings", "bags", "sample-rosbag", "metadata.yaml"), "x: 1\n")
    full = k.run("doctor", "--only", "data")
    quiet = k.run("doctor", "--only", "data", "-q")
    check("PASS data.maps" in full.out and "PASS data.maps" not in quiet.out and "doctor: 3 pass, 0 warn, 0 fail, 0 skip" in quiet.out,
          "doctor -q leaves out the PASS lines and keeps the summary", quiet.out)


# ================================================================================================ 6. help
VERB_FLAGS = {
    "doctor": ["--only", "--hash"], "plan": ["--argv"], "url": ["--host"], "prefetch": ["--images", "--weights", "--autoware", "--force-pull"],
    "cache-check": ["--adopt", "--no-docker", "--no-hash"], "warm": ["--no-request", "--lock-wait", "--allow-untested-chip"],
    "up": ["--wait", "--no-request", "--allow-untested-chip"], "switch": ["--yes", "--wait"], "down": ["--all"], "status": [],
    "backend": ["render", "diff", "verify", "--ws", "--out"], "launch": ["--backend", "--profile", "--no-server-check"],
    "demo-diff": ["--write-doc", "--out", "--check", "--asof", "--width", "--part"],
}


def sec_help():
    k = Kit("help1")
    for flag in ("-h", "--help"):
        r = k.run(flag)
        check(r.rc == 0 and all(v in r.out for v in VERBS), "bin/autoware-tt %s exits 0 and lists every verb" % flag, repr(r)[:300])
    r = k.run("--help")
    for word in ("EXIT CODES", "AUTOWARE_TT_NO_CHIP", "--layout", "--set", "--json", "--dry-run", "AUTOWARE_TT_TTSERVE", "AUTOWARE_TT_LOCK_<N>"):
        check(word in r.out, "the top-level help mentions %s" % word)
    for verb in VERBS:
        a = k.run(verb, "--help")
        b = k.run(verb, "-h")
        check(a.rc == 0 and b.rc == 0 and a.out == b.out, "%s --help and -h exit 0 and agree" % verb, repr(a)[:200])
        missing = [f for f in VERB_FLAGS[verb] if f not in a.out]
        check(not missing, "%s --help mentions its flags %s" % (verb, VERB_FLAGS[verb]), "missing: %s" % missing)
        check("--dry-run" in a.out, "%s --help points at the global options (--dry-run)" % verb)
    check(k.ttserve() == [] and k.docker() == [], "help calls nothing")
    check(all(w in r.out for w in ("0 ok", "1 a check FAILed", "2 usage or config error", "3 REFUSED", "4 server start failed")), "the help documents exit codes 0 to 4", r.out[-900:])
    check(os.access(BIN, os.X_OK), "bin/autoware-tt has the executable bit")
    rc = subprocess.run([BIN, "--help"], env=k.env(), stdout=subprocess.PIPE, stderr=subprocess.PIPE).returncode if os.access(BIN, os.X_OK) else None
    check(rc in (0, None), "bin/autoware-tt runs directly (not only through bash)")


def main():
    try:
        for fn in (sec_no_chip_guarantee, sec_up_per_call, sec_warm_per_call, sec_down_status, sec_refusals, sec_switch, sec_ownership, sec_launch, sec_doctor_clean,
                   sec_repo_path_with_space, sec_doctor_tools, sec_doctor_states, sec_cache_check, sec_backend_demo, sec_plan_url_prefetch, sec_global_flags, sec_help):
            section(fn)
    finally:
        shutil.rmtree(TMP, ignore_errors=True)
    print("")
    if Results.skipped:
        print("(%d checks skipped)" % Results.skipped)
    if Results.failed:
        print("test_autoware_tt_cli: %d FAILED (%d checks passed)" % (Results.failed, Results.passed))
        return 1
    print("test_autoware_tt_cli: %d checks passed" % Results.passed)
    return 0


if __name__ == "__main__":
    sys.exit(main())
