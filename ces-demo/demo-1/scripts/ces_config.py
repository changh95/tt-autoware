#!/usr/bin/env python3
"""ces_config.py - Pure-stdlib reader and validator for ces-demo/demo-1/config/ces_demo.ini.

Zero external dependencies (stdlib only, Python 3.9+), zero side effects, chip-free, Docker-free.
Used by ces_serve.sh, run_ces_demo.sh, ces_rviz_lib.py, ces_replay_node.py, and tests/test_ces_demo.py.

CLI:
  python3 ces-demo/demo-1/scripts/ces_config.py check [--config PATH]
  python3 ces-demo/demo-1/scripts/ces_config.py show  [--config PATH] [--json]
  python3 ces-demo/demo-1/scripts/ces_config.py model <vision-pilot|auto-e2e> [--config PATH] [--shell]
  python3 ces-demo/demo-1/scripts/ces_config.py host  [--config PATH] [--shell]
"""
from __future__ import annotations

import argparse
import configparser
import json
import os
import re
import shlex
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple

HEX40_RE = re.compile(r"^[0-9a-f]{40}$")
DIGEST_RE = re.compile(r"^sha256:[0-9a-f]{64}$")
SIZE_RE = re.compile(r"^([0-9]+)x([0-9]+)$")
SAFE_CONTAINER_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")
VALID_DISPATCH = ("eth", "worker", "auto")
VALID_LAUNCHERS = ("docker", "tt-model")
VALID_SELECT_MODES = ("visible_devices", "device_id", "all_devices_vis")
VALID_GL_MODES = ("auto", "dri", "software")

MODEL_ALIASES = {
    "vp": "vision-pilot",
    "visionpilot": "vision-pilot",
    "vision_pilot": "vision-pilot",
    "vision-pilot": "vision-pilot",
    "vision_pilot-p150": "vision-pilot",
    "ae": "auto-e2e",
    "autoe2e": "auto-e2e",
    "auto_e2e": "auto-e2e",
    "auto-e2e": "auto-e2e",
    "auto_e2e-p150": "auto-e2e",
}


class CesConfigError(ValueError):
    """Invalid or unreadable ces_demo.ini."""


def default_config_path() -> Path:
    return Path(__file__).resolve().parent.parent / "config" / "ces_demo.ini"


def parse_size(text: str) -> Tuple[int, int]:
    m = SIZE_RE.match((text or "").strip().lower())
    if not m:
        raise CesConfigError(f"size must be WxH, got {text!r}")
    w, h = int(m.group(1)), int(m.group(2))
    if w < 640 or h < 360:
        raise CesConfigError(f"display size too small: {w}x{h}")
    return w, h


@dataclass(frozen=True)
class ModelConfig:
    key: str
    side: str
    display_name: str
    subtitle: str
    package: str
    repo: str
    revision: str
    revision_short: str
    image: str
    image_digest: str
    app: str
    profile: str
    container: str
    chip: int
    failover_chip: int
    board: int
    port: int
    env_prefix: str
    dispatch: str
    num_cqs: int
    weights_repo: str
    weights_revision: str
    license: str
    rate_hz: float
    request_timeout_s: float
    ref_device_ms: float
    ref_call_ms: float
    ref_fps: float
    est_cold_s: int
    extra: Dict[str, str]

    @property
    def host_url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    @property
    def in_network_url(self) -> str:
        return f"http://{self.container}:{self.port}"

    def lock_file(self, template: str) -> str:
        return template.format(chip=self.chip)

    def to_dict(self, lock_template: str) -> Dict[str, Any]:
        return {
            "key": self.key,
            "side": self.side,
            "display_name": self.display_name,
            "subtitle": self.subtitle,
            "package": self.package,
            "repo": self.repo,
            "revision": self.revision,
            "revision_short": self.revision_short,
            "image": self.image,
            "image_digest": self.image_digest,
            "app": self.app,
            "profile": self.profile,
            "container": self.container,
            "chip": self.chip,
            "failover_chip": self.failover_chip,
            "board": self.board,
            "port": self.port,
            "env_prefix": self.env_prefix,
            "dispatch": self.dispatch,
            "num_cqs": self.num_cqs,
            "weights_repo": self.weights_repo,
            "weights_revision": self.weights_revision,
            "license": self.license,
            "rate_hz": self.rate_hz,
            "request_timeout_s": self.request_timeout_s,
            "ref_device_ms": self.ref_device_ms,
            "ref_call_ms": self.ref_call_ms,
            "ref_fps": self.ref_fps,
            "est_cold_s": self.est_cold_s,
            "host_url": self.host_url,
            "in_network_url": self.in_network_url,
            "lock_file": self.lock_file(lock_template),
            "extra": dict(self.extra),
        }


@dataclass(frozen=True)
class CesConfig:
    path: Path
    platform: Dict[str, Any]
    host: Dict[str, Any]
    display: Dict[str, Any]
    dataset: Dict[str, Any]
    booth: Dict[str, Any]
    models: Dict[str, ModelConfig]

    def resolve_model(self, name: str) -> ModelConfig:
        k = MODEL_ALIASES.get((name or "").strip().lower(), (name or "").strip().lower())
        if k not in self.models:
            raise CesConfigError(f"unknown model {name!r}; expected one of {sorted(self.models)}")
        return self.models[k]

    def lock_for(self, chip: int) -> str:
        return str(self.host["chip_lock_template"]).format(chip=int(chip))

    def validate(self) -> List[str]:
        probs: List[str] = []
        chip_count = int(self.platform["chip_count"])
        if chip_count < 2:
            probs.append(f"platform.chip_count must be >= 2 for dual-model CES demo, got {chip_count}")
        if self.host["default_launcher"] not in VALID_LAUNCHERS:
            probs.append(f"host.default_launcher={self.host['default_launcher']!r} not in {VALID_LAUNCHERS}")
        if self.host["device_select_mode"] not in VALID_SELECT_MODES:
            probs.append(f"host.device_select_mode={self.host['device_select_mode']!r} not in {VALID_SELECT_MODES}")
        if self.display["gl_mode"] not in VALID_GL_MODES:
            probs.append(f"display.gl_mode={self.display['gl_mode']!r} not in {VALID_GL_MODES}")
        for sk in ("default_size", "fallback_size"):
            try:
                parse_size(self.display[sk])
            except CesConfigError as exc:
                probs.append(f"display.{sk}: {exc}")
        if "{chip}" not in str(self.host["chip_lock_template"]):
            probs.append("host.chip_lock_template must contain '{chip}' for per-chip locking")
        if not SAFE_CONTAINER_RE.match(str(self.host["network"])):
            probs.append(f"host.network={self.host['network']!r} is not a safe Docker network name")
        val_scenes = set(self.dataset["validated_scenes"])
        for s in self.dataset["default_scenes"]:
            if s not in val_scenes:
                probs.append(f"dataset.default_scenes contains {s!r} not in validated_scenes")
        if set(self.models) != {"vision-pilot", "auto-e2e"}:
            probs.append(f"expected models {{'vision-pilot', 'auto-e2e'}}, got {sorted(self.models)}")

        seen_chips: Dict[int, str] = {}
        seen_ports: Dict[int, str] = {}
        seen_containers: Dict[str, str] = {}
        seen_sides: Dict[str, str] = {}
        for key, m in self.models.items():
            if not HEX40_RE.match(m.revision):
                probs.append(f"{key}.revision={m.revision!r} is not a 40-char hex SHA")
            if not m.revision.startswith(m.revision_short):
                probs.append(f"{key}.revision_short={m.revision_short!r} is not a prefix of revision")
            if not DIGEST_RE.match(m.image_digest):
                probs.append(f"{key}.image_digest={m.image_digest!r} is not a sha256 digest")
            if not HEX40_RE.match(m.weights_revision):
                probs.append(f"{key}.weights_revision={m.weights_revision!r} is not a 40-char hex SHA")
            if m.dispatch not in VALID_DISPATCH:
                probs.append(f"{key}.dispatch={m.dispatch!r} not in {VALID_DISPATCH}")
            if m.num_cqs not in (1, 2):
                probs.append(f"{key}.num_cqs={m.num_cqs} must be 1 or 2")
            if not (0 <= m.chip < chip_count):
                probs.append(f"{key}.chip={m.chip} outside 0..{chip_count - 1}")
            if not (0 <= m.failover_chip < chip_count) or m.failover_chip == m.chip:
                probs.append(f"{key}.failover_chip={m.failover_chip} invalid for chip={m.chip}")
            if not (1024 <= m.port <= 65535):
                probs.append(f"{key}.port={m.port} outside 1024..65535")
            if not SAFE_CONTAINER_RE.match(m.container):
                probs.append(f"{key}.container={m.container!r} invalid")
            if m.chip in seen_chips:
                probs.append(f"chip collision: {key} and {seen_chips[m.chip]} both use chip {m.chip}")
            seen_chips[m.chip] = key
            if m.port in seen_ports:
                probs.append(f"port collision: {key} and {seen_ports[m.port]} both use port {m.port}")
            seen_ports[m.port] = key
            if m.container in seen_containers:
                probs.append(f"container collision: {key} and {seen_containers[m.container]}")
            seen_containers[m.container] = key
            if m.side in seen_sides:
                probs.append(f"side collision: {key} and {seen_sides[m.side]} both on {m.side}")
            seen_sides[m.side] = key
        return probs

    def to_dict(self) -> Dict[str, Any]:
        tpl = str(self.host["chip_lock_template"])
        return {
            "config_path": str(self.path),
            "platform": dict(self.platform),
            "host": dict(self.host),
            "display": dict(self.display),
            "dataset": dict(self.dataset),
            "booth": dict(self.booth),
            "models": {k: m.to_dict(tpl) for k, m in self.models.items()},
        }


def _env_override(environ: Mapping[str, str], name: str, fallback: str) -> str:
    if name in environ:
        return environ[name]
    return fallback


def load_config(path: Optional[Path] = None, *, environ: Optional[Mapping[str, str]] = None) -> CesConfig:
    env = os.environ if environ is None else environ
    cfg_path = Path(path or env.get("CES_DEMO_CONFIG") or default_config_path()).expanduser().resolve()
    if not cfg_path.is_file():
        raise CesConfigError(f"config file not found: {cfg_path}")
    cp = configparser.ConfigParser(interpolation=None)
    cp.read(cfg_path, encoding="utf-8")
    for sec in ("platform", "host", "display", "dataset", "booth", "model.vision-pilot", "model.auto-e2e"):
        if not cp.has_section(sec):
            raise CesConfigError(f"missing required section [{sec}] in {cfg_path}")

    p = cp["platform"]
    platform = {
        "name": p["name"],
        "arch": p["arch"],
        "board": p["board"],
        "board_count": int(p["board_count"]),
        "chip_count": int(p["chip_count"]),
        "expect_kmd": _env_override(env, "CES_EXPECT_KMD", p["expect_kmd"]),
        "expect_fw": _env_override(env, "CES_EXPECT_FW", p["expect_fw"]),
        "min_docker_major": int(p["min_docker_major"]),
        "min_hugepages_1g": int(p["min_hugepages_1g"]),
        "rmem_max_min": int(p["rmem_max_min"]),
        "gpu_vendor": p["gpu_vendor"],
        "display_output": p["display_output"],
    }

    h = cp["host"]
    host = {
        "network": _env_override(env, "CES_DOCKER_NET", h["network"]),
        "namespace": h["namespace"],
        "autoware_image": _env_override(env, "CES_AW_IMAGE", h["autoware_image"]),
        "derived_image": _env_override(env, "CES_AW_DERIVED_IMAGE", h["derived_image"]),
        "chip_lock_template": _env_override(env, "CES_CHIP_LOCK_TEMPLATE", h["chip_lock_template"]),
        "default_launcher": _env_override(env, "CES_LAUNCHER", h["default_launcher"]),
        "device_select_mode": _env_override(env, "CES_DEVICE_SELECT_MODE", h["device_select_mode"]),
        "lock_wait_s": int(h["lock_wait_s"]),
        "boot_timeout_s": int(h["boot_timeout_s"]),
        "boot_stop_wait_s": int(h["boot_stop_wait_s"]),
        "stop_grace_s": int(h["stop_grace_s"]),
        "stop_wait_s": int(h["stop_wait_s"]),
        "cold_cache_bytes": int(h["cold_cache_bytes"]),
        "min_disk_gb": int(h["min_disk_gb"]),
    }

    d = cp["display"]
    display = {
        "default_size": d["default_size"],
        "fallback_size": d["fallback_size"],
        "fps": int(d["fps"]),
        "chrome_top_px": int(d["chrome_top_px"]),
        "chrome_bottom_px": int(d["chrome_bottom_px"]),
        "gl_mode": _env_override(env, "CES_GL_MODE", d["gl_mode"]),
        "llvmpipe_threads": int(d["llvmpipe_threads"]),
        "view_distance_m": float(d["view_distance_m"]),
        "view_pitch_rad": float(d["view_pitch_rad"]),
        "focal_x_m": float(d["focal_x_m"]),
        "near_clip_m": float(d["near_clip_m"]),
    }

    ds = cp["dataset"]
    dataset = {
        "name": ds["name"],
        "hf_repo": ds["hf_repo"],
        "version": ds["version"],
        "license": ds["license"],
        "attribution_url": ds["attribution_url"],
        "vp_virtual_hfov_deg": float(ds["vp_virtual_hfov_deg"]),
        "vp_virtual_width": int(ds["vp_virtual_width"]),
        "vp_virtual_height": int(ds["vp_virtual_height"]),
        "default_scenes": ds["default_scenes"].split(),
        "validated_scenes": ds["validated_scenes"].split(),
        "replay_hz": float(ds["replay_hz"]),
        "autoe2e_hz": float(ds["autoe2e_hz"]),
        "tf_interp_hz": float(ds["tf_interp_hz"]),
        "ego_height_m": float(ds["ego_height_m"]),
    }

    b = cp["booth"]
    booth = {
        "target_hours": int(b["target_hours"]),
        "watchdog_poll_s": int(b["watchdog_poll_s"]),
        "health_fail_threshold": int(b["health_fail_threshold"]),
        "restart_cooldown_s": int(b["restart_cooldown_s"]),
        "max_restarts_per_hour": int(b["max_restarts_per_hour"]),
        "log_retention_days": int(b["log_retention_days"]),
    }

    standard_keys = {
        "side", "display_name", "subtitle", "package", "repo", "revision", "revision_short",
        "image", "image_digest", "app", "profile", "container", "chip", "failover_chip",
        "board", "port", "env_prefix", "dispatch", "num_cqs", "weights_repo",
        "weights_revision", "license", "rate_hz", "request_timeout_s", "ref_device_ms",
        "ref_call_ms", "ref_fps", "est_cold_s",
    }
    models: Dict[str, ModelConfig] = {}
    for sec in cp.sections():
        if not sec.startswith("model."):
            continue
        key = sec.split(".", 1)[1]
        ms = cp[sec]
        env_key = key.upper().replace("-", "_")
        chip_default = int(ms["chip"])
        failover_default = int(ms["failover_chip"])
        chip = int(_env_override(env, f"CES_{env_key}_CHIP", ms["chip"]))
        if f"CES_{env_key}_FAILOVER_CHIP" in env:
            failover_chip = int(env[f"CES_{env_key}_FAILOVER_CHIP"])
        elif chip == failover_default and chip != chip_default:
            # Automatic failover swap: promoting failover_chip -> active chip makes original chip the spare.
            failover_chip = chip_default
        else:
            failover_chip = failover_default
        port = int(_env_override(env, f"CES_{env_key}_PORT", ms["port"]))
        dispatch = _env_override(env, f"CES_{env_key}_DISPATCH", ms["dispatch"]).strip().lower()
        num_cqs = int(_env_override(env, f"CES_{env_key}_NUM_CQS", ms["num_cqs"]))
        extra = {k: v for k, v in ms.items() if k not in standard_keys}
        models[key] = ModelConfig(
            key=key,
            side=ms["side"],
            display_name=ms["display_name"],
            subtitle=ms["subtitle"],
            package=ms["package"],
            repo=ms["repo"],
            revision=ms["revision"],
            revision_short=ms["revision_short"],
            image=ms["image"],
            image_digest=ms["image_digest"],
            app=ms["app"],
            profile=ms["profile"],
            container=ms["container"],
            chip=chip,
            failover_chip=failover_chip,
            board=int(ms["board"]),
            port=port,
            env_prefix=ms["env_prefix"],
            dispatch=dispatch,
            num_cqs=num_cqs,
            weights_repo=ms["weights_repo"],
            weights_revision=ms["weights_revision"],
            license=ms["license"],
            rate_hz=float(ms["rate_hz"]),
            request_timeout_s=float(ms["request_timeout_s"]),
            ref_device_ms=float(ms["ref_device_ms"]),
            ref_call_ms=float(ms["ref_call_ms"]),
            ref_fps=float(ms["ref_fps"]),
            est_cold_s=int(ms["est_cold_s"]),
            extra=extra,
        )

    return CesConfig(path=cfg_path, platform=platform, host=host, display=display,
                     dataset=dataset, booth=booth, models=models)


def _emit_shell(prefix: str, mapping: Mapping[str, Any]) -> str:
    lines: List[str] = []
    for k, v in mapping.items():
        if isinstance(v, (dict, list)):
            val = " ".join(str(x) for x in v) if isinstance(v, list) else json.dumps(v)
        else:
            val = str(v)
        lines.append(f"{prefix}_{k.upper()}={shlex.quote(val)}")
    return "\n".join(lines)


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Inspect and validate ces-demo/demo-1/config/ces_demo.ini")
    sub = ap.add_subparsers(dest="cmd", required=True)

    for name in ("check", "show", "host"):
        sp = sub.add_parser(name)
        sp.add_argument("--config", type=Path, default=None)
        if name == "show":
            sp.add_argument("--json", action="store_true")
        if name == "host":
            sp.add_argument("--shell", action="store_true")

    sm = sub.add_parser("model")
    sm.add_argument("name")
    sm.add_argument("--config", type=Path, default=None)
    sm.add_argument("--shell", action="store_true")

    args = ap.parse_args(argv)
    try:
        cfg = load_config(args.config)
    except CesConfigError as exc:
        print(f"ces_config: ERROR: {exc}", file=sys.stderr)
        return 2

    if args.cmd == "check":
        probs = cfg.validate()
        if probs:
            for item in probs:
                print(f"FAIL: {item}", file=sys.stderr)
            return 1
        print(f"OK: {cfg.path} ({len(cfg.models)} models, {cfg.platform['chip_count']} chips on {cfg.platform['name']})")
        return 0

    if args.cmd == "show":
        if args.json:
            print(json.dumps(cfg.to_dict(), indent=2))
            return 0
        print(f"CES Demo Config: {cfg.path}")
        print(f"  Platform : {cfg.platform['name']} ({cfg.platform['board']} x{cfg.platform['board_count']} = "
              f"{cfg.platform['chip_count']} chips, KMD={cfg.platform['expect_kmd']}, FW={cfg.platform['expect_fw']})")
        print(f"  Display  : {cfg.display['default_size']} (fallback {cfg.display['fallback_size']}) @ "
              f"{cfg.display['fps']} fps, GL={cfg.display['gl_mode']}")
        print(f"  Dataset  : {cfg.dataset['name']} ({', '.join(cfg.dataset['default_scenes'])}; "
              f"{len(cfg.dataset['validated_scenes'])} validated)")
        print(f"  Network  : {cfg.host['network']} (launcher={cfg.host['default_launcher']}, "
              f"device_select={cfg.host['device_select_mode']})")
        for key in ("vision-pilot", "auto-e2e"):
            m = cfg.models[key]
            print(f"  [{m.side.upper():5s}] {key:13s} chip={m.chip} (board {m.board}, failover={m.failover_chip}) "
                  f"port={m.port} dispatch={m.dispatch} cqs={m.num_cqs} "
                  f"url={m.in_network_url} rev={m.revision_short} lock={cfg.lock_for(m.chip)}")
        return 0

    if args.cmd == "host":
        flat = {**cfg.platform, **cfg.host, **cfg.display,
                "default_scenes": " ".join(cfg.dataset["default_scenes"]),
                "validated_scenes": " ".join(cfg.dataset["validated_scenes"]),
                "replay_hz": cfg.dataset["replay_hz"],
                "autoe2e_hz": cfg.dataset["autoe2e_hz"]}
        if args.shell:
            print(_emit_shell("CFG", flat))
        else:
            print(json.dumps(flat, indent=2))
        return 0

    if args.cmd == "model":
        try:
            m = cfg.resolve_model(args.name)
        except CesConfigError as exc:
            print(f"ces_config: ERROR: {exc}", file=sys.stderr)
            return 2
        data = m.to_dict(cfg.host["chip_lock_template"])
        if args.shell:
            flat = {k: v for k, v in data.items() if k != "extra"}
            for ek, ev in m.extra.items():
                flat[f"extra_{ek}"] = ev
            print(_emit_shell("MOD", flat))
        else:
            print(json.dumps(data, indent=2))
        return 0

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
