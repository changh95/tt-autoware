#!/usr/bin/env python3
"""Extract selected PandaSet sequences from the Hugging Face mirror WITHOUT downloading the 44.5 GB zip.

PandaSet's official download route is gone (pandaset.org DNS broken, Scale pages 404). The only verified source
is the unaffiliated mirror huggingface.co/datasets/georghess/pandaset, one file `pandaset.zip` (44,520,528,731 B).
That file honours HTTP Range, so this tool reads the zip central directory (about 10 MB), then fetches only the
members of the chosen sequences (about 0.45 GB each).

Python 3 standard library only. Run it isolated: `python3 -I scripts/data/pandaset_extract.py ...`

  # what would be fetched (touches only the central directory)
  python3 -I scripts/data/pandaset_extract.py --seq 019 090 --dry-run
  # fetch + verify (default --out is $TTAW_DATA/pandaset, from `source scripts/env.sh`)
  python3 -I scripts/data/pandaset_extract.py --seq 019 090
  # re-verify what is on disk against the live central directory (or --offline: against the saved manifest)
  python3 -I scripts/data/pandaset_extract.py --seq 019 090 --verify [--offline]
  # table of every sequence in the archive (files, MB, whether semseg exists)
  python3 -I scripts/data/pandaset_extract.py --list

Result (the zip's leading `pandaset/` directory is stripped, so --out is the dataset directory itself and is
what the devkit and pandaset2bag take as --dataset-dir):
  <out>/<seq>/{LICENSE.txt, camera/<6 cams>/{NN.jpg,intrinsics.json,poses.json,timestamps.json},
               lidar/{NN.pkl.gz,poses.json,timestamps.json}, annotations/{cuboids,semseg}/NN.pkl.gz, meta/*.json}
  <out>.provenance/{provenance.json, manifest.json, SHA256SUMS}      (kept OUTSIDE the dataset directory)

Integrity model, stated honestly. The zip's published sha256 (the Hub LFS oid, 6e2f978f...) can only be checked by
hashing all 44.5 GB, which this tool deliberately never downloads. What IS checked, per file: (1) the HEAD of the
pinned revision must report the expected size, LFS sha256, and commit; (2) every Range response must be HTTP 206
with a matching Content-Range total; (3) each member is inflated and its size and CRC32 must equal the zip central
directory entry (CRC32 catches corruption, not tampering); (4) a second pass re-reads every file from disk and
re-checks size and CRC32, and records sha256 per file in SHA256SUMS (a local trust-on-first-use record, usable
with `sha256sum -c`). Nothing is ever unpickled: the *.pkl.gz files are only written to disk here; scan them with
scripts/data/scan_pickles.sh before anything loads them.

Per-member cap: read_member sizes its Range request and its bounded inflate from the central directory entry, so a
lying entry could ask for gigabytes. Members whose compressed or uncompressed size exceeds --max-member-mb (default
256; the largest member of the whole archive is 4.6 MB) are refused with an error before anything is requested.

No credentials are read or sent. The presigned CDN URL that Hugging Face redirects to is never printed or stored.
"""
import argparse
import datetime
import fcntl
import hashlib
import json
import os
import re
import struct
import sys
import threading
import time
import urllib.error
import urllib.request
import zipfile
import zlib
from concurrent.futures import ThreadPoolExecutor

TOOL_VERSION = "1.0"
REPO = "georghess/pandaset"
REVISION = "e2e123aea3b3132c67f4b395ec6120f63e190271"          # HF dataset sha, last modified 2024-04-25
URL = f"https://huggingface.co/datasets/{REPO}/resolve/{REVISION}/pandaset.zip"
EXPECT_SIZE = 44520528731                                        # x-linked-size, verified 2026-11-20
EXPECT_SHA256 = "6e2f978fe8e98a8708ca00acae86415096868eccc2effe9826db57514582433e"   # x-linked-etag == LFS oid
UA = f"ttaw-pandaset-extract/{TOOL_VERSION}"
MiB = 1 << 20
MAX_MEMBER_BYTES = 256 * MiB                                     # per-member cap (compressed and uncompressed), --max-member-mb

_SEQ_RE = re.compile(r"^\d{3}$")
_RANGE_RE = re.compile(r"^bytes (\d+)-(\d+)/(\d+)$")


def log(msg):
    print(msg, file=sys.stderr, flush=True)


# --------------------------------------------------------------------------- HTTP / Range plumbing
class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


_NOREDIR = urllib.request.build_opener(_NoRedirect)
_cdn = {"url": None, "gen": 0, "info": None}
_cdn_lock = threading.Lock()


def _origin_head():
    """HEAD the pinned resolve URL WITHOUT following the redirect: returns (headers, redirect_target_or_None)."""
    req = urllib.request.Request(URL, method="HEAD", headers={"User-Agent": UA})
    try:
        with _NOREDIR.open(req, timeout=60) as r:
            return r.headers, None
    except urllib.error.HTTPError as e:
        if e.code in (301, 302, 303, 307, 308):
            return e.headers, e.headers.get("Location")
        raise


def _check_origin(h):
    """The pinned revision is immutable, so any drift is an error, not a warning."""
    size = int(h.get("x-linked-size", h.get("content-length", "-1")))
    etag = (h.get("x-linked-etag") or "").strip('"')
    commit = h.get("x-repo-commit")
    problems = []
    if size != EXPECT_SIZE:
        problems.append(f"size {size} != expected {EXPECT_SIZE}")
    if etag != EXPECT_SHA256:
        problems.append(f"x-linked-etag {etag!r} != expected sha256 {EXPECT_SHA256}")
    if commit and commit != REVISION:
        problems.append(f"x-repo-commit {commit} != pinned revision {REVISION}")
    if problems:
        raise SystemExit("ERROR: mirror does not match the pinned revision: " + "; ".join(problems))
    return {"size": size, "sha256": etag, "repo_commit": commit, "xet_hash": h.get("x-xet-hash")}


def resolve(force_if_gen=None):
    """Resolve (or re-resolve after an error) the short-lived presigned CDN URL. Thread-safe."""
    with _cdn_lock:
        if _cdn["url"] is not None and force_if_gen is not None and force_if_gen != _cdn["gen"]:
            return _cdn["url"], _cdn["gen"]           # another thread already refreshed it
        if _cdn["url"] is not None and force_if_gen is None:
            return _cdn["url"], _cdn["gen"]
        headers, loc = _origin_head()
        _cdn["info"] = _check_origin(headers)
        _cdn["url"] = loc or URL
        _cdn["gen"] += 1
        return _cdn["url"], _cdn["gen"]


def rng(a, b, clamp=False, retries=5):
    """Fetch bytes [a, b] (inclusive). Insists on HTTP 206 + a consistent Content-Range (a server that ignores
    Range would otherwise stream the whole 44.5 GB into memory)."""
    for i in range(retries):
        url, gen = resolve()
        try:
            req = urllib.request.Request(url, headers={"Range": f"bytes={a}-{b}", "User-Agent": UA})
            with urllib.request.urlopen(req, timeout=120) as r:
                if r.status != 206:
                    raise IOError(f"server ignored Range (HTTP {r.status})")
                m = _RANGE_RE.match(r.headers.get("Content-Range", ""))
                if not m or int(m.group(1)) != a or int(m.group(3)) != EXPECT_SIZE:
                    raise IOError(f"unexpected Content-Range {r.headers.get('Content-Range')!r} for {a}-{b}")
                last = int(m.group(2))
                data = r.read()
            if len(data) != last - a + 1:
                raise IOError(f"short read {len(data)} != {last - a + 1}")
            if len(data) != b - a + 1 and not clamp:
                raise IOError(f"short read {len(data)} != {b - a + 1}")
            return data
        except SystemExit:
            raise
        except Exception as e:                                    # network, 403 on an expired URL, short read
            if i == retries - 1:
                raise IOError(f"range {a}-{b} failed after {retries} attempts: {type(e).__name__}: {e}") from None
            time.sleep(min(2 ** i, 16))
            try:
                resolve(force_if_gen=gen)
            except SystemExit:
                raise
            except Exception:                                     # e.g. a 429 on the resolver: next loop retries
                pass


class _SparseZipFile:
    """Minimal read-only file object over the remote zip: serves the 1 MiB tail from memory and issues one
    Range request for the central directory if it starts before that tail. Lets `zipfile` do the parsing
    (zip64 included) with correct absolute offsets."""

    def __init__(self, size, tail):
        self.size, self.tail, self.pos = size, tail, 0

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, off, whence=0):
        self.pos = off if whence == 0 else (self.pos + off if whence == 1 else self.size + off)
        return self.pos

    def read(self, n=-1):
        if n is None or n < 0:
            n = self.size - self.pos
        a, e = self.pos, min(self.size, self.pos + n)
        t0 = self.size - len(self.tail)
        out = self.tail[a - t0:e - t0] if a >= t0 else rng(a, e - 1)
        self.pos += len(out)
        return out


def central_directory():
    resolve()
    origin = dict(_cdn["info"])
    tail = rng(EXPECT_SIZE - MiB, EXPECT_SIZE - 1)
    zf = zipfile.ZipFile(_SparseZipFile(EXPECT_SIZE, tail))
    return zf.infolist(), origin


# --------------------------------------------------------------------------- selection helpers
def member_rel(zi):
    """Zip member -> path relative to --out (strips the leading 'pandaset/'); None for anything unsafe."""
    name = zi.filename
    parts = name.split("/")
    if len(parts) < 3 or parts[0] != "pandaset" or not _SEQ_RE.match(parts[1]):
        return None
    if any(p in ("", ".", "..") or "\\" in p or "\0" in p or ":" in p for p in parts[1:]):
        return None
    if (zi.external_attr >> 16) & 0o170000 == 0o120000:           # symlink entry: never materialise
        return None
    return "/".join(parts[1:])


def category(rel):
    p = rel.split("/")
    if p[1] == "LICENSE.txt":
        return "license"
    if p[1] == "annotations" and len(p) > 2:
        return "annotations/" + p[2]
    return p[1]


def select(infos, seqs, only):
    avail = {}
    for zi in infos:
        if zi.is_dir():
            continue
        parts = zi.filename.split("/")
        if len(parts) > 2 and parts[0] == "pandaset" and _SEQ_RE.match(parts[1]):
            avail.setdefault(parts[1], []).append(zi)
    missing = [s for s in seqs if s not in avail]
    if missing:
        raise SystemExit(f"ERROR: sequence(s) not in archive: {missing}. {len(avail)} available: "
                         f"{min(avail)}..{max(avail)} (see --list)")
    chosen, unsafe = [], []
    for s in seqs:
        for zi in avail[s]:
            rel = member_rel(zi)
            if rel is None:
                unsafe.append(zi.filename)
            elif only is None or only in zi.filename:
                chosen.append((rel, zi))
    if unsafe:
        raise SystemExit(f"ERROR: unsafe or unexpected archive member(s), refusing: {unsafe[:5]}")
    chosen.sort(key=lambda t: t[0])
    return chosen, avail


# --------------------------------------------------------------------------- fetch + verify one member
def file_crc_sha(path):
    crc, sha = 0, hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(MiB)
            if not b:
                break
            crc = zlib.crc32(b, crc)
            sha.update(b)
    return crc & 0xFFFFFFFF, sha.hexdigest()


def check_member_size(zi, max_bytes=MAX_MEMBER_BYTES):
    """Refuse (ValueError, not retried) a member whose central-directory sizes exceed the per-member cap: they size the
    Range request and the inflate buffer, so an absurd or lying entry must never reach them."""
    if zi.compress_size > max_bytes or zi.file_size > max_bytes:
        raise ValueError(f"refusing {zi.filename}: compressed {zi.compress_size} B / uncompressed {zi.file_size} B "
                         f"exceeds the per-member cap of {max_bytes} B (raise it with --max-member-mb)")


def read_member(zi, max_bytes=MAX_MEMBER_BYTES):
    """One logical read of a member: local header + payload via Range, inflate, check size + CRC32."""
    check_member_size(zi, max_bytes)
    off = zi.header_offset
    blob = rng(off, off + 30 + len(zi.filename.encode("utf-8")) + 64 + zi.compress_size - 1, clamp=True)
    if blob[:4] != b"PK\x03\x04":
        raise IOError(f"bad local header signature for {zi.filename}")
    nl, el = struct.unpack("<HH", blob[26:30])
    start = 30 + nl + el
    if start + zi.compress_size > len(blob):                      # local extra field longer than the guess
        blob = rng(off, off + start + zi.compress_size - 1)
    raw = blob[start:start + zi.compress_size]
    if len(raw) != zi.compress_size:
        raise IOError(f"truncated payload for {zi.filename}")
    if zi.compress_type == zipfile.ZIP_DEFLATED:
        d = zlib.decompressobj(-15)
        data = d.decompress(raw, zi.file_size + 1)                # bounded: a lying header cannot balloon memory
        if not d.eof or d.unconsumed_tail:
            raise IOError(f"deflate stream did not end cleanly for {zi.filename}")
    elif zi.compress_type == zipfile.ZIP_STORED:
        data = raw
    else:
        raise IOError(f"unsupported compression {zi.compress_type} for {zi.filename}")
    if len(data) != zi.file_size:
        raise IOError(f"size mismatch {zi.filename}: {len(data)} != {zi.file_size}")
    if (zlib.crc32(data) & 0xFFFFFFFF) != zi.CRC:
        raise IOError(f"crc32 mismatch {zi.filename}")
    return data


def fetch_member(rel, zi, out, max_bytes=MAX_MEMBER_BYTES):
    """Returns bytes written (0 if the file on disk already has the right size and CRC32)."""
    dest = os.path.join(out, rel)
    if os.path.isfile(dest) and os.path.getsize(dest) == zi.file_size and file_crc_sha(dest)[0] == zi.CRC:
        return 0
    last = None
    for attempt in range(3):                                      # a CRC failure is retried like a network one
        try:
            data = read_member(zi, max_bytes)
            break
        except IOError as e:
            last = e
            time.sleep(1 + attempt)
    else:
        raise last
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    with open(dest + ".part", "wb") as f:
        f.write(data)
    os.replace(dest + ".part", dest)
    return len(data)


def verify_files(out, chosen, expected=None):
    """Second pass, from DISK: size + CRC32 against the central directory (or the saved manifest), plus sha256.
    chosen: [(rel, ZipInfo)] ; expected: {rel: (size, crc)} overrides the zip entries (offline mode).
    Returns (problems, {rel: {size, crc32, sha256}})."""
    problems, rows = [], {}

    def one(item):
        rel, zi = item
        p = os.path.join(out, rel)
        want_size, want_crc = expected[rel] if expected else (zi.file_size, zi.CRC)
        if not os.path.isfile(p):
            return rel, None, f"missing: {rel}"
        size = os.path.getsize(p)
        if size != want_size:
            return rel, None, f"size {size} != {want_size}: {rel}"
        crc, sha = file_crc_sha(p)
        if crc != want_crc:
            return rel, None, f"crc32 {crc:08x} != {want_crc:08x}: {rel}"
        return rel, {"size": size, "crc32": f"{crc:08x}", "sha256": sha}, None

    with ThreadPoolExecutor(8) as ex:
        for rel, row, err in ex.map(one, chosen):
            if err:
                problems.append(err)
            else:
                rows[rel] = row
    return problems, rows


def strays(out, seqs, chosen):
    """Files under <out>/<seq>/ that the archive does not contain (e.g. leftover .part files)."""
    known = {rel for rel, _ in chosen}
    found = []
    for s in seqs:
        for root, _dirs, files in os.walk(os.path.join(out, s)):
            for f in files:
                rel = os.path.relpath(os.path.join(root, f), out)
                if rel not in known:
                    found.append(rel)
    return sorted(found)


# --------------------------------------------------------------------------- layout / content sanity (no pickles)
CAMERAS = ("back_camera", "front_camera", "front_left_camera", "front_right_camera", "left_camera", "right_camera")
FRAMES = 80


def jpeg_info(path):
    """(width, height) from the first SOF marker, or None; also requires the SOI/EOI markers."""
    with open(path, "rb") as f:
        b = f.read()
    if b[:2] != b"\xff\xd8" or b[-2:] != b"\xff\xd9":
        return None
    i = 2
    while i + 9 < len(b):
        if b[i] != 0xFF:
            return None
        m = b[i + 1]
        if m in (0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7, 0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF):
            return struct.unpack(">HH", b[i + 5:i + 9])[::-1]       # SOF: len(2) precision(1) height(2) width(2)
        i += 2 + struct.unpack(">H", b[i + 2:i + 4])[0]
    return None


def check_layout(out, seqs):
    """Structure of every extracted sequence: 80 frames per sensor, 6 cameras, JSON side files parse and have 80
    entries, JPEGs are whole 1920x1080 images, lidar timestamps are monotonic at about 10 Hz.
    Reads only JSON and JPEG headers. Returns (problems, per-sequence summary)."""
    problems, summary = [], {}

    def jload(path):
        with open(path) as f:
            return json.load(f)

    for s in seqs:
        d = os.path.join(out, s)
        sub = lambda *a: os.path.join(d, *a)
        names = lambda *a: set(os.listdir(sub(*a))) if os.path.isdir(sub(*a)) else set()
        want_frames = lambda ext: {f"{i:02d}{ext}" for i in range(FRAMES)}
        if not os.path.isfile(sub("LICENSE.txt")):
            problems.append(f"{s}: LICENSE.txt missing")
        cams = names("camera")
        if cams != set(CAMERAS):
            problems.append(f"{s}: cameras {sorted(cams)} != {sorted(CAMERAS)}")
        sizes = set()
        for c in sorted(cams):
            have = names("camera", c)
            if have != want_frames(".jpg") | {"intrinsics.json", "poses.json", "timestamps.json"}:
                problems.append(f"{s}/camera/{c}: unexpected file set ({len(have)} files)")
                continue
            for j in ("poses.json", "timestamps.json"):
                if len(jload(sub("camera", c, j))) != FRAMES:
                    problems.append(f"{s}/camera/{c}/{j}: not {FRAMES} entries")
            bad = [f for f in sorted(have) if f.endswith(".jpg") and jpeg_info(sub("camera", c, f)) is None]
            if bad:
                problems.append(f"{s}/camera/{c}: {len(bad)} truncated or unparsable JPEGs, e.g. {bad[0]}")
            sizes.add(jpeg_info(sub("camera", c, "00.jpg")))
        lid = names("lidar")
        if lid != want_frames(".pkl.gz") | {"poses.json", "timestamps.json"}:
            problems.append(f"{s}/lidar: unexpected file set ({len(lid)} files)")
        ts = jload(sub("lidar", "timestamps.json"))
        dt = [b - a for a, b in zip(ts, ts[1:])]
        if len(ts) != FRAMES or min(dt) <= 0 or not 0.08 < (sum(dt) / len(dt)) < 0.12:
            problems.append(f"{s}/lidar/timestamps.json: not {FRAMES} monotonic stamps at ~10 Hz")
        if len(jload(sub("lidar", "poses.json"))) != FRAMES:
            problems.append(f"{s}/lidar/poses.json: not {FRAMES} entries")
        if names("annotations", "cuboids") != want_frames(".pkl.gz"):
            problems.append(f"{s}/annotations/cuboids: not {FRAMES} frames")
        sem = names("annotations", "semseg")
        if sem and sem != want_frames(".pkl.gz") | {"classes.json"}:
            problems.append(f"{s}/annotations/semseg: partial")
        meta = names("meta")
        if meta != {"gps.json", "timestamps.json"}:
            problems.append(f"{s}/meta: unexpected files {sorted(meta)}")
        else:
            for j in meta:
                if len(jload(sub("meta", j))) != FRAMES:
                    problems.append(f"{s}/meta/{j}: not {FRAMES} entries")
        summary[s] = {"frames": FRAMES, "cameras": len(cams), "jpeg_sizes": sorted(str(x) for x in sizes),
                      "lidar_hz": round(1 / (sum(dt) / len(dt)), 3) if dt else None,
                      "lidar_t0": ts[0] if ts else None, "duration_s": round(ts[-1] - ts[0], 2) if ts else None,
                      "semseg": bool(sem)}
    return problems, summary


# --------------------------------------------------------------------------- provenance
def load_json(path, default):
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, ValueError):
        return default


def write_atomic(path, text):
    with open(path + ".tmp", "w") as f:
        f.write(text)
    os.replace(path + ".tmp", path)


def seq_summary(chosen, partial):
    seqs = {}
    for rel, zi in chosen:
        s = seqs.setdefault(rel.split("/")[0], {"files": 0, "bytes": 0, "compressed_bytes": 0, "by_category": {}})
        s["files"] += 1
        s["bytes"] += zi.file_size
        s["compressed_bytes"] += zi.compress_size
        c = s["by_category"].setdefault(category(rel), {"files": 0, "bytes": 0})
        c["files"] += 1
        c["bytes"] += zi.file_size
        s["partial"] = bool(partial)
    return seqs


def write_provenance(meta, origin, n_entries, n_seqs, chosen, rows, partial, layout=None):
    os.makedirs(meta, exist_ok=True)
    manifest = load_json(os.path.join(meta, "manifest.json"), {"files": {}})["files"]
    manifest.update(rows)
    write_atomic(os.path.join(meta, "manifest.json"),
                 json.dumps({"files": dict(sorted(manifest.items()))}, indent=0, sort_keys=True) + "\n")
    write_atomic(os.path.join(meta, "SHA256SUMS"),
                 "".join(f"{v['sha256']}  {k}\n" for k, v in sorted(manifest.items())))
    prov = load_json(os.path.join(meta, "provenance.json"), {})
    prov.update({
        "tool": f"pandaset_extract.py {TOOL_VERSION}",
        "source": {"repo": f"https://huggingface.co/datasets/{REPO}", "revision": REVISION, "file": "pandaset.zip",
                   "size": origin["size"], "sha256_lfs_oid": origin["sha256"], "xet_hash": origin["xet_hash"],
                   "repo_commit_header": origin["repo_commit"], "license_tag": "cc-by-4.0",
                   "note": "unaffiliated third-party mirror; zip sha256 NOT re-computed (44.5 GB not downloaded)"},
        "archive": {"entries": n_entries, "sequences": n_seqs},
        "verified_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "verification": "per-file size+CRC32 vs zip central directory at download and again from disk; sha256 recorded",
    })
    prov.setdefault("sequences", {}).update(seq_summary(chosen, partial))
    for k, v in (layout or {}).items():
        prov["sequences"][k]["layout"] = v
    write_atomic(os.path.join(meta, "provenance.json"), json.dumps(prov, indent=2, sort_keys=True) + "\n")


# --------------------------------------------------------------------------- CLI
def fmt_mb(n):
    return f"{n / 1e6:9.1f} MB"


def print_selection(chosen, out):
    seqs = seq_summary(chosen, False)
    comp = {}
    for _rel, zi in chosen:
        comp[zi.compress_type] = comp.get(zi.compress_type, 0) + 1
    for s, v in sorted(seqs.items()):
        print(f"sequence {s}: {v['files']} files, {fmt_mb(v['bytes'])} uncompressed, "
              f"{fmt_mb(v['compressed_bytes'])} to download")
        for c, cv in sorted(v["by_category"].items()):
            print(f"    {c:<22} {cv['files']:5d} files {fmt_mb(cv['bytes'])}")
    tot = sum(zi.file_size for _r, zi in chosen)
    dl = sum(zi.compress_size for _r, zi in chosen)
    have = sum(1 for rel, zi in chosen
               if os.path.isfile(os.path.join(out, rel)) and os.path.getsize(os.path.join(out, rel)) == zi.file_size)
    print(f"total: {len(chosen)} files, {fmt_mb(tot)} uncompressed, {fmt_mb(dl)} over the wire; "
          f"{have} already present with matching size; compression types {dict(sorted(comp.items()))}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=os.path.join(os.environ["TTAW_DATA"], "pandaset") if os.environ.get("TTAW_DATA") else None,
                    help="dataset directory to write (default: $TTAW_DATA/pandaset)")
    ap.add_argument("--seq", nargs="+", help="3-digit sequence ids, e.g. 019 090")
    ap.add_argument("--dry-run", action="store_true", help="list what would be fetched; write nothing")
    ap.add_argument("--verify", action="store_true", help="only re-verify files already on disk")
    ap.add_argument("--offline", action="store_true", help="with --verify: compare against the saved manifest, no network")
    ap.add_argument("--list", action="store_true", help="print every sequence in the archive and exit")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--max-member-mb", type=int, default=MAX_MEMBER_BYTES // MiB, metavar="MB",
                    help="refuse any zip member larger than this, compressed or uncompressed (default %(default)s)")
    ap.add_argument("--only", help="substring filter on the member path (testing; marks the sequence partial)")
    a = ap.parse_args()

    if a.list:
        infos, origin = central_directory()
        seqs = {}
        for zi in infos:
            p = zi.filename.split("/")
            if not zi.is_dir() and len(p) > 2 and _SEQ_RE.match(p[1]):
                v = seqs.setdefault(p[1], [0, 0, False])
                v[0] += 1
                v[1] += zi.file_size
                v[2] = v[2] or "/annotations/semseg/" in zi.filename
        print(f"{len(infos)} entries, {len(seqs)} sequences; revision {REVISION}")
        for s, (n, b, sem) in sorted(seqs.items()):
            print(f"{s}  {n:4d} files {fmt_mb(b)}  semseg={'yes' if sem else 'no'}")
        return 0

    if not a.seq or not a.out:
        ap.error("--seq is required, and --out unless TTAW_DATA is set (source scripts/env.sh)")
    for s in a.seq:
        if not _SEQ_RE.match(s):
            ap.error(f"bad sequence id {s!r} (expected 3 digits)")
    if a.max_member_mb < 1:
        ap.error("--max-member-mb must be >= 1")
    cap = a.max_member_mb * MiB
    out = os.path.abspath(os.path.expanduser(a.out))
    meta = out.rstrip("/") + ".provenance"
    seqs = sorted(set(a.seq))

    if a.verify and a.offline:
        manifest = load_json(os.path.join(meta, "manifest.json"), {"files": {}})["files"]
        chosen = [(rel, None) for rel in sorted(manifest) if rel.split("/")[0] in set(seqs)]
        if not chosen:
            raise SystemExit(f"ERROR: no manifest entries for {seqs} in {meta}")
        expected = {rel: (m["size"], int(m["crc32"], 16)) for rel, m in manifest.items()}
        problems, rows = verify_files(out, chosen, expected)
        extra = strays(out, seqs, chosen)
        print(f"offline verify: {len(rows)} ok, {len(problems)} bad, {len(extra)} unexpected files under {out}")
        for p in problems + [f"unexpected: {x}" for x in extra]:
            print("  " + p)
        return 1 if problems or extra else 0

    t0 = time.time()
    infos, origin = central_directory()
    chosen, avail = select(infos, seqs, a.only)
    print(f"{len(infos)} entries / {len(avail)} sequences in archive (revision {REVISION[:12]}, "
          f"size {origin['size']}, lfs sha256 {origin['sha256'][:16]}...); central directory in {time.time() - t0:.1f}s")
    print_selection(chosen, out)
    if not a.verify:                                              # nothing is requested for an over-cap member
        try:
            for _rel, zi in chosen:
                check_member_size(zi, cap)
        except ValueError as e:
            raise SystemExit(f"ERROR: {e}")
    if a.dry_run:
        return 0

    lock_dir = os.path.dirname(out) or "."
    os.makedirs(out, exist_ok=True)
    lock = open(os.path.join(lock_dir, f".{os.path.basename(out)}.lock"), "w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        raise SystemExit("ERROR: another pandaset_extract.py is writing to this directory")

    if not a.verify:
        done = fetched = n_new = 0
        total = len(chosen)
        t0 = last = time.time()
        with ThreadPoolExecutor(a.workers) as ex:
            for n in ex.map(lambda t: fetch_member(t[0], t[1], out, cap), chosen):
                done += 1
                fetched += n
                n_new += n > 0
                if time.time() - last > 10:
                    last = time.time()
                    log(f"  {done}/{total} files, {fetched / 1e6:.0f} MB written, {last - t0:.0f}s")
        print(f"fetched {n_new} files / {fetched} bytes ({done} files checked) in {time.time() - t0:.0f}s into {out}")

    t1 = time.time()
    problems, rows = verify_files(out, chosen)
    extra = strays(out, seqs, chosen) if a.only is None else []
    print(f"verify from disk: {len(rows)} of {len(chosen)} files match size + CRC32 of the zip central directory "
          f"({time.time() - t1:.0f}s); {len(problems)} bad; {len(extra)} unexpected files")
    for p in problems + [f"unexpected: {x}" for x in extra]:
        print("  " + p)
    if problems:
        return 1
    layout = None
    if a.only is None:
        lay_problems, layout = check_layout(out, seqs)
        print(f"layout check: {len(seqs)} sequences, {len(lay_problems)} problems; "
              + "; ".join(f"{k}: {v['cameras']} cams x {v['frames']} frames {','.join(v['jpeg_sizes'])}, lidar {v['lidar_hz']} Hz "
                          f"over {v['duration_s']} s, semseg={'yes' if v['semseg'] else 'no'}" for k, v in sorted(layout.items())))
        for p in lay_problems:
            print("  " + p)
        if lay_problems:
            return 1
    if not a.verify:
        write_provenance(meta, origin, len(infos), len(avail), chosen, rows, a.only is not None, layout)
        print(f"provenance written to {meta}/ (provenance.json, manifest.json, SHA256SUMS)")
    return 1 if extra else 0


if __name__ == "__main__":
    sys.exit(main())
