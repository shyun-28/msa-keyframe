"""Local demo server for the project page's "Try It Yourself" section.

    .venv/bin/python server.py            # then open http://localhost:8000

Serves index.html and assets/, accepts LiDAR scans uploaded from the page or
reads a scan folder on this PC directly (no upload, no size cap), runs the same pipeline as run.py (KISS-ICP -> sampling -> OverlapTransformer /
small_gicp / iSAM2) and returns metrics, trajectories, keyframes and loops.
Binds to 127.0.0.1 only. Jobs run one at a time.

    .venv/bin/python server.py --public   # behind a tunnel (tools/public_demo.sh)

--public is for exposing the server to the internet through a tunnel: the
GitHub Pages copy of the page may call it (CORS), folders can only be opened
inside the dataset roots of configs/demo_datasets.yaml, uploads are capped per
file, per upload session and in total, and only a few jobs may wait at once.
Uploads (in both modes) are deleted JOB_TTL after their last file or job.
"""

import argparse
import glob
import hashlib
import json
import mimetypes
import os
import queue
import re
import shutil
import threading
import time
import traceback
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

import numpy as np
import yaml

from msa_slam import ROOT
from msa_slam.data import SCAN_EXTS, FolderScans, find_sidecars
from msa_slam.descriptors import make_descriptor
from msa_slam.frontend import make_frontend
from msa_slam.metrics import umeyama_se3
from msa_slam.pipeline import run_frontend, run_method

CFG = yaml.safe_load(open(os.path.join(ROOT, "configs", "kitti00.yaml")))
UPLOAD_DIR = os.path.join(ROOT, "results", "uploads")
DEMO_DIR = os.path.join(ROOT, "results", "demo")
LOCAL_CACHE_DIR = os.path.join(ROOT, "results", "local_cache")
BROWSE_START = "/HDD" if os.path.isdir("/HDD") else os.path.expanduser("~")
ALLOWED_METHODS = {"all", "msa", "fixed_1", "fixed_2", "fixed_3", "entropy", "spaciousness"}
UPLOAD_NAMES = re.compile(r"^[\w.\-]+\.(bin|pcd)$|^(poses|calib)\.txt$", re.I)
MAX_FRAMES = 6000
PUBLIC = False                                  # set by --public
PUBLIC_ORIGINS = {"https://shyun-28.github.io"}  # pages allowed to call a public server
LOCAL_HOSTS = {"localhost", "127.0.0.1"}
MAX_PENDING = 3       # queued + running jobs before /api/run answers 503
JOB_TTL = 3600        # finished jobs (and their results/demo/<id>) are dropped after this many seconds
MAX_BODY = 64 * 1024  # /api/run request body
# upload caps, enforced with --public (a quick tunnel also caps one request at 100 MB)
PUBLIC_FILE_MB = 64
PUBLIC_SESSION_MB = 2048         # the page sends at most 1.7 GB of scans
PUBLIC_SESSION_FILES = MAX_FRAMES + 2
PUBLIC_UPLOADS_GB = 20           # all sessions together
MIN_FREE_GB = 20                 # never fill the disk below this
UPLOADS = {}                     # session -> {"bytes", "files", "touched"}
UPLOAD_LOCK = threading.Lock()

# KITTI sequences on this PC, offered as one-click shortcuts in the folder browser
KITTI00_CACHE = os.path.join(ROOT, "results", "kitti_00_4541", "stage1_cache.npz")  # from run.py
DATASETS = yaml.safe_load(open(os.path.join(ROOT, "configs", "demo_datasets.yaml")))


def dataset_for(path):
    """The demo_datasets.yaml group a folder belongs to (by root prefix), or {}."""
    for d in DATASETS:
        root = os.path.realpath(d["root"])
        if path == root or path.startswith(root + os.sep):
            return d
    return {}


def dataset_roots():
    return [os.path.realpath(d["root"]) for d in DATASETS if os.path.isdir(d["root"])]


def in_dataset_roots(path):
    return any(path == r or path.startswith(r + os.sep) for r in dataset_roots())


def frontend_cfg(path):
    return dataset_for(path).get("frontend") or CFG["frontend"]


def presets():
    """Dataset shortcuts for the page, grouped, from configs/demo_datasets.yaml."""
    out = []
    for d in DATASETS:
        items = []
        for path in sorted(glob.glob(os.path.join(d["root"], d["pattern"]))):
            if os.path.isdir(path) and scan_folder_info(path)["scans"]:
                rel = os.path.relpath(path, d["root"]).split(os.sep)
                items.append({"name": d.get("label", "{0}").format(*rel), "path": os.path.realpath(path)})
        if items:
            out.append({"group": d["group"], "items": items})
    return out


def scan_folder_info(path):
    """Scans and GT files found in a folder (no recursion)."""
    n, size = 0, 0
    with os.scandir(path) as it:
        for e in it:
            if e.name.lower().endswith(SCAN_EXTS) and e.is_file():
                n += 1
                size += e.stat().st_size
    pose, calib = find_sidecars(path) if n else (None, None)
    return {"scans": n, "mb": round(size / 1048576, 1), "poses": pose, "calib": calib}


def browse(path):
    start = (dataset_roots() or [BROWSE_START])[0] if PUBLIC else BROWSE_START
    path = os.path.realpath(path or start)
    if PUBLIC and not in_dataset_roots(path):
        raise ValueError("공개 데모에서는 데이터셋 폴더만 열 수 있습니다")
    if not os.path.isdir(path):
        raise ValueError("폴더가 아닙니다")
    dirs = []
    with os.scandir(path) as it:
        for e in sorted(it, key=lambda e: e.name):
            if e.name.startswith(".") or not e.is_dir():
                continue
            try:  # cheap peek: does it hold scans directly?
                with os.scandir(e.path) as sub:
                    has = any(x.name.lower().endswith(SCAN_EXTS) for x in sub)
            except OSError:
                continue
            dirs.append({"name": e.name, "scans": has})
            if len(dirs) >= 500:
                break
    parent = os.path.dirname(path)
    if PUBLIC and not in_dataset_roots(parent):
        parent = path  # no way up out of the dataset roots
    ds = dataset_for(path)
    return {"path": path, "parent": parent if parent != path else None, "dirs": dirs,
            "frontend": frontend_cfg(path)["name"], "note": ds.get("note"), **scan_folder_info(path)}


def local_cache_path(path, n_scans, frontend):
    key = hashlib.sha1(f"{path}|{n_scans}|{os.stat(path).st_mtime_ns}|{frontend}".encode()).hexdigest()[:16]
    return os.path.join(LOCAL_CACHE_DIR, key, "stage1_cache.npz")


FE_LABEL = {"kiss_icp": "KISS-ICP", "gicp": "GICP"}
PRESETS = []
JOBS = {}
QUEUE = queue.Queue()
# descriptors the page can choose; the paper evaluates MSA with both (Sec. V)
DESC_CFGS = {"overlap_transformer": CFG["descriptor"],
             "scan_context": yaml.safe_load(open(os.path.join(ROOT, "configs", "kitti00_sc.yaml")))["descriptor"]}
DESC_LABEL = {"overlap_transformer": "OverlapTransformer", "scan_context": "Scan Context"}
_descriptors = {}


def descriptor(name):
    if name not in _descriptors:
        _descriptors[name] = make_descriptor(DESC_CFGS[name])
    return _descriptors[name]


def _xy(a):
    return np.round(a[:, :2], 2).tolist()


def run_job(job):
    job.update(state="running", stage="데이터 확인", progress=0.0)
    dname = job["descriptor"]
    cfg = {**CFG, "descriptor": DESC_CFGS[dname]}
    if job["source"] == "local":
        pose, calib = find_sidecars(job["folder"])
        ds = FolderScans(job["folder"], pose_file=pose, calib_file=calib)
        fe_cfg = frontend_cfg(job["folder"])
        extra = [local_cache_path(job["folder"], len(ds), f"{fe_cfg}|{dname}")]  # stage 1 kept per folder
        k00 = os.path.realpath(os.path.join(CFG["dataset"]["root"], "sequences", "00", "velodyne"))
        if job["folder"] == k00:  # stage 1 already computed by run.py for KITTI 00
            extra.append(KITTI00_CACHE if dname == "overlap_transformer" else KITTI00_CACHE.replace(
                "kitti_00_4541", f"kitti_00_4541_{dname}"))
    else:
        ds = FolderScans(job["folder"], name="upload")
        fe_cfg = CFG["frontend"]
        extra = []
    n = min(len(ds), job["max_frames"] or len(ds), MAX_FRAMES)
    out = os.path.join(DEMO_DIR, job["id"])
    methods = job["methods"]
    steps = 1 + len(methods)

    def prog(stage_idx, label):
        def f(i, total):
            job["stage"] = f"{label} {i}/{total}"
            job["progress"] = (stage_idx + i / total) / steps
        return f

    cache = extra[0] if job["source"] == "local" else os.path.join(out, "stage1_cache.npz")
    have_cache = any(os.path.exists(p) and len(np.load(p, mmap_mode="r")["odom"]) >= n for p in [cache] + extra)
    fe = None if have_cache else make_frontend(fe_cfg)
    desc = None if have_cache else descriptor(dname)
    stage1 = run_frontend(ds, fe, desc, n, CFG["backend"].get("fine_voxel", 0.5), cache,
                          progress=prog(0, f"1단계 · {FE_LABEL.get(fe_cfg['name'], fe_cfg['name'])} + {DESC_LABEL[dname]}"), extra_caches=extra)

    gt = ds.gt_poses[:n] if ds.gt_poses is not None else None
    res = {"frames": n, "total_frames": len(ds), "has_gt": gt is not None, "methods": [],
           "frontend": fe_cfg["name"], "descriptor": dname}
    T_align = None
    if gt is not None:
        res["gt"] = _xy(gt[:, :3, 3])
    for k, m in enumerate(methods):
        r = run_method(m, ds, stage1, n, cfg, os.path.join(out, m), progress=prog(1 + k, f"2단계 · {m}"))
        traj = r["_traj"][:, :3, 3]
        if gt is not None:
            T_align = umeyama_se3(traj, gt[:, :3, 3])
            traj = (T_align[:3, :3] @ traj.T).T + T_align[:3, 3]
        metrics = {k2: (None if isinstance(v, float) and not np.isfinite(v) else v)
                   for k2, v in r.items() if not k2.startswith("_") and not isinstance(v, dict)}
        if job["source"] == "local" and dataset_for(job["folder"]).get("rot_gt") is False:
            metrics["ate_rot_improvement_pct"] = None  # GT orientation is made up (e.g. GPS heading)
        res["methods"].append({
            "method": m, "metrics": metrics, "traj": _xy(traj),
            "keyframes": [int(x) for x in r["_keyframes"]],
            "loops": [[lp["query_frame"], lp["match_frame"]] for lp in r["_loops"]],
        })
    odom = stage1["odom"][:, :3, 3]
    if gt is not None:
        T = umeyama_se3(odom, gt[:, :3, 3])
        odom = (T[:3, :3] @ odom.T).T + T[:3, 3]
    res["odom"] = _xy(odom)
    # a reused cache carries the timings of the run that built it, not of this one
    res["stage1_s"] = None if have_cache else {"frontend": float(stage1["t_frontend"]),
                                               "descriptor": float(stage1["t_descriptor"])}
    job.update(state="done", stage="완료", progress=1.0, result=res)


def worker():
    while True:
        job = QUEUE.get()
        try:
            run_job(job)
        except Exception as e:  # report to the page instead of dying
            traceback.print_exc()
            job.update(state="error", stage="오류", error=f"{type(e).__name__}: {e}")


def prune_jobs():
    """Forget finished jobs older than JOB_TTL and delete their outputs."""
    now = time.time()
    for jid, j in list(JOBS.items()):
        if j["state"] in ("done", "error") and now - j["created"] > JOB_TTL:
            JOBS.pop(jid, None)
            shutil.rmtree(os.path.join(DEMO_DIR, jid), ignore_errors=True)


def load_uploads():
    """Account for upload sessions already on disk (server restart)."""
    if not os.path.isdir(UPLOAD_DIR):
        return
    for e in os.scandir(UPLOAD_DIR):
        if e.is_dir():
            files = [f for f in os.scandir(e.path) if f.is_file()]
            UPLOADS[e.name] = {"bytes": sum(f.stat().st_size for f in files), "files": len(files),
                               "touched": max([f.stat().st_mtime for f in files] or [e.stat().st_mtime])}


def prune_uploads():
    """Delete upload sessions untouched for JOB_TTL that no waiting or running job needs."""
    busy = {os.path.basename(j["folder"]) for j in JOBS.values()
            if j.get("source") == "upload" and j["state"] in ("queued", "running")}
    now = time.time()
    with UPLOAD_LOCK:
        for sid, u in list(UPLOADS.items()):
            if sid not in busy and now - u["touched"] > JOB_TTL:
                UPLOADS.pop(sid)
                shutil.rmtree(os.path.join(UPLOAD_DIR, sid), ignore_errors=True)


def upload_refusal(session, name, length):
    """Why a public server refuses this file (HTTP status, message), or None. Reserves the space."""
    with UPLOAD_LOCK:
        u = UPLOADS.setdefault(session, {"bytes": 0, "files": 0, "touched": time.time()})
        old = os.path.join(UPLOAD_DIR, session, name)
        old_size = os.path.getsize(old) if os.path.isfile(old) else 0
        if PUBLIC:
            if length > PUBLIC_FILE_MB << 20:
                return 413, f"파일 하나는 {PUBLIC_FILE_MB} MB까지 올릴 수 있습니다"
            if u["bytes"] - old_size + length > PUBLIC_SESSION_MB << 20 or u["files"] + (not old_size) > PUBLIC_SESSION_FILES:
                return 413, f"한 번에 {PUBLIC_SESSION_MB / 1024:.0f} GB, 파일 {PUBLIC_SESSION_FILES:,}개까지 올릴 수 있습니다"
            if (sum(x["bytes"] for x in UPLOADS.values()) + length > PUBLIC_UPLOADS_GB << 30
                    or shutil.disk_usage(ROOT).free - length < MIN_FREE_GB << 30):
                return 507, "서버 저장 공간이 부족합니다. 잠시 후 다시 시도해 주세요"
        u["bytes"] += length - old_size
        u["files"] += not old_size
        u["touched"] = time.time()
    return None


def upload_failed(session, name, length, existed):
    with UPLOAD_LOCK:
        u = UPLOADS.get(session)
        if u:
            u["bytes"] -= length
            u["files"] -= not existed


class Handler(BaseHTTPRequestHandler):
    def _cors_origin(self):
        """The request's Origin if a public server should answer it with CORS headers."""
        origin = self.headers.get("Origin")
        return origin if PUBLIC and origin in PUBLIC_ORIGINS else None

    def _allowed(self):
        """Refuse DNS rebinding (local mode) and cross-site requests from other pages."""
        host = self.headers.get("Host", "")
        if not PUBLIC and urlparse("//" + host).hostname not in LOCAL_HOSTS:
            return False
        origin = self.headers.get("Origin")
        return origin is None or urlparse(origin).netloc == host or self._cors_origin() is not None

    def _send(self, code, body, ctype="application/json; charset=utf-8"):
        if not isinstance(body, (bytes, bytearray)):
            body = json.dumps(body, ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        if self._cors_origin():
            self.send_header("Access-Control-Allow-Origin", self._cors_origin())
            self.send_header("Vary", "Origin")
        self.end_headers()
        self.wfile.write(body)

    def do_OPTIONS(self):  # CORS preflight for POST /api/run from the Pages copy
        if not self._cors_origin():
            return self._send(403, {"error": "forbidden"})
        self.send_response(204)
        self.send_header("Access-Control-Allow-Origin", self._cors_origin())
        self.send_header("Access-Control-Allow-Methods", "GET, POST")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.send_header("Access-Control-Max-Age", "600")
        self.send_header("Vary", "Origin")
        self.send_header("Content-Length", "0")
        self.end_headers()

    def log_message(self, fmt, *args):
        if "/api/job" not in (args[0] if args else ""):
            super().log_message(fmt, *args)

    def do_GET(self):
        if not self._allowed():
            return self._send(403, {"error": "forbidden"})
        url = urlparse(self.path)
        q = parse_qs(url.query)
        if url.path == "/api/health":
            return self._send(200, {"ok": True, "busy": any(j["state"] == "running" for j in JOBS.values()),
                                    "public": PUBLIC, "presets": PRESETS})
        if url.path == "/api/browse":
            try:
                return self._send(200, browse(q.get("path", [""])[0]))
            except (OSError, ValueError) as e:
                return self._send(400, {"error": f"열 수 없습니다: {e}"})
        if url.path == "/api/job":
            job = JOBS.get(q.get("id", [""])[0])
            if not job:
                return self._send(404, {"error": "unknown job"})
            return self._send(200, {k: v for k, v in job.items() if k != "folder"})
        # static: index.html and assets/ only
        rel = "index.html" if url.path in ("/", "/index.html") else url.path.lstrip("/")
        path = os.path.realpath(os.path.join(ROOT, rel))
        if not (rel == "index.html" or path.startswith(os.path.join(ROOT, "assets") + os.sep)) or not os.path.isfile(path):
            return self._send(404, {"error": "not found"})
        with open(path, "rb") as f:
            self._send(200, f.read(), mimetypes.guess_type(path)[0] or "application/octet-stream")

    def do_POST(self):
        if not self._allowed():
            return self._send(403, {"error": "forbidden"})
        url = urlparse(self.path)
        q = parse_qs(url.query)
        try:
            length = max(0, int(self.headers.get("Content-Length", 0)))
        except ValueError:
            return self._send(400, {"error": "bad Content-Length"})
        if url.path == "/api/upload":
            session = q.get("session", [""])[0]
            name = os.path.basename(q.get("name", [""])[0])
            if not re.fullmatch(r"[0-9a-f]{32}", session) or not UPLOAD_NAMES.match(name):
                self.close_connection = True  # don't read the body
                return self._send(400, {"error": "지원하지 않는 파일입니다 (.bin, .pcd, poses.txt, calib.txt)"})
            if session not in UPLOADS:  # first file of a new session
                prune_uploads()
            folder = os.path.join(UPLOAD_DIR, session)
            dest = os.path.join(folder, name)
            existed = os.path.isfile(dest)
            refusal = upload_refusal(session, name, length)
            if refusal:
                self.close_connection = True
                return self._send(refusal[0], {"error": refusal[1]})
            os.makedirs(folder, exist_ok=True)
            part = dest + ".part"  # written fully, then renamed: a dropped upload leaves no truncated scan
            remaining = length
            with open(part, "wb") as f:
                while remaining:
                    chunk = self.rfile.read(min(remaining, 1 << 20))
                    if not chunk:
                        break
                    f.write(chunk)
                    remaining -= len(chunk)
            if remaining:
                os.remove(part)
                upload_failed(session, name, length, existed)
                self.close_connection = True
                return self._send(400, {"error": "업로드가 중간에 끊겼습니다"})
            os.replace(part, dest)
            return self._send(200, {"ok": True})
        if url.path == "/api/run":
            if length > MAX_BODY:
                self.close_connection = True
                return self._send(413, {"error": "request too large"})
            try:
                req = json.loads(self.rfile.read(length) or b"{}")
                if not isinstance(req, dict):
                    raise ValueError
                max_frames = max(0, int(req.get("max_frames") or 0))
            except (ValueError, TypeError):  # JSONDecodeError is a ValueError
                return self._send(400, {"error": "bad request"})
            prune_jobs()
            if sum(j["state"] in ("queued", "running") for j in JOBS.values()) >= MAX_PENDING:
                return self._send(503, {"error": "대기 중인 작업이 많습니다. 잠시 후 다시 실행해 주세요"})
            methods = ["all"] + [m for m in req.get("methods", []) if m in ALLOWED_METHODS and m != "all"]
            job = {"id": uuid.uuid4().hex, "state": "queued", "stage": "대기 중", "progress": 0.0,
                   "methods": methods, "max_frames": max_frames, "created": time.time(),
                   "descriptor": req.get("descriptor") if req.get("descriptor") in DESC_CFGS else "overlap_transformer"}
            if req.get("path"):
                folder = os.path.realpath(str(req["path"]))
                if PUBLIC and not in_dataset_roots(folder):
                    return self._send(403, {"error": "공개 데모에서는 데이터셋 폴더만 실행할 수 있습니다"})
                if not os.path.isdir(folder):
                    return self._send(400, {"error": "폴더를 찾을 수 없습니다"})
                if not scan_folder_info(folder)["scans"]:
                    return self._send(400, {"error": "이 폴더에 .bin 또는 .pcd 스캔이 없습니다"})
                job.update(source="local", folder=folder)
            else:
                session = str(req.get("session", ""))
                folder = os.path.join(UPLOAD_DIR, session)
                if not re.fullmatch(r"[0-9a-f]{32}", session) or not os.path.isdir(folder):
                    return self._send(400, {"error": "업로드된 파일이 없습니다"})
                if not any(f.lower().endswith(SCAN_EXTS) for f in os.listdir(folder)):
                    return self._send(400, {"error": ".bin 또는 .pcd 스캔이 없습니다"})
                with UPLOAD_LOCK:
                    if session in UPLOADS:
                        UPLOADS[session]["touched"] = time.time()  # kept JOB_TTL past the run request
                job.update(source="upload", folder=folder)
            JOBS[job["id"]] = job
            QUEUE.put(job)
            return self._send(200, {"id": job["id"]})
        self._send(404, {"error": "not found"})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--clean", action="store_true", help="delete previous uploads and demo results")
    ap.add_argument("--public", action="store_true", help="restrict the server for exposure through a tunnel")
    a = ap.parse_args()
    global PUBLIC
    PUBLIC = a.public
    if a.clean:
        shutil.rmtree(UPLOAD_DIR, ignore_errors=True)
        shutil.rmtree(DEMO_DIR, ignore_errors=True)
    load_uploads()
    prune_uploads()
    global PRESETS
    PRESETS = presets()  # scanned once at start-up (counting scans in every folder)
    threading.Thread(target=worker, daemon=True).start()
    srv = ThreadingHTTPServer(("127.0.0.1", a.port), Handler)
    groups = ", ".join("%s %d" % (g["group"], len(g["items"])) for g in PRESETS) or "none"
    mode = (f"PUBLIC (dataset folders only, uploads <= {PUBLIC_FILE_MB} MB/file, "
            f"{PUBLIC_SESSION_MB / 1024:.0f} GB/run, {PUBLIC_UPLOADS_GB} GB total)") if PUBLIC else "local"
    print(f"MSA demo server [{mode}]: http://localhost:{a.port}  (shortcuts: {groups})", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
