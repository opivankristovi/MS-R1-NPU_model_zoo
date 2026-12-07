"""Model zoo demo: pick a model, upload an image (or a sample), see the drawn result + JSON + timings.

Run:  docker compose up -d demo   ->  http://<board>:8097  (https://<board>:8443 too: the webcam needs https)
API:  GET  /api/models                      registry (task, description, params, loaded)
      GET  /api/samples, /samples/<name>     sample images
      GET  /api/streams                      names of the RTSP streams in ZOO_STREAMS ("name=url,name2=url2")
      POST /api/run/<model>  multipart: image=<file> | sample=<name> | stream=<name>, ref=<file> (face_id), + model params
           -> {"result": {...}, "ms": {"decode", "infer", "draw"}, "image": "data:image/...;base64,...",
               "input": "data:image/jpeg;base64,..." (only for stream=, the frame that was processed)}
"""
import asyncio
import base64
import logging
import os
import threading
import time

import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, HTMLResponse

import zoo
from zoo.common import encode, imread
from zoo.worker import ModelWorker

SAMPLES = os.environ.get("ZOO_SAMPLES", "/samples")
MAX_SIDE = int(os.environ.get("ZOO_MAX_SIDE", "2048"))   # downscale huge uploads

app = FastAPI(title="NPU model zoo")
HERE = os.path.dirname(__file__)


worker = ModelWorker()  # models live in a child process that is replaced when NPU memory runs out
log = logging.getLogger("demo")

# ---------------------------------------------------------------- RTSP streams (URLs never leave the server)
STREAMS = {}
for _item in os.environ.get("ZOO_STREAMS", "").split(","):
    _n, _, _u = _item.strip().partition("=")
    if _n.strip() and _u.strip():
        STREAMS[_n.strip()] = _u.strip()
IDLE_S = 15  # a reader nobody asked for this long closes its connection


class Reader(threading.Thread):
    """Keeps only the newest frame of one stream; stops by itself when nobody asks for frames."""

    def __init__(self, url):
        super().__init__(daemon=True)
        self.url, self.frame, self.t = url, None, 0.0
        self.last_used = time.time()
        self.cv = threading.Condition()

    def run(self):
        import cv2
        while time.time() - self.last_used <= IDLE_S:
            cap = cv2.VideoCapture(self.url, cv2.CAP_FFMPEG)
            if not cap.isOpened():
                log.warning("cannot open %s, retrying in 3 s", self.url.split("@")[-1])
                time.sleep(3)
                continue
            log.info("stream open: %s", self.url.split("@")[-1])
            while time.time() - self.last_used <= IDLE_S:
                ok, f = cap.read()
                if not ok:
                    log.warning("stream read failed, reconnecting")
                    break
                with self.cv:
                    self.frame, self.t = f, time.time()
                    self.cv.notify_all()
            cap.release()
            if time.time() - self.last_used <= IDLE_S:
                time.sleep(2)
        log.info("stream idle, closed: %s", self.url.split("@")[-1])

    def latest(self, timeout=5.0):
        self.last_used = time.time()
        with self.cv:
            self.cv.wait_for(lambda: self.frame is not None, timeout)
            return self.frame


_readers, _rlock = {}, threading.Lock()


def get_reader(name):
    with _rlock:
        r = _readers.get(name)
        if r is None or not r.is_alive():
            r = _readers[name] = Reader(STREAMS[name])
            r.start()
        r.last_used = time.time()
        return r


def _jsonable(x):
    if isinstance(x, dict):
        return {k: _jsonable(v) for k, v in x.items() if not isinstance(v, np.ndarray)}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x if not isinstance(v, np.ndarray)]
    if isinstance(x, np.generic):
        return x.item()
    return x


def _shrink(img):
    import cv2
    s = MAX_SIDE / max(img.shape[:2])
    return cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else img


@app.get("/", response_class=HTMLResponse)
def index():
    return open(os.path.join(HERE, "static", "index.html"), encoding="utf-8").read()


@app.get("/api/models")
def models():
    return {k: {"task": v["task"], "desc": v["desc"], "loaded": k in worker.loaded,
                "params": {p: {"type": t, "default": d} for p, (t, d) in v["params"].items()}}
            for k, v in zoo.MODELS.items()}


@app.get("/api/samples")
def samples():
    return sorted(f for f in os.listdir(SAMPLES) if f.lower().endswith((".jpg", ".jpeg", ".png")))


@app.get("/api/streams")
def streams():
    return sorted(STREAMS)


@app.get("/samples/{name}")
def sample(name: str):
    p = os.path.join(SAMPLES, os.path.basename(name))
    if not os.path.isfile(p):
        raise HTTPException(404)
    return FileResponse(p)


@app.post("/api/run/{name}")
async def run(name: str, request: Request, image: UploadFile | None = File(None), sample: str = Form(""),
              stream: str = Form(""), ref: UploadFile | None = File(None)):
    if name not in zoo.MODELS:
        raise HTTPException(404, f"unknown model {name}")
    form = await request.form()
    spec = zoo.MODELS[name]
    t = {}
    t0 = time.perf_counter()
    if image is not None and image.filename:
        img = imread(await image.read())
    elif sample:
        img = imread(os.path.join(SAMPLES, os.path.basename(sample)))
    elif stream:
        if stream not in STREAMS:
            raise HTTPException(404, f"unknown stream {stream}")
        img = await asyncio.to_thread(get_reader(stream).latest, 5.0)
        if img is None:
            raise HTTPException(503, f"no frame from stream {stream}")
    else:
        raise HTTPException(400, "send image=<file>, sample=<name> or stream=<name>")
    img = _shrink(img)
    kwargs = {}
    for p, (typ, default) in spec["params"].items():
        if typ == "image":
            if p == "ref" and ref is not None and ref.filename:
                kwargs[p] = _shrink(imread(await ref.read()))
            continue
        v = form.get(p)
        if v is None or v == "":
            continue
        kwargs[p] = {"float": float, "int": int}.get(typ, str)(v)
    t["decode"] = round((time.perf_counter() - t0) * 1000, 1)
    t0 = time.perf_counter()
    try:
        res, vis = worker.call(name, img, **kwargs)  # includes model load on first use, and drawing
    except Exception as e:  # surface model errors to the UI
        raise HTTPException(500, str(e))
    t["infer"] = round((time.perf_counter() - t0) * 1000, 1)
    t0 = time.perf_counter()
    png = vis.ndim == 3 and vis.shape[2] == 4 or spec["task"] == "enhance"
    data = encode(vis, ".png" if png else ".jpg")
    t["draw"] = round((time.perf_counter() - t0) * 1000, 1)
    out = {"model": name, "worker_restarts": worker.restarts, "size": [img.shape[1], img.shape[0]], "out_size": [vis.shape[1], vis.shape[0]],
           "ms": t, "result": _jsonable(res),
           "image": f"data:image/{'png' if png else 'jpeg'};base64," + base64.b64encode(data).decode()}
    if stream and not (image is not None and image.filename) and not sample:
        out["input"] = "data:image/jpeg;base64," + base64.b64encode(encode(img, ".jpg")).decode()
    return out
