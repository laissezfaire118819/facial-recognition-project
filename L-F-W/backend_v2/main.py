import io, json, time, tempfile
from pathlib import Path
import cv2, numpy as np, torch
from PIL import Image, ImageOps
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
try: from .face_core import *
except ImportError: from face_core import *

HERE = Path(__file__).resolve().parent
ART = HERE.parent / "artifacts_v2"; GALLERY = HERE / "gallery"; GALLERY.mkdir(exist_ok=True)
CFG = json.loads((ART / "inference_config.json").read_text())
T = CFG["threshold"]
model = FaceNet128()
model.load_state_dict(torch.load(ART / "face_model.pt", map_location="cpu", weights_only=True))
model.to(DEVICE).eval()
gallery = {}

def refresh(person):
    faces = []
    for p in person.iterdir():
        if p.suffix.lower() in IMAGE_EXTS:
            img = open_rgb(p); boxes = detect(img)
            if boxes: faces.append(crop(img, boxes[0]))
    if faces: gallery[person.name] = embed(model, faces)

for d in GALLERY.iterdir():
    if d.is_dir(): refresh(d)

def recognize(img):
    boxes = detect(img)
    if not boxes: return []
    out = []
    for box, z in zip(boxes, embed(model, [crop(img, b) for b in boxes])):
        scores = []
        for name, vecs in list(gallery.items()):
            c = vecs.mean(0); c /= np.linalg.norm(c)
            near = np.sort(np.linalg.norm(vecs - z, axis=1))[:3].mean()   # closest 3 photos
            scores.append((float(min(near, np.linalg.norm(c - z))), name))
        dist, name = min(scores) if scores else (999.0, "Unknown")
        if dist >= T: name = "Unknown"
        conf = float(1 / (1 + np.exp(min(50, (dist - T) / 0.08))))   # 50% at the threshold
        out.append({"box": list(box), "name": name, "distance": dist, "confidence": conf})
    return out

def read_image(raw):
    try: return ImageOps.exif_transpose(Image.open(io.BytesIO(raw))).convert("RGB")
    except Exception: raise HTTPException(400, "Invalid image")

app = FastAPI(title="FaceNest API")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

@app.get("/health")
def health(): return {"status": "ok", "device": DEVICE, "threshold": T}

@app.get("/gallery")
def people(): return {"people": sorted(gallery)}

@app.post("/recognize/image")
@app.post("/recognize/frame")
def image(file: UploadFile = File(...)):
    img = read_image(file.file.read()); t = time.perf_counter()
    faces = recognize(img); ms = (time.perf_counter() - t) * 1000
    return {"faces": faces, "latency_ms": ms, "fps": 1000 / max(ms, 1)}

@app.post("/enroll")
def enroll(name: str = Form(...), files: list[UploadFile] = File(...)):
    safe = "".join(c for c in name.strip() if c.isalnum() or c in "_- ").strip()
    if not safe or safe.lower() == "unknown": raise HTTPException(400, "Provide a valid name")
    good = []
    for f in files:
        img = read_image(f.file.read())
        if detect(img): good.append(img)
    if not good: raise HTTPException(400, "No face found in these images")
    folder = GALLERY / safe; folder.mkdir(exist_ok=True)
    for i, img in enumerate(good): img.save(folder / f"{time.time_ns()}_{i}.jpg", quality=95)
    refresh(folder)
    return {"enrolled": safe, "images_saved": len(good), "skipped_no_face": len(files) - len(good)}

@app.post("/recognize/video")
def video(file: UploadFile = File(...), frame_skip: int = Form(3)):
    frame_skip = max(1, min(frame_skip, 4))
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / ("v" + (Path(file.filename or "v.mp4").suffix or ".mp4"))
        path.write_bytes(file.file.read())
        cap = cv2.VideoCapture(str(path)); results = []; i = 0; t = time.perf_counter()
        while True:
            ok, frame = cap.read()
            if not ok: break
            if i % frame_skip == 0:
                results.append({"frame": i, "faces": recognize(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))})
            i += 1
        cap.release()
    return {"processed_frames": len(results), "total_frames": i, "frame_skip": frame_skip,
            "processing_fps": i / max(time.perf_counter() - t, 1e-6), "results": results}
