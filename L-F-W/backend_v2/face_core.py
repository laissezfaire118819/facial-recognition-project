"""Shared by training and API, so both see faces exactly the same way."""
import threading
from pathlib import Path
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from PIL import Image, ImageOps
from facenet_pytorch import MTCNN, InceptionResnetV1

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
WEIGHTS_URL = "https://github.com/timesler/facenet-pytorch/releases/download/v2.2.9/20180402-114759-vggface2.pt"
IMAGE_EXTS = {".jpg", ".jpeg", ".png"}
def _make_detector():
    original = torch.load   # the package's own bundled weights use the old format, which new PyTorch rejects by default
    torch.load = lambda *a, **k: original(*a, **{**k, "weights_only": False})
    try: return MTCNN(keep_all=True, device=DEVICE, min_face_size=40)
    finally: torch.load = original

_detector = _make_detector()
_lock = threading.Lock()

class FaceNet128(nn.Module):
    """Pretrained Inception-ResNet-v1 (final layer removed) + new 128-neuron layer."""
    def __init__(self):
        super().__init__()
        self.backbone = InceptionResnetV1(classify=False)   # outputs 512 features
        self.head = nn.Linear(512, 128, bias=False)
    def load_pretrained(self):
        path = Path(torch.hub.get_dir()) / "vggface2_facenet.pt"
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            torch.hub.download_url_to_file(WEIGHTS_URL, str(path))
        state = torch.load(path, map_location="cpu", weights_only=False)   # official release, old format
        self.backbone.load_state_dict({k: v for k, v in state.items() if not k.startswith("logits.")}, strict=False)
    def forward(self, x):
        return F.normalize(self.head(self.backbone(x)), dim=1)

def open_rgb(path):
    with Image.open(path) as im:
        return ImageOps.exif_transpose(im).convert("RGB")   # fixes rotated phone photos

def detect(img):
    """Return [(x, y, w, h), ...] sorted largest first."""
    small = img.copy(); small.thumbnail((960, 960))
    s = img.width / small.width
    with _lock:
        boxes, probs = _detector.detect(small)
    out = []
    if boxes is not None:
        for b, p in zip(boxes, probs):
            if p < 0.90: continue
            x1, y1 = max(0, int(b[0]*s)), max(0, int(b[1]*s))
            x2, y2 = min(img.width, int(b[2]*s)), min(img.height, int(b[3]*s))
            if x2 > x1 and y2 > y1: out.append((x1, y1, x2-x1, y2-y1))
    return sorted(out, key=lambda b: -b[2]*b[3])

def crop(img, box):
    """Square crop with a small margin -> 3x160x160 tensor."""
    x, y, w, h = box
    cx, cy, side = x+w/2, y+h/2, max(w, h)*1.1
    face = img.crop((int(cx-side/2), int(cy-side/2), int(cx+side/2), int(cy+side/2))).resize((160, 160), Image.BILINEAR)
    return (torch.from_numpy(np.array(face, np.float32)).permute(2, 0, 1) - 127.5) / 128.0

@torch.no_grad()
def embed(model, faces):
    """Average of each face and its mirror image."""
    x = torch.stack(faces).to(DEVICE)
    return F.normalize(model(x) + model(x.flip(3)), dim=1).cpu().numpy()
