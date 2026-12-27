
from pathlib import Path
import io, json, time
import cv2, numpy as np, torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.responses import StreamingResponse
from fastapi.middleware.cors import CORSMiddleware
from torchvision import transforms

ROOT=Path(__file__).resolve().parents[1]
ART=ROOT/"artifacts"; GALLERY=ROOT/"backend"/"gallery"
CFG=json.loads((ART/"inference_config.json").read_text())
DEVICE="cuda" if torch.cuda.is_available() else "cpu"

class Block(nn.Module):
    def __init__(self,a,b):
        super().__init__(); self.net=nn.Sequential(nn.Conv2d(a,b,3,padding=1,bias=False),
        nn.BatchNorm2d(b),nn.ReLU(inplace=True),nn.MaxPool2d(2))
    def forward(self,x): return self.net(x)
class FaceEmbeddingNet(nn.Module):
    def __init__(self,n):
        super().__init__(); self.features=nn.Sequential(Block(3,32),Block(32,64),Block(64,128),Block(128,256))
        self.pool=nn.AdaptiveAvgPool2d((1,1)); self.projection=nn.Linear(256,n)
    def forward(self,x): return F.normalize(self.projection(self.pool(self.features(x)).flatten(1)),p=2,dim=1)

app=FastAPI(title="LFW Facial Recognition API")
app.add_middleware(CORSMiddleware,allow_origins=["*"],allow_methods=["*"],allow_headers=["*"])
model=None
tfm=transforms.Compose([transforms.Resize((CFG["image_size"],CFG["image_size"])),transforms.ToTensor(),
transforms.Normalize((0.5,)*3,(0.5,)*3)])

@app.on_event("startup")
def load_model():
    global model
    ck=torch.load(ART/"face_embedding_model.pt",map_location=DEVICE,weights_only=False)
    model=FaceEmbeddingNet(CFG["embedding_size"]).to(DEVICE); model.load_state_dict(ck["model_state_dict"]); model.eval()

def encode_rgb(rgb):
    x=tfm(Image.fromarray(rgb).convert("RGB")).unsqueeze(0).to(DEVICE)
    with torch.no_grad(): return model(x).cpu().numpy()[0]

def gallery_vectors():
    result={}
    for person in GALLERY.iterdir():
        if person.is_dir():
            vectors=[]
            for p in person.glob("*"):
                if p.suffix.lower() in {".jpg",".jpeg",".png"}:
                    bgr=cv2.imread(str(p))
                    if bgr is not None: vectors.append(encode_rgb(cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB)))
            if vectors: result[person.name]=np.mean(vectors,axis=0)
    return result

def detect_and_recognize(bgr):
    # Haar cascade is used only for face detection/cropping, not recognition.
    detector=cv2.CascadeClassifier(cv2.data.haarcascades+"haarcascade_frontalface_default.xml")
    gray=cv2.cvtColor(bgr,cv2.COLOR_BGR2GRAY)
    boxes=detector.detectMultiScale(gray,scaleFactor=1.1,minNeighbors=5,minSize=(40,40))
    gallery=gallery_vectors(); out=[]
    for (x,y,w,h) in boxes:
        crop=bgr[y:y+h,x:x+w]
        z=encode_rgb(cv2.cvtColor(crop,cv2.COLOR_BGR2RGB))
        ranked=sorted((float(np.linalg.norm(z-v)),name) for name,v in gallery.items())
        dist,name=ranked[0] if ranked else (999.0,"Unknown")
        if dist>=CFG["threshold"]: name="Unknown"
        out.append({"box":[int(x),int(y),int(w),int(h)],"name":name,"distance":dist,
                    "confidence":float(max(0,1-dist/2))})
    return out

@app.get("/health")
def health(): return {"status":"ok","device":DEVICE}
@app.get("/gallery")
def list_gallery(): return {"people":sorted(p.name for p in GALLERY.iterdir() if p.is_dir())}

@app.post("/recognize/image")
async def recognize_image(file:UploadFile=File(...)):
    raw=await file.read(); arr=np.frombuffer(raw,np.uint8); bgr=cv2.imdecode(arr,cv2.IMREAD_COLOR)
    if bgr is None: raise HTTPException(400,"Invalid image")
    t=time.perf_counter(); faces=detect_and_recognize(bgr); ms=(time.perf_counter()-t)*1000
    return {"faces":faces,"latency_ms":ms,"fps":1000/max(ms,1)}

@app.post("/enroll")
async def enroll(name:str=Form(...),files:list[UploadFile]=File(...)):
    safe="".join(c for c in name.strip() if c.isalnum() or c in "_- ")
    if not safe or not files: raise HTTPException(400,"Provide a name and at least one image")
    folder=GALLERY/safe; folder.mkdir(parents=True,exist_ok=True)
    saved=0
    for i,f in enumerate(files):
        raw=await f.read(); arr=np.frombuffer(raw,np.uint8); im=cv2.imdecode(arr,cv2.IMREAD_COLOR)
        if im is None: continue
        # Enrolment images are stored as supplied; detection is applied at inference.
        cv2.imwrite(str(folder/f"{int(time.time()*1000)}_{i}.jpg"),im); saved+=1
    if not saved: raise HTTPException(400,"No valid image files")
    return {"enrolled":safe,"images_saved":saved}

@app.post("/recognize/video")
async def recognize_video(file:UploadFile=File(...),frame_skip:int=Form(3)):
    frame_skip=max(1,min(int(frame_skip),4))
    suffix=Path(file.filename or "upload.mp4").suffix or ".mp4"
    tmp=ROOT/"backend"/("temp_video"+suffix); tmp.write_bytes(await file.read())
    cap=cv2.VideoCapture(str(tmp)); results=[]; i=0; start=time.perf_counter()
    try:
        while True:
            ok,frame=cap.read()
            if not ok: break
            if i%frame_skip==0: results.append({"frame":i,"faces":detect_and_recognize(frame)})
            i+=1
    finally: cap.release(); tmp.unlink(missing_ok=True)
    elapsed=time.perf_counter()-start
    return {"processed_frames":len(results),"total_frames":i,"frame_skip":frame_skip,
            "processing_fps":i/max(elapsed,1e-6),"results":results}

@app.post("/recognize/frame")
async def recognize_frame(file:UploadFile=File(...)):
    raw=await file.read(); arr=np.frombuffer(raw,np.uint8); bgr=cv2.imdecode(arr,cv2.IMREAD_COLOR)
    if bgr is None: raise HTTPException(400,"Invalid frame")
    t=time.perf_counter(); faces=detect_and_recognize(bgr); ms=(time.perf_counter()-t)*1000
    return {"faces":faces,"latency_ms":ms}

