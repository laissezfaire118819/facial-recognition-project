# End-to-End Facial Recognition System on LFW

## Summary
Pretrained Inception-ResNet-v1 (VGGFace2, facenet-pytorch), frozen, with a new 128-d layer trained with triplet loss on LFW (B_Siamese_Training_v2_ResNet.ipynb). Served by backend_v2 with an HTML/JavaScript frontend. Also needs: pip install requests tqdm, then pip install --no-deps facenet-pytorch.

## Folder structure
```text
project-root/
  A_Data_Exploration_and_Triplets.ipynb
  B_Siamese_Training.ipynb
  C_Separate_Testing_and_Gallery.ipynb
  D_FastAPI_Backend.ipynb
  E_Web_Frontend.ipynb
  F_Integration_Demo_and_Readme.ipynb
  backend/main.py
  frontend/index.html
  artifacts/                 # model and inference config; consider Git LFS
  project_data/              # generated split/manifest; no raw dataset
```

## Requirements and setup
Use Python 3.10+.
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install torch torchvision fastapi uvicorn python-multipart opencv-python pillow numpy pandas matplotlib scikit-learn
```

## Dataset
Download/extract LFW separately. Do not commit the dataset. Set `DATASET_ROOT` in each notebook to the extracted dataset directory. Expected structure: `lfw-deepfunneled/person_name/*.jpg` or `person_name/*.jpg`.

## Run order
1. Run Module A to explore data and create identity splits.
2. Run B_Siamese_Training_v2_ResNet.ipynb to train and test.
3. Run Module C to evaluate verification and identification and save the threshold.
4. Run Module D to create the FastAPI backend.
5. Run Module E to create the frontend.
6. Run Module F for integration checks and demo preparation.

## Start application
From the project root:
```powershell
uvicorn backend_v2.main:app --reload
```
In another terminal:
```powershell
python -m http.server 5500 --directory frontend
```
Open `http://127.0.0.1:5500`.

## Results
Fill in only after running the notebooks:
- Test verification accuracy: 99.30%
- Test ROC AUC: 0.9996
- Validation-selected threshold: 1.0346
- Training epochs / device: 20 / CPU
- Known gallery identities: 6

## Limitations
The supplied implementation is a baseline. Detection quality, image alignment, video overlay rendering and model accuracy depend on dataset quality and local hardware. Report observed limitations honestly.

