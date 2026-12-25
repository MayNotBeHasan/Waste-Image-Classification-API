"""FastAPI service for waste image classification."""
from io import BytesIO
from fastapi import FastAPI, File, UploadFile, HTTPException
from PIL import Image, UnidentifiedImageError
from waste_lab.data import ART, LABELS
from waste_lab.lite import predict
from waste_lab.documents import DOC_LABELS

app=FastAPI(title="Waste Image Classification API",version="1.0")
MAX_BYTES=10*1024*1024

@app.get("/health")
def health():
    return {"status":"ready" if (ART/"waste-cnn.tflite").exists() else "model_missing"}

@app.get("/classes")
def classes():
    return {"categories":LABELS}

async def classify_upload(file,document=False):
    content=await file.read(MAX_BYTES+1)
    if len(content)>MAX_BYTES:
        raise HTTPException(status_code=413,detail="Image exceeds the 10 MB limit.")
    try:
        with Image.open(BytesIO(content)) as image:
            if image.width * image.height > 25_000_000:
                raise ValueError("Image dimensions exceed the supported size.")
            image.load()
            if document:
                return predict(image,"document-cnn.tflite",DOC_LABELS)
            return predict(image)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503,detail="The trained model is unavailable.") from exc
    except (UnidentifiedImageError,OSError,ValueError,Image.DecompressionBombError) as exc:
        raise HTTPException(status_code=400,detail="Please upload a valid image.") from exc

@app.post("/predict")
async def classify(file:UploadFile=File(...)):
    return await classify_upload(file)

@app.post("/documents/predict")
async def classify_document(file:UploadFile=File(...)):
    return await classify_upload(file,document=True)
