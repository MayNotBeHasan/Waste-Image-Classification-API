"""Load, deduplicate and split the five selected TrashNet classes."""
from pathlib import Path
from io import BytesIO
from urllib.request import urlretrieve
from zipfile import ZipFile
import hashlib
import numpy as np
from PIL import Image, ImageOps
from sklearn.model_selection import train_test_split

ROOT=Path(__file__).resolve().parents[1]
CACHE=ROOT/".cache"
ART=ROOT/"artifacts"
SIZE=64
LABELS=["cardboard","glass","metal","paper","plastic"]
URL="https://huggingface.co/datasets/garythung/trashnet/resolve/main/dataset-resized.zip"
SHA256="c060e8abfe5d6de0578ca15be1ed8ad0794a865d333c3473d53d1d9ad6e38b8c"

def archive():
    CACHE.mkdir(exist_ok=True)
    path=CACHE/"trashnet.zip"
    if not path.exists():
        partial=path.with_suffix(".part")
        urlretrieve(URL,partial)
        partial.replace(path)
    with path.open("rb") as stream:
        digest=hashlib.file_digest(stream,"sha256").hexdigest()
    if digest!=SHA256:
        raise ValueError("Dataset checksum mismatch. Remove the cached archive and retry.")
    return path

def preprocess(image):
    """Apply identical orientation, RGB conversion and resizing at train and inference."""
    image=ImageOps.exif_transpose(image).convert("RGB")
    return np.asarray(image.resize((SIZE,SIZE),Image.Resampling.BILINEAR),dtype=np.float32)/255.

def load_data():
    images,labels,records=[],[],[]
    seen={}
    duplicates=0
    with ZipFile(archive()) as z:
        for name in sorted(z.namelist()):
            parts=Path(name).parts
            if "__MACOSX" in parts or not parts or Path(name).suffix.lower() not in (".jpg",".jpeg",".png"):
                continue
            category=next((part for part in parts[:-1] if part in LABELS),None)
            if category is None:
                continue
            with Image.open(BytesIO(z.read(name))) as image:
                array=preprocess(image)
            digest=hashlib.sha256(array.tobytes()).hexdigest()
            if digest in seen:
                duplicates+=1
                continue
            seen[digest]=category
            images.append(array); labels.append(LABELS.index(category))
            records.append({"name":name,"digest":digest,"label":category})
    if not images:
        raise ValueError("No selected class images found in the dataset archive.")
    x,y=np.stack(images),np.asarray(labels,dtype=np.int64)
    train,rest=train_test_split(np.arange(len(y)),test_size=.30,stratify=y,random_state=42)
    val,test=train_test_split(rest,test_size=.5,stratify=y[rest],random_state=42)
    splits={"train":train,"validation":val,"test":test}
    manifest={"source":URL,"sha256":SHA256,"seed":42,"image_size":SIZE,
              "labels":LABELS,"duplicates_removed":duplicates,
              "distribution":{label:int((y==i).sum()) for i,label in enumerate(LABELS)},
              "splits":{name:{"size":len(idx),"distribution":{label:int((y[idx]==i).sum())
                         for i,label in enumerate(LABELS)},
                         "digest":hashlib.sha256("".join(records[j]["digest"] for j in idx).encode()).hexdigest()}
                        for name,idx in splits.items()}}
    return x,y,splits,records,manifest
