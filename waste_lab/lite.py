"""TensorFlow Lite inference using the same image preprocessing as training."""
from functools import lru_cache
from threading import Lock
from .runtime import tf
from .data import ART, LABELS, preprocess
import numpy as np

_lock=Lock()

@lru_cache(maxsize=2)
def interpreter(filename="waste-cnn.tflite"):
    if not (ART/filename).is_file():
        raise FileNotFoundError("The trained model is unavailable.")
    model=tf.lite.Interpreter(model_path=str(ART/filename),num_threads=1)
    model.allocate_tensors()
    return model,model.get_input_details()[0],model.get_output_details()[0]

def predict(image,filename="waste-cnn.tflite",labels=LABELS):
    x=preprocess(image)[None,...]
    # A TFLite interpreter holds mutable tensors between invocations.
    with _lock:
        model,input_info,output_info=interpreter(filename)
        model.set_tensor(input_info["index"],x.astype(input_info["dtype"]))
        model.invoke()
        scores=model.get_tensor(output_info["index"])[0].copy()
    index=int(np.argmax(scores))
    return {"category":labels[index],"score":float(scores[index]),
            "scores":{label:float(score) for label,score in zip(labels,scores)}}
