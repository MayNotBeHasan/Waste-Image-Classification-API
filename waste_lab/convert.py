"""Convert the trained Keras model and measure batch-one CPU inference."""
import json
import time
import numpy as np
from .runtime import tf
from .data import ART, load_data
from .training import probabilities


def timings(call,repeat=100):
    for _ in range(10): call()
    elapsed=[]
    for _ in range(repeat):
        start=time.perf_counter_ns()
        call()
        elapsed.append((time.perf_counter_ns()-start)/1e6)
    return {"median_ms":float(np.median(elapsed)),"p95_ms":float(np.percentile(elapsed,95)),
            "runs":repeat,"warmup":10}

def main():
    model=tf.keras.models.load_model(ART/"waste-cnn.keras")
    converter=tf.lite.TFLiteConverter.from_keras_model(model)
    converted=converter.convert()
    (ART/"waste-cnn.tflite").write_bytes(converted)
    interpreter=tf.lite.Interpreter(model_content=converted,num_threads=1)
    interpreter.allocate_tensors()
    inp,out=interpreter.get_input_details()[0],interpreter.get_output_details()[0]
    x,y,splits,_,_=load_data()
    test=x[splits["test"]]; labels=y[splits["test"]]
    def lite_call(image):
        interpreter.set_tensor(inp["index"],image[None,...].astype(inp["dtype"]))
        interpreter.invoke()
        return interpreter.get_tensor(out["index"])[0]
    lite_scores=np.stack([lite_call(image) for image in test])
    keras_scores=probabilities(model,test)
    image=test[0]
    result={"keras":timings(lambda:model(image[None,...],training=False).numpy()),
            "tflite":timings(lambda:lite_call(image)),
            "keras_test_accuracy":float(np.mean(keras_scores.argmax(1)==labels)),
            "tflite_test_accuracy":float(np.mean(lite_scores.argmax(1)==labels)),
            "max_probability_difference":float(np.max(np.abs(keras_scores-lite_scores))),
            "keras_bytes":(ART/"waste-cnn.keras").stat().st_size,"tflite_bytes":len(converted),
            "tflite_threads":1,"batch_size":1}
    (ART/"benchmark.json").write_text(json.dumps(result,indent=2),encoding="utf8")
    print(result,flush=True)

if __name__=="__main__":
    main()
