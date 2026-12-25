"""Local Gradio demonstration using the deployed TFLite model."""
import gradio as gr
from waste_lab.lite import predict

def classify(image):
    if image is None:
        raise gr.Error("Upload an image first.")
    return predict(image)["scores"]

demo=gr.Interface(fn=classify,inputs=gr.Image(type="pil",label="Waste image"),
                  outputs=gr.Label(num_top_classes=5,label="Model scores"),
                  title="Waste Image Classification",
                  description="Upload one item. Model scores do not guarantee a correct classification.")
if __name__=="__main__":
    demo.launch()
