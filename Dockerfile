FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY waste_lab ./waste_lab
COPY api.py streamlit_app.py gradio_app.py ./
COPY artifacts/waste-cnn.tflite ./artifacts/waste-cnn.tflite
COPY artifacts/document-cnn.tflite ./artifacts/document-cnn.tflite
EXPOSE 8000 8501
CMD ["uvicorn","api:app","--host","0.0.0.0","--port","8000"]
