# Waste Image Classification API

Deep Learning Week 4 capstone for classifying photographs of cardboard, glass, metal, paper and plastic. The project trains and evaluates Keras CNNs, converts the selected model to TensorFlow Lite, and serves predictions through FastAPI, Gradio and Streamlit.

An additional image-based document classifier identifies three types of synthetic recycling documents. Its endpoint is intended as a small document-understanding demonstration.

## Results

| Model | Held-out test accuracy |
|---|---:|
| Baseline CNN | 66.02% |
| Optimized MobileNetV2 classifier | 75.77% |

The converted TensorFlow Lite model also scored 75.77% on the test split. The demonstration video is 2 minutes 30 seconds and uses narrated slides with screenshots of the running interfaces.

See the [evaluation report](docs/evaluation-report.md) for measured test results, per-class metrics, failure analysis and limitations. Training histories, plots, checkpoints and benchmark results are in `artifacts/`. The [demonstration](demo/Week-4-Demo.mp4) shows the workflow.

## Windows setup

Install Python 3.13 and Git. Sign in to GitHub with an account that can access the private repository, then open PowerShell.

```powershell
git clone https://github.com/MayNotBeHasan/Waste-Image-Classification-API.git
Set-Location Waste-Image-Classification-API
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m unittest discover -s tests
```

Python 3.11 can also be used with compatible wheels. TensorFlow installation requires substantial disk space. The provided model files allow inference without retraining.

## Run locally

Start the API from the repository root.

```powershell
.\.venv\Scripts\python.exe -m uvicorn api:app --host 127.0.0.1 --port 8000
```

Open http://127.0.0.1:8000/docs for the interactive API documentation. The API accepts a multipart image upload at `POST /predict` and `POST /documents/predict`. `GET /health` and `GET /classes` provide service information.

In a second PowerShell window, open the repository folder and run the Streamlit frontend.

```powershell
.\.venv\Scripts\python.exe -m streamlit run streamlit_app.py
```

The Gradio interface runs independently with the same TensorFlow Lite model.

```powershell
.\.venv\Scripts\python.exe gradio_app.py
```

Open the address printed in the terminal and upload an image. Example test images are in `artifacts/demo-samples/`. Stop each local server with Ctrl+C.

## Docker deployment

With Docker and Compose installed, run

```powershell
docker compose up --build
```

The API is exposed on port 8000 and Streamlit on port 8501. The Compose file connects the frontend to the API service. Stop the services with `docker compose down`.

The local API and interfaces were tested on Windows. Docker execution was unavailable in the development environment, so the container build and Compose startup remain unverified.

## Reproduce training

```powershell
.\.venv\Scripts\python.exe -m waste_lab.training
.\.venv\Scripts\python.exe -m waste_lab.convert
.\.venv\Scripts\python.exe -m waste_lab.documents
```

Training downloads the pinned TrashNet archive on first use and writes results to `artifacts/`. It compares a baseline with two optimized learning-rate configurations. Validation selects the optimized checkpoint. The test split is reserved for final evaluation. The document experiment uses generated examples and separate rendering seeds. Training overwrites existing artifacts.

## Self-attention exercise

Install the optional PyTorch dependency and run the example.

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-attention.txt
.\.venv\Scripts\python.exe -m waste_lab.attention
```

The single-head implementation returns attention weights and supports a causal mask. The example records shapes, weights and a gradient check.

## Project structure

```text
api.py                  FastAPI endpoints
gradio_app.py           Standalone Gradio interface
streamlit_app.py        API-backed Streamlit interface
waste_lab/              Data, training, conversion, attention and inference
artifacts/              Models, metrics, charts and sample images
docs/                   Evaluation and technical notes
demo/                   Demonstration video and narration
Dockerfile              API and frontend image
compose.yaml            Local multi-service deployment
tests/                  Automated checks
```

## Data and limitations

The waste images come from [TrashNet](https://github.com/garythung/trashnet), using the [authors' resized archive](https://huggingface.co/datasets/garythung/trashnet). The five selected classes exclude the general trash category. See the report for split counts and deduplication details. The original dataset is not bundled.

The model is educational. TrashNet uses relatively controlled backgrounds, and real waste can be mixed, dirty, partially visible or outside the five classes. Scores are uncalibrated and do not guarantee correctness. Local recycling rules vary. The document model is trained on synthetic layouts and has not been validated on real documents.
