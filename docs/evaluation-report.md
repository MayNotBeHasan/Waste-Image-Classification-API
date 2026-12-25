# Week 4 evaluation report

## Scope

The main application classifies a single waste image into cardboard, glass, metal, paper or plastic. An additional synthetic document classifier demonstrates visual document-type recognition for recycling forms.

## Dataset

The [TrashNet dataset](https://github.com/garythung/trashnet) is loaded from the [authors' resized archive](https://huggingface.co/datasets/garythung/trashnet). The general trash class is excluded. The archive SHA-256 and split digests are recorded in [dataset-manifest.json](../artifacts/dataset-manifest.json).

The loader removed 3 exact duplicate resized images. It then created stratified splits using seed 42. EXIF orientation, RGB conversion, bilinear resizing to 64 by 64 and scaling to 0–1 are shared by training and inference. Hashes prevent identical model inputs from crossing splits. Related images and near duplicates may still cross splits.

| Class | Total | Train | Validation | Test |
|---|---:|---:|---:|---:|
| cardboard | 403 | 282 | 61 | 60 |
| glass | 501 | 350 | 75 | 76 |
| metal | 409 | 286 | 61 | 62 |
| paper | 594 | 416 | 89 | 89 |
| plastic | 480 | 336 | 72 | 72 |
| **Total** | 2387 | 1670 | 358 | 359 |

## Models and selection

The baseline is a three-block CNN trained from random initialization. Each block uses convolution, ReLU and pooling. Global average pooling feeds a dense classifier. The optimized model uses a frozen ImageNet-pretrained [MobileNetV2](https://keras.io/api/applications/mobilenet/) feature extractor and a trainable batch-normalized, dropout-regularized classification head. The head uses Adam, early stopping and a validation-loss plateau scheduler. Two learning rates were compared. Training-only crops, flips and brightness changes provide two additional views per image. Features are cached for head training.

The models differ in pretraining and architecture, so the measured gain cannot be attributed to any one optimization. The selected optimized configuration is chosen using validation accuracy. The test set is used for final reporting.

| Configuration | Initial learning rate | Epochs run | Best validation accuracy |
|---|---:|---:|---:|
| baseline | 0.001 | 25 | 70.67% |
| optimized-lr001 | 0.001 | 8 | 75.14% |
| optimized-lr0003 | 0.0003 | 13 | 75.98% |

Selected configuration was **optimized-lr0003**.

![Training and validation curves](../artifacts/training-curves.png)

## Held-out test results

The baseline achieved **66.02%** accuracy. The selected optimized model achieved **75.77%**, a change of +9.75 percentage points.

| Class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| cardboard | 0.860 | 0.817 | 0.838 | 60 |
| glass | 0.718 | 0.737 | 0.727 | 76 |
| metal | 0.705 | 0.694 | 0.699 | 62 |
| paper | 0.798 | 0.843 | 0.820 | 89 |
| plastic | 0.710 | 0.681 | 0.695 | 72 |

![Confusion matrix](../artifacts/confusion.png)

The matrix uses actual classes in rows and predicted classes in columns.

![One-vs-rest ROC curves](../artifacts/roc.png)

One-vs-rest AUC values are cardboard 0.949, glass 0.913, metal 0.917, paper 0.956, plastic 0.910.

## Failure analysis

The gallery shows the first eight errors in test order. Scores can be high even when a prediction is wrong.

![Failure examples](../artifacts/failure-examples.png)

The first glass image is predicted as plastic with a score of 97.81%. The second image is a plastic item predicted as glass with a score of 97.27%. Both have similar container shapes and reflective surfaces at this resolution. The plastic-to-paper example has a pale, translucent appearance. These are possible explanations, and the images do not establish the model's causal reasoning.

Collect more varied photographs of similar materials, preserve more image detail and evaluate on a separate collection of real-world waste. Group photographs of the same physical object before splitting. Calibrate scores on independent data before using them for decisions.

## TensorFlow Lite conversion

The Keras model and converted model both achieved 75.77% on the held-out set. The maximum absolute probability difference was 1.8e-05.

| Runtime | Size | Median latency | P95 latency |
|---|---:|---:|---:|
| Keras | 11.12 MiB | 297.07 ms | 339.63 ms |
| TFLite | 9.11 MiB | 0.81 ms | 1.64 ms |

Timings use batch size one, 10 warmup calls and 100 measured calls on the local CPU. TFLite uses one thread and TensorFlow is configured for four intra-operation threads. Image decoding and network transfer are excluded. Keras eager-call overhead is included. Results depend on the machine and runtime.

## Attention exercise

The PyTorch single-head attention demo produced output shape [2, 5, 16] and weight shape [2, 5, 5]. Causal masking and row sums were checked. The input gradient norm was 0.0169. See [technical notes](technical-notes.md).

## Document-type extension

The synthetic document classifier achieved 100.00% on 135 held-out generated images. It uses 630 training and 135 validation images. Classes are collection schedule, material guide and pickup receipt. All layouts are generated by the same code, so this result does not establish performance on real documents. The API exposes a separate document prediction route.

## Deployment and limitations

FastAPI serves the TFLite models. Gradio provides a standalone waste-image interface and Streamlit calls the API. Docker and Compose files define the API and Streamlit services. The local APIs and interfaces were exercised on Windows. Docker execution requires an installed Docker engine and was not available in this environment.

TrashNet images have relatively controlled backgrounds. Mixed waste, unfamiliar materials and changing lighting can cause errors. Scores are uncalibrated and do not guarantee correctness. Local recycling policies differ. The document model only recognizes synthetic document types and does not extract fields.
