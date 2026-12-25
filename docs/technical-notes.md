# Technical notes

## Data and preprocessing

Images are oriented using their EXIF metadata, converted to RGB, resized to 64 by 64 pixels and scaled to the interval from zero to one. The same function handles training images and uploads. The loader hashes the resized pixel arrays before splitting, which removes exact duplicates at the model input resolution. Related images and near duplicates can still cross splits.

Training uses stratified splits with a fixed seed. Only the optimized training pipeline applies random flips, crops and brightness changes. Validation and test images use deterministic preprocessing.

## Model optimization

The baseline CNN uses three convolution and pooling blocks, global average pooling and a dense classifier. The optimized model uses a frozen ImageNet-pretrained MobileNetV2 feature extractor and a trainable classification head. Batch normalization normalizes the extracted features during training. Dropout randomly omits activations in the head. A plateau scheduler lowers the learning rate when validation loss stops improving. Early stopping restores the weights with the best validation accuracy.

The optimized head is trained on cached features from original training images and two seeded augmented views per image. Validation and test features use only the original images. Two head learning rates are compared. The baseline and optimized model differ in pretraining and architecture, so their performance difference cannot be attributed to any single optimization.

## Self-attention

The PyTorch exercise projects each token representation into query, key and value vectors. It computes scaled query-key dot products, applies softmax across keys and uses the resulting weights to combine values. A causal mask prevents each position from attending to future positions. The example checks that rows sum to one and gradients flow to the input.

## Deployment choices

TensorFlow Lite runs the converted model in a lightweight interpreter. The benchmark compares warmed batch-one calls on the same CPU, with one TFLite thread and the configured TensorFlow thread settings. Timing excludes image decoding and network transfer. The measurements depend on hardware and runtime versions.

TensorFlow Serving hosts TensorFlow models behind a serving interface. ONNX provides a model interchange format with runtimes such as ONNX Runtime. TensorRT targets NVIDIA inference hardware. This project uses TensorFlow Lite for the deployed CPU model and FastAPI for the HTTP interface.

## Document understanding extension

The document classifier predicts the type of a synthetic recycling form from its image layout and rendered text. It covers collection schedules, material guides and pickup receipts. The training, validation and test sets use disjoint rendering seeds. This is a visual document-type classifier and does not extract fields or perform OCR. Real documents may have substantially different layouts.
