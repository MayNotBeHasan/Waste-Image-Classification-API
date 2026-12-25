# Demonstration narration

## 1. Waste image classification

This project classifies a single waste image into five material categories. We will review the dataset, model comparison, evaluation and the running applications.

## 2. Dataset and splits

The dataset contains 2387 unique resized images. After removing exact duplicates, we created stratified training, validation and test splits. The test set remains separate from training.

## 3. Model comparison

The baseline uses three convolution blocks. The optimized model uses MobileNet features, batch normalization, dropout and a learning rate scheduler. Test accuracy increased from 66.02 to 75.77 percent.

## 4. Training behavior

These curves show training and validation performance for the baseline and two learning rates. The selected configuration had the highest validation accuracy among the optimized runs.

## 5. Test evaluation

The confusion matrix shows how predictions are distributed across the five classes. The report includes precision, recall and F one for each class, along with one versus rest ROC curves.

## 6. Failure examples

Glass and plastic can have similar shapes and reflective surfaces. Some incorrect predictions received very high scores. These examples show why scores cannot guarantee correctness.

## 7. Self-attention

The separate PyTorch exercise implements single head attention. Queries and keys produce scaled scores, which become weights for combining values. The causal mask hides future positions.

## 8. TensorFlow Lite

The converted model matched the Keras test accuracy. On this machine the median warmed batch one time was 297.1 milliseconds for Keras and 0.81 milliseconds for TensorFlow Lite.

## 9. Gradio demonstration

Here the Gradio interface shows a prediction for a paper sample. It displays scores for all five categories. The same model and preprocessing are used by the API.

## 10. Streamlit and API

The Streamlit frontend sends an image to the prediction endpoint. In this example, a glass item was classified as plastic. The high score does not make the prediction correct.

## 11. Document extension

The document extension recognizes three synthetic form types and scored 100 percent on generated test images. Real forms need independent evaluation. The waste model also needs more varied field photographs.
