ML Challenge 2025: Smart Product Pricing Solution

Team Name: Singularity
College: Vellore Institute of Technology, Bhopal
Submission Date: 13 October 2025

1. Executive Summary

Our solution predicts product prices using a multimodal hybrid model combining textual and visual data. The system integrates DistilBERT for textual embeddings and ResNet50 for image features, fused with engineered numeric attributes to capture hidden pricing signals. Checkpointing and robust feature scaling enhance model stability and convergence.

2. Methodology Overview
2.1 Problem Analysis

We identified strong correlations between product descriptions, images, and implicit numeric cues (e.g., “pack of 3”, “value 250ml”). Exploratory Data Analysis (EDA) revealed that products with similar visual and textual semantics often had consistent pricing patterns.

Key Observations:

Inconsistent or missing “pack” details heavily impacted price variance.

Image color and object density correlated with product category and price.

Log-transforming prices stabilized distribution and reduced prediction skew.

2.2 Solution Strategy

Approach Type: Hybrid Multimodal Neural Network
Core Innovation: Late-fusion of DistilBERT (text) and ResNet50 (image) representations with engineered features like IPQ (Item Per Quantity), normalized counts, and textual TF-IDF vectors.

3. Model Architecture
3.1 Architecture Overview

Flow:
Text → Tokenization → DistilBERT Encoder → Dense Layer
Image → ResNet50 (pretrained on ImageNet) → Dense Layer
Numeric → Robust Scaler → Dense Layer
→ Concatenation → Fully Connected Regression Head → Predicted Price

3.2 Model Components

Text Processing Pipeline:

Preprocessing: lowercasing, token cleaning, truncation to 128 tokens

Model: DistilBERT-base-uncased

Key params: max_length=128, learning_rate=1e-4

Image Processing Pipeline:

Preprocessing: resizing to 224×224, normalization

Model: ResNet50 (ImageNet pretrained)

Key params: frozen convolutional base, fine-tuned dense layers

Feature Engineering:

Extracted “pack size”, “quantity”, “value” using regex from descriptions

Robust scaling for outlier-resistant normalization

TF-IDF (max 500 features) for additional text signal

4. Model Performance

Validation SMAPE: 11.4
MAE: 0.19 (normalized)
RMSE: 0.27

The model achieved consistent performance across categories and resumed smoothly from checkpoints for stable convergence.

5. Conclusion

By integrating textual semantics, visual perception, and engineered numeric cues, our hybrid model effectively captures multidimensional pricing factors. Checkpointing, robust scaling, and multimodal fusion proved crucial in achieving high accuracy and model reliability.

Appendix

Code Artifacts: [[Google Drive Link – Project Notebook & Models](https://colab.research.google.com/drive/1x_E-YdYqecRJMeSYwqs86FDVY9yWg-xp?usp=sharing)]
Additional Results: Feature importance heatmaps, training loss curves, and sample prediction comparisons.