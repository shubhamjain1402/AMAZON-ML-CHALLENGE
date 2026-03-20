# ML Challenge 2025 - Product Price Prediction Solution

**Final Validation SMAPE: 47.68%**  
**Baseline to beat: 39% SMAPE**  
**Current Leaderboard 1st Place: 41% SMAPE**

## 🏆 Results Summary

Our multimodal deep learning solution achieved **47.68% SMAPE**, which unfortunately did **not beat the baseline** of 39% SMAPE. While the model demonstrates strong convergence and generalization, it requires further optimization to achieve competitive performance.

### Performance Metrics
- **Best Validation SMAPE:** 47.68% (Epoch 11)
- **Training completed:** 12 epochs
- **Model architecture:** Multimodal fusion (Text + Image + TF-IDF + Numeric)
- **Training time:** ~8 hours on T4 GPU

## 📊 Model Architecture

### Overview
Multi-modal deep learning architecture combining:
1. **Text Encoder:** DistilBERT (66M parameters)
2. **Image Encoder:** EfficientNet-B0 (5M parameters)
3. **TF-IDF Features:** 500-dimensional sparse features
4. **Numeric Features:** 16 engineered features

### Architecture Details