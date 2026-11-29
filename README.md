# FishViT: Fish Re-Identification with Horizontal Stripe Pooling

PyTorch implementation of **FishViT**, built on a `vit_b_16` backbone adapted to elongated fish aspect ratios (`128 x 384`) with bicubic positional embedding interpolation, 4 horizontal stripe classifiers, BNNeck, and combined Batch-Hard Triplet and label-smoothed Cross-Entropy losses.

## Results
- **Validation Re-ID (Epoch 120, 3,968 train IDs / 993 val IDs):** **95.7% Rank-1**, **91.6% mAP**
- **Biometry & Gallery Splits:** **>90% Rank-1** on single-image gallery and biometry split evaluations
- **Open-Set & Interpretability:** Evaluated unknown fish using **ROC, DIR, FAR, and FRR**, with saliency maps confirming focus on fish morphology rather than background

## Expected Dataset Folder Layout
<img width="157" height="128" alt="image" src="https://github.com/user-attachments/assets/83958e1e-7f5b-4eed-ae2a-fba53703fe34" />



## Quick Start
pip install -r requirements.txt

python train.py \
  --train-dir /path/to/data/train \
  --val-dir /path/to/data/val \
  --save-dir outputs/fishvit

## Weights & Data
Large image datasets and `.pth` checkpoints are not committed directly to Git; attach trained weights via GitHub Releases or an external archive if sharing.
