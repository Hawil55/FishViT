# FishViT: Fish Re-Identification with Horizontal Stripe Pooling

PyTorch implementation of **FishViT**, built on a `vit_b_16` backbone adapted to elongated fish aspect ratios (`128 x 384`) with bicubic positional embedding interpolation, 4 horizontal stripe classifiers, BNNeck, and combined Batch-Hard Triplet and label-smoothed Cross-Entropy losses.

<img width="1078" height="522" alt="image" src="https://github.com/user-attachments/assets/0900bb68-062f-4873-8373-d127f9768a42" />


## Results
- **Validation Re-ID (Epoch 120, 3,968 train IDs / 993 val IDs):** **95.7% Rank-1**, **91.6% mAP**
- **Biometry & Gallery Splits:** **>90% Rank-1** on single-image gallery and biometry split evaluations
- **Open-Set & Interpretability:** Evaluated unknown fish using **ROC, DIR, FAR, and FRR**, with saliency maps confirming focus on fish morphology rather than background

- Read the full paper here: (**to be updated**)

<img width="3000" height="1800" alt="fig_rank1_by_dph_regimes" src="https://github.com/user-attachments/assets/2426bd80-aeaa-4336-9221-3a3d3f0db9db" />

<img width="4179" height="2878" alt="random_fish_attention_maps" src="https://github.com/user-attachments/assets/99fbc320-6897-42d9-a2a9-9ea0eb0ee8e6" />


## Expected Dataset Folder Layout
<img width="157" height="128" alt="image" src="https://github.com/user-attachments/assets/83958e1e-7f5b-4eed-ae2a-fba53703fe34" />



## Quick Start
pip install -r requirements.txt

python train.py \
  --train-dir /path/to/data/train \
  --val-dir /path/to/data/val \
  --save-dir outputs/fishvit

## Weights & Data
Access the saved weights and subset of the data in this repository: (to be uploaded)

## Credits
Abdul Hawil Abas, Alain Vergnet, Franck Morell, Antoine Aguado, Damien Crestel, David Mckenzie, Alexandra Pizzagalli, Simon Pouil, Mathieu Besson, François Allal, Marc Vandeputte.

part of the SEPIAA project, funded by FRANCE2030 and BPI, data supported from the FISHNESS project and the developments were done at _La plateforme expérimentale marine de Palavas_ (PEMP), UMR MARBEC, Palavas-les-Flots, France.
