import argparse
import os
import random
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from sklearn.model_selection import train_test_split
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader
from torchvision import transforms

from dataset import BalancedBatchSampler, FishReIDDataset
from model import FishViT


def seed_everything(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class BatchHardTripletLoss(nn.Module):
    def __init__(self, margin: float = 0.5):
        super().__init__()
        self.margin = margin

    def forward(self, embeddings: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        device = embeddings.device
        dist_matrix = torch.cdist(embeddings, embeddings, p=2)
        labels_equal = (labels.unsqueeze(0) == labels.unsqueeze(1)).float()
        eye = torch.eye(labels.size(0), device=device, dtype=labels_equal.dtype)
        mask_pos = labels_equal - eye
        mask_neg = 1.0 - labels_equal

        hard_pos = (dist_matrix * mask_pos).max(dim=1)[0]
        neg_dist = dist_matrix + (1.0 - mask_neg) * 1e6
        hard_neg = neg_dist.min(dim=1)[0]

        return F.relu(hard_pos - hard_neg + self.margin).mean()


def evaluate(model: nn.Module, loader: DataLoader, device: torch.device):
    model.eval()
    feats, labels = [], []
    with torch.no_grad():
        for img, lb in loader:
            img, lb = img.to(device), lb.to(device)
            out = F.normalize(model(img), p=2, dim=1)
            feats.append(out)
            labels.append(lb)

    feats = torch.cat(feats, dim=0)
    labels = torch.cat(labels, dim=0)
    labels_np = labels.cpu().numpy()
    unique_ids = np.unique(labels_np)

    query_idx, gallery_idx = [], []
    all_indices = np.arange(len(labels))

    for uid in unique_ids:
        indices = all_indices[labels_np == uid]
        if len(indices) > 1:
            if len(indices) >= 4:
                try:
                    q, g = train_test_split(indices, test_size=0.7, random_state=42)
                    query_idx.extend(q)
                    gallery_idx.extend(g)
                except Exception:
                    query_idx.append(indices[0])
                    gallery_idx.extend(indices[1:])
            else:
                query_idx.append(indices[0])
                gallery_idx.extend(indices[1:])
        else:
            gallery_idx.extend(indices)

    if not query_idx:
        return 0.0, 0.0, 0.0

    q_feats, q_labels = feats[query_idx], labels[query_idx]
    g_feats, g_labels = feats[gallery_idx], labels[gallery_idx]
    dist = 1.0 - torch.mm(q_feats, g_feats.t())

    r1, r5, aps = 0, 0, []
    for i in range(len(q_labels)):
        q_label = q_labels[i]
        sorted_indices = torch.argsort(dist[i])
        sorted_labels = g_labels[sorted_indices]
        if q_label == sorted_labels[0]:
            r1 += 1
        if q_label in sorted_labels[:5]:
            r5 += 1
        correct_mask = sorted_labels == q_label
        num_rel = correct_mask.sum().item()
        if num_rel > 0:
            cum_correct = torch.cumsum(correct_mask, dim=0)
            ranks = torch.arange(1, len(g_labels) + 1, device=device)
            precisions = (cum_correct / ranks) * correct_mask.float()
            aps.append(precisions.sum().item() / num_rel)

    return r1 / len(q_labels), r5 / len(q_labels), float(np.mean(aps)) if aps else 0.0


def plot_training_results(history: dict, save_path: str):
    plt.figure(figsize=(14, 5))

    plt.subplot(1, 2, 1)
    plt.plot(history["epochs"], history["triplet_loss"], label="Triplet Loss", alpha=0.75)
    plt.plot(history["epochs"], history["ce_loss"], label="CE Loss", alpha=0.75)
    plt.plot(history["epochs"], history["stripe_loss"], label="Stripe Loss", alpha=0.75)
    plt.plot(history["epochs"], history["total_loss"], label="Total Loss", linewidth=2)
    plt.title("Training Losses")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.grid(True, linestyle="--", alpha=0.6)

    plt.subplot(1, 2, 2)
    if history["rank1"]:
        eval_epochs, r1_vals = zip(*history["rank1"])
        _, map_vals = zip(*history["mAP"])
        plt.plot(eval_epochs, r1_vals, marker="o", label="Rank-1 Accuracy")
        plt.plot(eval_epochs, map_vals, marker="s", label="mAP")
    plt.title("Validation Metrics")
    plt.xlabel("Epoch")
    plt.ylabel("Score")
    plt.ylim(0, 1.05)
    plt.legend()
    plt.grid(True, linestyle="--", alpha=0.6)

    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()


def parse_args():
    parser = argparse.ArgumentParser(description="Train FishViT for fish re-identification")
    parser.add_argument("--train-dir", type=str, required=True, help="Path to training split")
    parser.add_argument("--val-dir", type=str, required=True, help="Path to validation split")
    parser.add_argument("--save-dir", type=str, default="outputs/fishvit", help="Output directory")
    parser.add_argument("--epochs", type=int, default=120)
    parser.add_argument("--warmup-epochs", type=int, default=10)
    parser.add_argument("--lr", type=float, default=3.5e-4)
    parser.add_argument("--margin", type=float, default=0.5)
    parser.add_argument("--n-ids", type=int, default=16)
    parser.add_argument("--n-per-id", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main():
    args = parse_args()
    seed_everything(args.seed)
    os.makedirs(args.save_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    input_size = (128, 384)
    transform_train = transforms.Compose([
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10),
        transforms.ColorJitter(0.1, 0.1, 0.1),
        transforms.RandomGrayscale(p=0.1),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        transforms.RandomErasing(p=0.5),
    ])
    transform_val = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])

    train_ds = FishReIDDataset(args.train_dir, transform=transform_train, input_size=input_size)
    val_ds = FishReIDDataset(args.val_dir, transform=transform_val, input_size=input_size)

    sampler = BalancedBatchSampler(train_ds, n_ids=args.n_ids, n_per_id=args.n_per_id)
    default_workers = min(os.cpu_count() or 4, 8)
    workers = int(os.environ.get("SLURM_CPUS_PER_TASK", default_workers))

    train_loader = DataLoader(
        train_ds, batch_sampler=sampler, num_workers=workers, pin_memory=device.type == "cuda"
    )
    val_loader = DataLoader(
        val_ds, batch_size=32, shuffle=False, num_workers=workers, pin_memory=device.type == "cuda"
    )

    model = FishViT(num_classes=len(train_ds.id_map), input_size=input_size).to(device)
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    scheduler = CosineAnnealingLR(optimizer, T_max=max(1, args.epochs - args.warmup_epochs))
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    triplet_criterion = BatchHardTripletLoss(margin=args.margin)
    ce_criterion = nn.CrossEntropyLoss(label_smoothing=0.1)

    history = {
        "epochs": [],
        "triplet_loss": [],
        "ce_loss": [],
        "stripe_loss": [],
        "total_loss": [],
        "rank1": [],
        "mAP": [],
    }

    best_mAP = 0.0
    for epoch in range(args.epochs):
        model.train()
        if epoch < args.warmup_epochs:
            lr = args.lr * (epoch + 1) / args.warmup_epochs
            for pg in optimizer.param_groups:
                pg["lr"] = lr

        running_t = running_i = running_s = running_total = 0.0
        for imgs, lbs in train_loader:
            imgs, lbs = imgs.to(device), lbs.to(device)
            optimizer.zero_grad()
            with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
                g_feat, cls_score, stripe_scores = model(imgs)
                l_t = triplet_criterion(g_feat, lbs)
                l_i = ce_criterion(cls_score, lbs)
                l_stripes = (
                    sum(ce_criterion(s, lbs) for s in stripe_scores) / model.num_stripes
                )
                loss = l_t + l_i + l_stripes

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            running_t += l_t.item()
            running_i += l_i.item()
            running_s += l_stripes.item()
            running_total += loss.item()

        if epoch >= args.warmup_epochs:
            scheduler.step()

        n_batches = max(1, len(train_loader))
        avg_t = running_t / n_batches
        avg_i = running_i / n_batches
        avg_s = running_s / n_batches
        avg_total = running_total / n_batches

        r1 = mAP = None
        if (epoch + 1) % 5 == 0:
            r1, _, mAP = evaluate(model, val_loader, device)
            print(f"Epoch {epoch + 1} | Triplet: {avg_t:.4f} | R1: {r1:.3f} | mAP: {mAP:.3f}")
            if mAP > best_mAP:
                best_mAP = mAP
                torch.save(
                    model.state_dict(), os.path.join(args.save_dir, "best_fish_vit_stripes.pth")
                )
            plot_training_results(history, os.path.join(args.save_dir, "training_dashboard.png"))

        history["epochs"].append(epoch + 1)
        history["triplet_loss"].append(avg_t)
        history["ce_loss"].append(avg_i)
        history["stripe_loss"].append(avg_s)
        history["total_loss"].append(avg_total)
        if r1 is not None and mAP is not None:
            history["rank1"].append((epoch + 1, r1))
            history["mAP"].append((epoch + 1, mAP))


if __name__ == "__main__":
    main()
