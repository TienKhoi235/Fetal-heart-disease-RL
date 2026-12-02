"""Fine-tune a lightweight frame encoder on verified CADICA frame labels."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, WeightedRandomSampler
from torchvision import models, transforms

from .runtime import FrameFeatures, device_of, load_manifest, seed_all, sha256


def state_cpu(model):
    return {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}


class FrameLabelDataset(torch.utils.data.Dataset):
    def __init__(self, manifest, split, augment=False):
        self.root = Path(manifest["root"])
        self.rows = [(v["patient_id"], f) for v in manifest["videos"] if v["split"] == split
                     for f in v["frames"] if f["annotation_status"] in ("positive", "negative")]
        if not self.rows:
            raise ValueError(f"No verified frames in {split}")
        self.patient_ids = [p for p, _ in self.rows]
        steps = [transforms.Resize((224, 224))]
        if augment:
            steps.extend([transforms.RandomHorizontalFlip(),
                          transforms.ColorJitter(brightness=0.15, contrast=0.15)])
        steps.extend([transforms.ToTensor(),
                      transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
        self.transform = transforms.Compose(steps)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        _, frame = self.rows[index]
        with Image.open(self.root / frame["path"]) as source:
            image = self.transform(source.convert("RGB"))
        label = 1 if frame["annotation_status"] == "positive" else 0
        return image, label


@torch.no_grad()
def validate(model, loader, device):
    model.eval()
    scores, labels = [], []
    for images, batch_labels in loader:
        probability = model(images.to(device)).softmax(1)[:, 1].cpu()
        scores.extend(probability.tolist()); labels.extend(batch_labels.tolist())
    scores, labels = np.asarray(scores), np.asarray(labels)
    prediction = scores >= 0.5
    sensitivity = float(prediction[labels == 1].mean()) if np.any(labels == 1) else 0.0
    specificity = float((~prediction[labels == 0]).mean()) if np.any(labels == 0) else 0.0
    order = np.argsort(-scores, kind="stable")
    positives, negatives = max(int(labels.sum()), 1), max(int((labels == 0).sum()), 1)
    tpr = np.cumsum(labels[order]) / positives
    fpr = np.cumsum(1 - labels[order]) / negatives
    auc = float(np.trapezoid(np.concatenate(([0.0], tpr)), np.concatenate(([0.0], fpr))))
    return {"sensitivity": sensitivity, "specificity": specificity,
            "balanced_accuracy": (sensitivity + specificity) / 2, "auc": auc}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--selection-metric", choices=("auc", "balanced_accuracy"), default="auc")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    seed_all(args.seed)
    device = device_of(args.device)
    manifest = load_manifest(args.manifest)
    train = FrameLabelDataset(manifest, "train", augment=True)
    val = FrameLabelDataset(manifest, "val")
    patient_counts = Counter(train.patient_ids)
    sampler = WeightedRandomSampler([1 / patient_counts[p] for p in train.patient_ids], len(train),
                                    generator=torch.Generator().manual_seed(args.seed))
    loaders = {"train": DataLoader(train, args.batch_size, sampler=sampler),
               "val": DataLoader(val, args.batch_size, shuffle=False)}
    model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    model.fc = nn.Linear(model.fc.in_features, 2)
    model.to(device)
    labels = [1 if f["annotation_status"] == "positive" else 0 for _, f in train.rows]
    counts = np.bincount(labels, minlength=2)
    class_weights = torch.tensor(len(labels) / np.maximum(2 * counts, 1), dtype=torch.float32, device=device)
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs, eta_min=args.lr * 0.01)
    args.out.mkdir(parents=True)
    history, best, best_epoch = [], -float("inf"), 0
    for epoch in range(1, args.epochs + 1):
        model.train(); losses = []
        for images, batch_labels in loaders["train"]:
            loss = criterion(model(images.to(device)), batch_labels.to(device))
            optimizer.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0); optimizer.step()
            losses.append(float(loss.detach()))
        metrics = validate(model, loaders["val"], device)
        row = {"epoch": epoch, "loss": float(np.mean(losses)), "validation": metrics,
               "learning_rate": optimizer.param_groups[0]["lr"]}
        history.append(row); print(json.dumps(row), flush=True)
        if metrics[args.selection_metric] > best:
            best, best_epoch = metrics[args.selection_metric], epoch
            feature_model = FrameFeatures(pretrained=False)
            feature_state = {f"net.{key}": value for key, value in model.state_dict().items()
                             if not key.startswith("fc.")}
            feature_model.load_state_dict(feature_state)
            torch.save({"feature_state_dict": state_cpu(feature_model), "epoch": epoch,
                        "manifest_sha256": sha256(args.manifest), "validation": metrics,
                        "selection_metric": args.selection_metric,
                        "seed": args.seed, "feature_dim": 512}, args.out / "encoder.pt")
        scheduler.step()
        if args.patience and epoch - best_epoch >= args.patience:
            print(json.dumps({"early_stopping": True, "best_epoch": best_epoch}), flush=True)
            break
    (args.out / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
