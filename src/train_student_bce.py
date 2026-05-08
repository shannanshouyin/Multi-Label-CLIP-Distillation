import argparse
import os

import numpy as np
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader
from tqdm import tqdm

from dataset import MultiLabelImageDataset, build_transform
from evaluate import evaluate_model
from imbalance import build_pos_weight_from_config, build_sampler_from_config, describe_label_distribution
from student_model import create_student_model
from utils import ensure_dir, get_device, load_config, save_json, seed_everything


def parse_args():
    parser = argparse.ArgumentParser(description="Train MobileNetV3-Large with BCE.")
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--train_csv", default=None)
    parser.add_argument("--val_csv", default=None)
    return parser.parse_args()


def train_one_epoch(model, dataloader, criterion, optimizer, scaler, device):
    model.train()
    total_loss = 0.0
    amp_enabled = device.type == "cuda"

    for images, targets in tqdm(dataloader, desc="Training"):
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, enabled=amp_enabled):
            logits = model(images)
            loss = criterion(logits, targets)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        total_loss += loss.item() * images.size(0)

    return total_loss / len(dataloader.dataset)


def main():
    args = parse_args()
    config = load_config(args.config)
    seed_everything(config.get("seed", 42))
    device = get_device(config)
    labels = config["labels"]
    ensure_dir(config["checkpoint_dir"])
    ensure_dir(config["output_dir"])

    train_dataset = MultiLabelImageDataset(
        args.train_csv or config.get("train_csv", "data/csv/train.csv"),
        labels=labels,
        transform=build_transform(config["image_size"], train=True),
        data_root=config.get("data_root"),
        train=True,
    )
    val_dataset = MultiLabelImageDataset(
        args.val_csv or config.get("val_csv", "data/csv/validation.csv"),
        labels=labels,
        transform=build_transform(config["image_size"], train=False),
        data_root=config.get("data_root"),
        train=False,
    )
    print(f"Train label distribution: {describe_label_distribution(train_dataset, labels)}")
    sampler = build_sampler_from_config(config, train_dataset, labels)
    train_loader = DataLoader(
        train_dataset,
        batch_size=config["batch_size"],
        shuffle=sampler is None,
        sampler=sampler,
        num_workers=config["num_workers"],
        pin_memory=device.type == "cuda",
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=config["batch_size"],
        shuffle=False,
        num_workers=config["num_workers"],
        pin_memory=device.type == "cuda",
    )

    model = create_student_model(num_classes=len(labels), pretrained=True).to(device)
    pos_weight = build_pos_weight_from_config(config, train_dataset, labels, device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = AdamW(model.parameters(), lr=float(config["lr"]), weight_decay=float(config["weight_decay"]))
    scheduler = CosineAnnealingLR(optimizer, T_max=int(config["epochs"]))
    scaler = torch.cuda.amp.GradScaler(enabled=device.type == "cuda")

    best_map = -np.inf
    history = []
    best_path = os.path.join(config["checkpoint_dir"], "student_bce_best.pth")

    for epoch in range(1, int(config["epochs"]) + 1):
        train_loss = train_one_epoch(model, train_loader, criterion, optimizer, scaler, device)
        val_metrics, _ = evaluate_model(model, val_loader, device, threshold=float(config["threshold"]))
        scheduler.step()

        row = {"epoch": epoch, "train_loss": train_loss, **val_metrics}
        history.append(row)
        print(
            f"Epoch {epoch:03d}/{config['epochs']} "
            f"train_loss={train_loss:.4f} "
            f"val_mAP={val_metrics['mAP']:.4f} "
            f"val_macro_F1={val_metrics['macro_f1']:.4f} "
            f"val_micro_F1={val_metrics['micro_f1']:.4f} "
            f"val_mean_AUC={val_metrics['mean_auc']:.4f}"
        )

        if val_metrics["mAP"] > best_map:
            best_map = val_metrics["mAP"]
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "epoch": epoch,
                    "best_mAP": best_map,
                    "labels": labels,
                    "config": config,
                },
                best_path,
            )

    save_json({"best_mAP": best_map, "history": history, "labels": labels}, os.path.join(config["output_dir"], "student_bce_results.json"))


if __name__ == "__main__":
    main()
