import argparse

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from dataset import MultiLabelImageDataset, build_transform, read_table
from metrics import find_best_f1_thresholds, multilabel_metrics
from student_model import create_student_model
from utils import get_device, load_config, save_json, unwrap_checkpoint


@torch.no_grad()
def evaluate_model(model, dataloader, device, threshold: float, optimize_thresholds: bool = False):
    model.eval()
    all_targets = []
    all_scores = []
    for images, targets in tqdm(dataloader, desc="Evaluating"):
        images = images.to(device, non_blocking=True)
        logits = model(images)
        scores = torch.sigmoid(logits).cpu().numpy()
        all_scores.append(scores)
        all_targets.append(targets.numpy())
    y_true = np.concatenate(all_targets, axis=0)
    y_score = np.concatenate(all_scores, axis=0)
    if optimize_thresholds:
        threshold = find_best_f1_thresholds(y_true, y_score)
    return multilabel_metrics(y_true, y_score, threshold=threshold), y_score


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate a multilabel student model.")
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--csv", required=True)
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--output_json", default="outputs/evaluate_results.json")
    parser.add_argument("--predictions_csv", default=None, help="Optional CSV path for per-image student probabilities.")
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--optimize_thresholds", action="store_true", help="Search per-class thresholds that maximize F1 on this CSV.")
    return parser.parse_args()


def main():
    args = parse_args()
    config = load_config(args.config)
    device = get_device(config)
    labels = config["labels"]

    transform = build_transform(config["image_size"], train=False)
    dataset = MultiLabelImageDataset(
        args.csv,
        labels=labels,
        transform=transform,
        data_root=config.get("data_root"),
        train=False,
    )
    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size or config["batch_size"],
        shuffle=False,
        num_workers=config["num_workers"],
        pin_memory=device.type == "cuda",
    )

    model = create_student_model(num_classes=len(labels), pretrained=False).to(device)
    checkpoint = torch.load(args.ckpt, map_location=device)
    model.load_state_dict(unwrap_checkpoint(checkpoint))

    results, y_score = evaluate_model(
        model,
        dataloader,
        device,
        threshold=config["threshold"],
        optimize_thresholds=args.optimize_thresholds or bool(config.get("optimize_thresholds", False)),
    )
    results["labels"] = labels
    results["csv"] = args.csv
    results["ckpt"] = args.ckpt
    save_json(results, args.output_json)
    print(results)

    if args.predictions_csv:
        df = read_table(dataset.csv_path)
        for idx, label in enumerate(labels):
            df[f"pred_{label}"] = y_score[:, idx]
        df.to_csv(args.predictions_csv, index=False)
        print(f"Saved student predictions to {args.predictions_csv}")


if __name__ == "__main__":
    main()
