import argparse
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from clip_teacher import CLIPTeacher
from dataset import MultiLabelImageDataset, read_table
from metrics import find_best_f1_thresholds, multilabel_metrics
from utils import get_device, load_config, save_json


@torch.no_grad()
def evaluate_clip_teacher(teacher, dataloader, device, threshold: float, optimize_thresholds: bool = False):
    teacher.eval()
    all_targets = []
    all_scores = []

    for images, targets in tqdm(dataloader, desc="Evaluating CLIP zero-shot"):
        images = images.to(device, non_blocking=True)
        scores = teacher(images).cpu().numpy()
        all_scores.append(scores)
        all_targets.append(targets.numpy())

    y_true = np.concatenate(all_targets, axis=0)
    y_score = np.concatenate(all_scores, axis=0)
    if optimize_thresholds:
        threshold = find_best_f1_thresholds(y_true, y_score)
    return multilabel_metrics(y_true, y_score, threshold=threshold), y_score


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate CLIP zero-shot teacher on a multilabel CSV/XLSX.")
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--csv", default=None, help="CSV/XLSX to evaluate. Defaults to val_csv in config.")
    parser.add_argument("--output_json", default="outputs/clip_zeroshot_results.json")
    parser.add_argument("--predictions_csv", default=None, help="Optional CSV path for per-image CLIP probabilities.")
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--clip_model", default=None, help="Override clip_model from config.")
    parser.add_argument("--clip_pretrained", default=None, help="Override clip_pretrained from config.")
    parser.add_argument("--clip_checkpoint", default=None, help="Override clip_checkpoint from config.")
    parser.add_argument("--optimize_thresholds", action="store_true", help="Search per-class thresholds that maximize F1 on this CSV.")
    return parser.parse_args()


def checkpoint_info(checkpoint_path):
    if not checkpoint_path:
        return {"clip_checkpoint": None}
    path = Path(checkpoint_path).expanduser()
    info = {
        "clip_checkpoint": checkpoint_path,
        "clip_checkpoint_abs": str(path.resolve()),
        "clip_checkpoint_exists": path.exists(),
    }
    if path.exists():
        stat = path.stat()
        info["clip_checkpoint_size"] = stat.st_size
        info["clip_checkpoint_mtime"] = stat.st_mtime
    return info


def main():
    args = parse_args()
    config = load_config(args.config)
    labels = config["labels"]
    device = get_device(config)
    csv_path = args.csv or config.get("val_csv", "data/csv/validation.csv")
    clip_model = args.clip_model or config["clip_model"]
    clip_pretrained = args.clip_pretrained or config["clip_pretrained"]
    clip_checkpoint = args.clip_checkpoint if args.clip_checkpoint is not None else (config.get("clip_checkpoint") or None)

    teacher = CLIPTeacher(
        labels=labels,
        model_name=clip_model,
        pretrained=clip_pretrained,
        checkpoint_path=clip_checkpoint,
        device=device,
    )

    dataset = MultiLabelImageDataset(
        csv_path=csv_path,
        labels=labels,
        transform=teacher.preprocess,
        train=False,
        data_root=config.get("data_root"),
    )
    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size or config["batch_size"],
        shuffle=False,
        num_workers=config["num_workers"],
        pin_memory=device.type == "cuda",
    )

    results, y_score = evaluate_clip_teacher(
        teacher,
        dataloader,
        device,
        threshold=float(config["threshold"]),
        optimize_thresholds=args.optimize_thresholds or bool(config.get("optimize_thresholds", False)),
    )
    results.update(
        {
            "labels": labels,
            "csv": csv_path,
            "clip_model": clip_model,
            "clip_pretrained": clip_pretrained,
            "threshold": float(config["threshold"]),
        }
    )
    results.update(checkpoint_info(clip_checkpoint))
    save_json(results, args.output_json)
    print(results)

    if args.predictions_csv:
        df = read_table(dataset.csv_path)
        for idx, label in enumerate(labels):
            df[f"clip_{label}"] = y_score[:, idx]
        df.to_csv(args.predictions_csv, index=False)
        print(f"Saved CLIP zero-shot predictions to {args.predictions_csv}")


if __name__ == "__main__":
    main()
