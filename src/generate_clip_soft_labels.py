import argparse

import pandas as pd
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from clip_teacher import CLIPTeacher
from dataset import MultiLabelImageDataset
from utils import get_device, load_config


def parse_args():
    parser = argparse.ArgumentParser(description="Generate CLIP teacher soft labels.")
    parser.add_argument("--input_csv", default="data/csv/train.csv")
    parser.add_argument("--output_csv", default="data/csv/train_with_clip_soft.csv")
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--batch_size", type=int, default=None)
    return parser.parse_args()


def main():
    args = parse_args()
    config = load_config(args.config)
    labels = config["labels"]
    device = get_device(config)

    teacher = CLIPTeacher(
        labels=labels,
        model_name=config["clip_model"],
        pretrained=config["clip_pretrained"],
        checkpoint_path=config.get("clip_checkpoint") or None,
        device=device,
    )
    dataset = MultiLabelImageDataset(
        csv_path=args.input_csv,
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

    all_probs = []
    with torch.no_grad():
        for images, _ in tqdm(dataloader, desc="Generating CLIP soft labels"):
            probs = teacher(images).cpu()
            all_probs.append(probs)

    teacher_probs = torch.cat(all_probs, dim=0).numpy()
    if not ((teacher_probs >= 0.0).all() and (teacher_probs <= 1.0).all()):
        raise ValueError("Teacher probabilities must be in [0, 1].")

    df = pd.read_csv(args.input_csv)
    for idx, label in enumerate(labels):
        df[f"t_{label}"] = teacher_probs[:, idx]
    df.to_csv(args.output_csv, index=False)
    print(f"Saved soft labels to {args.output_csv}")


if __name__ == "__main__":
    main()
