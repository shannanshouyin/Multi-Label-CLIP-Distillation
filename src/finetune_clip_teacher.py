import argparse
import os
from pathlib import Path
from typing import Iterable, List

import numpy as np
import open_clip
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader
from tqdm import tqdm

from clip_teacher import DEFAULT_PROMPTS, load_clip_checkpoint
from dataset import MultiLabelImageDataset
from imbalance import build_pos_weight_from_config, build_sampler_from_config, describe_label_distribution
from metrics import multilabel_metrics
from utils import ensure_dir, get_device, load_config, save_json, seed_everything


def parse_args():
    parser = argparse.ArgumentParser(description="Fine-tune the last visual blocks of an OpenCLIP teacher.")
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--train_csv", default=None)
    parser.add_argument("--val_csv", default=None)
    parser.add_argument("--output_ckpt", default=None)
    return parser.parse_args()


def create_clip_model(config, device):
    model_name = config["clip_model"]
    checkpoint_path = config.get("clip_checkpoint") or None
    if checkpoint_path:
        model, preprocess_train, preprocess_val = open_clip.create_model_and_transforms(
            model_name,
            pretrained=None,
            device=device,
        )
        load_clip_checkpoint(model, checkpoint_path, map_location=device)
    else:
        model, preprocess_train, preprocess_val = open_clip.create_model_and_transforms(
            model_name,
            pretrained=config["clip_pretrained"],
            device=device,
        )
    return model, preprocess_train, preprocess_val


def freeze_for_last_block_tuning(
    model: nn.Module,
    last_blocks: int = 2,
    train_logit_scale: bool = True,
) -> int:
    for parameter in model.parameters():
        parameter.requires_grad_(False)

    resblocks = getattr(getattr(model.visual, "transformer", None), "resblocks", None)
    if resblocks is None:
        raise AttributeError("This script expects a ViT visual tower with visual.transformer.resblocks.")

    for block in resblocks[-last_blocks:]:
        for parameter in block.parameters():
            parameter.requires_grad_(True)

    for module_name in ("ln_post", "ln_pre"):
        module = getattr(model.visual, module_name, None)
        if module is not None:
            for parameter in module.parameters():
                parameter.requires_grad_(True)

    proj = getattr(model.visual, "proj", None)
    if isinstance(proj, nn.Parameter):
        proj.requires_grad_(True)

    if hasattr(model, "logit_scale"):
        model.logit_scale.requires_grad_(train_logit_scale)

    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)


@torch.no_grad()
def encode_prompt_pairs(model, tokenizer, labels: Iterable[str], device) -> torch.Tensor:
    features: List[torch.Tensor] = []
    model.eval()
    for label in labels:
        prompts = DEFAULT_PROMPTS.get(
            label,
            {
                "positive": f"a photo containing a {label}",
                "negative": f"a photo without a {label}",
            },
        )
        tokens = tokenizer([prompts["positive"], prompts["negative"]]).to(device)
        text_features = model.encode_text(tokens)
        text_features = F.normalize(text_features, dim=-1)
        features.append(text_features)
    return torch.stack(features, dim=0)


def clip_multilabel_logits(model, images: torch.Tensor, text_features: torch.Tensor) -> torch.Tensor:
    image_features = model.encode_image(images)
    image_features = F.normalize(image_features, dim=-1)
    logit_scale = model.logit_scale.exp()
    margins = []
    for class_idx in range(text_features.shape[0]):
        pair_logits = logit_scale * image_features @ text_features[class_idx].T
        margins.append(pair_logits[:, 0] - pair_logits[:, 1])
    return torch.stack(margins, dim=1)


def train_one_epoch(
    model,
    dataloader,
    text_features,
    criterion,
    optimizer,
    scaler,
    device,
    grad_accum_steps: int,
    max_grad_norm: float,
):
    model.train()
    total_loss = 0.0
    optimizer.zero_grad(set_to_none=True)
    amp_enabled = device.type == "cuda"

    for step, (images, targets) in enumerate(tqdm(dataloader, desc="Fine-tuning CLIP"), start=1):
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        with torch.autocast(device_type=device.type, enabled=amp_enabled):
            logits = clip_multilabel_logits(model, images, text_features)
            loss = criterion(logits, targets)
            scaled_loss = loss / grad_accum_steps

        scaler.scale(scaled_loss).backward()

        if step % grad_accum_steps == 0 or step == len(dataloader):
            if max_grad_norm > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(
                    [p for p in model.parameters() if p.requires_grad],
                    max_grad_norm,
                )
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)

        total_loss += loss.item() * images.size(0)

    return total_loss / len(dataloader.dataset)


@torch.no_grad()
def evaluate_clip(model, dataloader, text_features, device, threshold: float):
    model.eval()
    all_targets = []
    all_scores = []
    for images, targets in tqdm(dataloader, desc="Validating CLIP"):
        images = images.to(device, non_blocking=True)
        logits = clip_multilabel_logits(model, images, text_features)
        scores = torch.sigmoid(logits).cpu().numpy()
        all_scores.append(scores)
        all_targets.append(targets.numpy())
    y_true = np.concatenate(all_targets, axis=0)
    y_score = np.concatenate(all_scores, axis=0)
    return multilabel_metrics(y_true, y_score, threshold=threshold)


def main():
    args = parse_args()
    config = load_config(args.config)
    seed_everything(config.get("seed", 42))
    device = get_device(config)
    labels = config["labels"]
    ensure_dir(config["checkpoint_dir"])
    ensure_dir(config["output_dir"])

    model, preprocess_train, preprocess_val = create_clip_model(config, device)
    tokenizer = open_clip.get_tokenizer(config["clip_model"])
    trainable_params = freeze_for_last_block_tuning(
        model,
        last_blocks=int(config.get("clip_finetune_last_blocks", 2)),
        train_logit_scale=bool(config.get("clip_finetune_train_logit_scale", True)),
    )
    text_features = encode_prompt_pairs(model, tokenizer, labels, device)

    train_dataset = MultiLabelImageDataset(
        csv_path=args.train_csv or config.get("train_csv", "data/csv/train.csv"),
        labels=labels,
        transform=preprocess_train,
        data_root=config.get("data_root"),
        train=True,
    )
    val_dataset = MultiLabelImageDataset(
        csv_path=args.val_csv or config.get("val_csv", "data/csv/validation.csv"),
        labels=labels,
        transform=preprocess_val,
        data_root=config.get("data_root"),
        train=False,
    )

    batch_size = int(config.get("clip_finetune_batch_size", 8))
    print(f"Train label distribution: {describe_label_distribution(train_dataset, labels)}")
    sampler = build_sampler_from_config(config, train_dataset, labels)
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=sampler is None,
        sampler=sampler,
        num_workers=int(config["num_workers"]),
        pin_memory=device.type == "cuda",
        drop_last=False,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=int(config["num_workers"]),
        pin_memory=device.type == "cuda",
    )

    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = AdamW(
        trainable,
        lr=float(config.get("clip_finetune_lr", 1e-5)),
        weight_decay=float(config.get("clip_finetune_weight_decay", 5e-2)),
    )
    epochs = int(config.get("clip_finetune_epochs", 5))
    scheduler = CosineAnnealingLR(optimizer, T_max=epochs)
    pos_weight = build_pos_weight_from_config(config, train_dataset, labels, device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    scaler = torch.cuda.amp.GradScaler(enabled=device.type == "cuda")

    output_ckpt = args.output_ckpt or config.get(
        "clip_finetune_output",
        "checkpoints/clip/ViT-B-16_finetuned_last2_best.pth",
    )
    ensure_dir(str(Path(output_ckpt).parent))
    history = []
    best_map = -np.inf

    print(f"Trainable CLIP parameters: {trainable_params:,}")
    print(
        "Effective batch size: "
        f"{batch_size * int(config.get('clip_finetune_grad_accum_steps', 4))}"
    )

    for epoch in range(1, epochs + 1):
        train_loss = train_one_epoch(
            model=model,
            dataloader=train_loader,
            text_features=text_features,
            criterion=criterion,
            optimizer=optimizer,
            scaler=scaler,
            device=device,
            grad_accum_steps=int(config.get("clip_finetune_grad_accum_steps", 4)),
            max_grad_norm=float(config.get("clip_finetune_max_grad_norm", 1.0)),
        )
        val_metrics = evaluate_clip(
            model,
            val_loader,
            text_features,
            device,
            threshold=float(config["threshold"]),
        )
        scheduler.step()

        row = {"epoch": epoch, "train_loss": train_loss, **val_metrics}
        history.append(row)
        print(
            f"Epoch {epoch:03d}/{epochs} "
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
                output_ckpt,
            )
            print(f"Saved best fine-tuned CLIP checkpoint to {output_ckpt}")

    save_json(
        {
            "best_mAP": best_map,
            "history": history,
            "labels": labels,
            "clip_model": config["clip_model"],
            "start_checkpoint": config.get("clip_checkpoint") or config.get("clip_pretrained"),
            "best_checkpoint": output_ckpt,
        },
        os.path.join(config["output_dir"], "clip_finetune_results.json"),
    )


if __name__ == "__main__":
    main()
