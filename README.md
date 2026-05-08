# Multi-Label CLIP Distillation

This is a PyTorch project for image-level multi-label recognition with **a funetined CLIP  teacher** and **a MobileNetV3-Large student**.

The model predicts independent sigmoid probabilities for:

- `door`
- `table`
- `chair`
- `shelf`

It does not use bounding boxes and does not use softmax across the four labels.

## Project Layout

```text
configs/config.yaml
data/csv/train.csv
data/csv/validation.csv
data/csv/open_images_v7_classifications.csv
checkpoints/
outputs/
src/
requirements.txt
```

## Setup With Conda

```bash
conda create -n distill python=3.10 -y
conda activate distill
pip install -r requirements.txt
```

If the `distill` conda environment already exists, use:

```bash
conda activate distill
pip install -r requirements.txt
```

If you use CUDA, install the PyTorch build that matches your driver from the official PyTorch instructions inside the `distill` environment before installing the remaining requirements.

## Manual CLIP Weight Download

You can avoid automatic downloads by manually downloading the CLIP checkpoint and loading it from the project directory.

Download this file from Hugging Face:

```text
https://huggingface.co/laion/CLIP-ViT-B-16-laion2B-s34B-b88K/blob/main/open_clip_pytorch_model.bin
```

Put it here:

```text
checkpoints/clip/ViT-B-16-laion2b_s34b_b88k/open_clip_pytorch_model.bin
```

Then edit `configs/config.yaml`:

```yaml
clip_model: "ViT-B-16"
clip_pretrained: "laion2b_s34b_b88k"
clip_checkpoint: "checkpoints/clip/ViT-B-16-laion2b_s34b_b88k/open_clip_pytorch_model.bin"
```

After that, run soft-label generation normally:

```bash
conda activate distill

python src/generate_clip_soft_labels.py \
  --config configs/config.yaml \
  --input_csv data/csv/train.csv \
  --output_csv data/csv/train_with_clip_soft.csv
```

## Data Format

CSV files should contain:

```csv
filepath,door,table,chair,shelf
fiftyone/open-images-v7/train/data/example.jpg,1,0,1,0
```

The default config uses `data_root: data`, so relative paths like `fiftyone/open-images-v7/...jpg` resolve to `data/fiftyone/open-images-v7/...jpg`.



## 1. Fine-Tune CLIP ViT-B-16 Teacher

If CLIP zero-shot performs poorly, fine-tune only the last visual transformer blocks of CLIP ViT-B-16 on the four-label training set, then use the fine-tuned CLIP checkpoint as the teacher.

For an RTX 4060 with 8GB VRAM, the default config is conservative:

```yaml
clip_finetune_epochs: 5
clip_finetune_batch_size: 8
clip_finetune_grad_accum_steps: 4
clip_finetune_lr: 1e-5
clip_finetune_weight_decay: 5e-2
clip_finetune_last_blocks: 2
clip_finetune_train_logit_scale: true
clip_finetune_max_grad_norm: 1.0
clip_finetune_output: "checkpoints/clip/ViT-B-16_finetuned_last2_best.pth"
```

First make sure `configs/config.yaml` points to the original ViT-B-16 checkpoint:

```yaml
clip_model: "ViT-B-16"
clip_pretrained: "laion2b_s34b_b88k"
clip_checkpoint: "checkpoints/clip/ViT-B-16-laion2b_s34b_b88k/open_clip_pytorch_model.bin"
```

Then fine-tune:

```bash
conda activate distill

python src/finetune_clip_teacher.py \
  --config configs/config.yaml \
  --train_csv data/csv/train.csv \
  --val_csv data/csv/validation.csv
```

Best fine-tuned CLIP checkpoint:

```text
checkpoints/clip/ViT-B-16_finetuned_last2_best.pth
```

Fine-tuning metrics:

```text
outputs/clip_finetune_results.json
```

After fine-tuning, edit `configs/config.yaml` to use the fine-tuned teacher:

```yaml
clip_model: "ViT-B-16"
clip_pretrained: "laion2b_s34b_b88k"
clip_checkpoint: "checkpoints/clip/ViT-B-16_finetuned_last2_best.pth"
```

Evaluate the fine-tuned teacher directly:

```bash
python src/evaluate_clip_zeroshot.py \
  --config configs/config.yaml \
  --csv data/csv/validation.csv \
  --output_json outputs/clip_finetuned_vit_b16_results.json \
  --predictions_csv outputs/clip_finetuned_vit_b16_predictions.csv
```



## 2. Generate CLIP Soft Labels

```bash
conda activate distill

python src/generate_clip_soft_labels.py \
  --config configs/config.yaml \
  --input_csv data/csv/train.csv \
  --output_csv data/csv/train_with_clip_soft.csv
```

This creates:

```csv
filepath,door,table,chair,shelf,t_door,t_table,t_chair,t_shelf
```

CLIP is frozen and each label is scored with its own positive/negative prompt pair.

## 3. Train BCE Baseline

```bash
conda activate distill

python src/train_student_bce.py --config configs/config.yaml
```

Best checkpoint:

```text
checkpoints/student_bce_best.pth
```

Results:

```text
outputs/student_bce_results.json
```



## 4. Train KD Student

Run soft-label generation first, then:

```bash
conda activate distill

python src/train_student_kd.py --config configs/config.yaml
```

Best checkpoint:

```text
checkpoints/student_kd_best.pth
```

Results:

```text
outputs/student_kd_results.json
```



## 5. Evaluate

```bash
conda activate distill

python src/evaluate.py \
  --config configs/config.yaml \
  --csv data/csv/validation.csv \
  --ckpt checkpoints/student_kd_best.pth \
  --output_json outputs/eval_kd.json \
  --predictions_csv outputs/eval_kd_predictions.csv
```

The predictions CSV keeps the original columns and appends `pred_door`, `pred_table`, `pred_chair`, and `pred_shelf` with the student's sigmoid probabilities.
