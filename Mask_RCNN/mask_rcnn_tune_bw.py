#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import time
import json
import copy
import random
import numpy as np
from PIL import Image

import torch
import torchvision
from torch.utils.data import Dataset, DataLoader
from torchvision.transforms import functional as F

import optuna

# ============================================================
# HARD SETTINGS (ATHENA)
# ============================================================

DATASET_ROOT = "/net/tscratch/people/plgpiotrszubert/data/historical_aerial/HPO_BW"

TRAIN_IMAGES = os.path.join(DATASET_ROOT, "images/train")
TRAIN_MASKS  = os.path.join(DATASET_ROOT, "maskrcnn_labels/train")

VAL_IMAGES = os.path.join(DATASET_ROOT, "images/val")
VAL_MASKS  = os.path.join(DATASET_ROOT, "maskrcnn_labels/val")

PROJECT_DIR = "/net/tscratch/people/plgpiotrszubert/logs/004_HPO_MaskRCNN_BW"

IMG_SIZE = 640
BATCH = 32
EPOCHS = 20
AMP = True
NUM_TRIALS = 50
SEED = 42
IOU_THR_FOR_MAP = 0.5

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

os.makedirs(PROJECT_DIR, exist_ok=True)

# ============================================================
# REPRODUCIBILITY
# ============================================================

def seed_everything(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

seed_everything(SEED)
torch.backends.cudnn.benchmark = True

# ============================================================
# DATASET (LOAD EVERYTHING INTO RAM)
# ============================================================

class GrayscaleMaskRCNNDatasetRAM(Dataset):
    def __init__(self, image_dir, mask_dir):
        self.images = []
        self.targets = []

        image_files = sorted(f for f in os.listdir(image_dir) if f.endswith(".png"))
        mask_files  = sorted(f for f in os.listdir(mask_dir)  if f.endswith(".png"))

        assert len(image_files) == len(mask_files)

        print(f"Loading {len(image_files)} samples into RAM...")

        for idx, (img_f, msk_f) in enumerate(zip(image_files, mask_files)):
            img_path  = os.path.join(image_dir, img_f)
            mask_path = os.path.join(mask_dir, msk_f)

            try:
                img  = Image.open(img_path).convert("L")
                mask = Image.open(mask_path)
            except Exception:
                continue

            img_tensor = F.to_tensor(img)
            mask_np = np.array(mask)

            obj_ids = np.unique(mask_np)
            obj_ids = obj_ids[obj_ids != 0]
            if len(obj_ids) == 0:
                continue

            masks = mask_np == obj_ids[:, None, None]

            boxes = []
            valid_masks = []

            for m in masks:
                pos = np.where(m)
                if pos[0].size == 0:
                    continue
                xmin, xmax = pos[1].min(), pos[1].max()
                ymin, ymax = pos[0].min(), pos[0].max()
                if xmax <= xmin or ymax <= ymin:
                    continue
                boxes.append([xmin, ymin, xmax, ymax])
                valid_masks.append(m)

            if len(boxes) == 0:
                continue

            target = {
                "boxes": torch.tensor(boxes, dtype=torch.float32),
                "labels": torch.ones((len(boxes),), dtype=torch.int64),
                "masks": torch.tensor(np.array(valid_masks), dtype=torch.bool),
                "image_id": torch.tensor([len(self.images)])
            }

            self.images.append(img_tensor)
            self.targets.append(target)

            if (idx + 1) % 100 == 0:
                print(f"  loaded {idx + 1}/{len(image_files)}")

        print(f"✅ Loaded {len(self.images)} valid samples")

    def __getitem__(self, idx):
        return self.images[idx], copy.deepcopy(self.targets[idx])

    def __len__(self):
        return len(self.images)

def collate_fn(batch):
    return tuple(zip(*batch))

# ============================================================
# MODEL
# ============================================================

def get_model(num_classes=2):
    model = torchvision.models.detection.maskrcnn_resnet50_fpn(weights="DEFAULT")

    model.backbone.body.conv1 = torch.nn.Conv2d(
        1, 64, kernel_size=7, stride=2, padding=3, bias=False
    )

    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = (
        torchvision.models.detection.faster_rcnn.FastRCNNPredictor(
            in_features, num_classes
        )
    )

    in_features_mask = model.roi_heads.mask_predictor.conv5_mask.in_channels
    model.roi_heads.mask_predictor = (
        torchvision.models.detection.mask_rcnn.MaskRCNNPredictor(
            in_features_mask, 256, num_classes
        )
    )

    from torchvision.models.detection.transform import GeneralizedRCNNTransform
    model.transform = GeneralizedRCNNTransform(
        min_size=IMG_SIZE,
        max_size=IMG_SIZE,
        image_mean=[0.5],
        image_std=[0.5],
    )

    return model

# ============================================================
# TRAIN / VALIDATE
# ============================================================

def train_one_epoch(model, optimizer, loader):
    model.train()
    scaler = torch.cuda.amp.GradScaler(enabled=AMP)
    total = 0.0

    for images, targets in loader:
        images = [img.to(DEVICE, non_blocking=True) for img in images]
        targets = [{k: v.to(DEVICE) for k, v in t.items()} for t in targets]

        optimizer.zero_grad(set_to_none=True)

        with torch.cuda.amp.autocast(enabled=AMP):
            loss_dict = model(images, targets)
            loss = sum(loss_dict.values())

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        total += loss.item()

    return total / max(len(loader), 1)

@torch.no_grad()
def validate(model, loader):
    model.eval()
    maps = []

    for images, targets in loader:
        images = [img.to(DEVICE) for img in images]
        targets = [{k: v.to(DEVICE) for k, v in t.items()} for t in targets]
        outputs = model(images)

        for out, tgt in zip(outputs, targets):
            if "masks" not in out or len(out["masks"]) == 0:
                continue
            pm = (out["masks"][0, 0] > 0.5)
            gm = tgt["masks"][0]
            inter = (pm & gm).sum().item()
            union = (pm | gm).sum().item()
            if union > 0:
                maps.append(inter / union)

    return float(np.mean(maps)) if maps else 0.0

# ============================================================
# OPTUNA OBJECTIVE
# ============================================================

def objective(trial):
    cfg = {
        "lr": trial.suggest_float("lr", 1e-5, 5e-3, log=True),
        "weight_decay": trial.suggest_float("weight_decay", 1e-6, 5e-3, log=True),
        "momentum": trial.suggest_float("momentum", 0.80, 0.97),
    }

    model = get_model().to(DEVICE)

    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=cfg["lr"],
        momentum=cfg["momentum"],
        weight_decay=cfg["weight_decay"],
    )

    best_map = -1.0

    for epoch in range(1, EPOCHS + 1):
        train_one_epoch(model, optimizer, train_loader)
        m = validate(model, val_loader)

        best_map = max(best_map, m)
        trial.report(m, epoch)

        if trial.should_prune():
            raise optuna.TrialPruned()

    return best_map

# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":

    train_ds = GrayscaleMaskRCNNDatasetRAM(TRAIN_IMAGES, TRAIN_MASKS)
    val_ds   = GrayscaleMaskRCNNDatasetRAM(VAL_IMAGES, VAL_MASKS)

    train_loader = DataLoader(
        train_ds,
        batch_size=BATCH,
        shuffle=True,
        num_workers=0,
        pin_memory=True,
        collate_fn=collate_fn,
    )

    val_loader = DataLoader(
        val_ds,
        batch_size=BATCH,
        shuffle=False,
        num_workers=0,
        pin_memory=True,
        collate_fn=collate_fn,
    )

    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=SEED),
        pruner=optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=3),
        storage=f"sqlite:///{PROJECT_DIR}/optuna_maskrcnn_bw.db",
        load_if_exists=True,
    )

    study.optimize(objective, n_trials=NUM_TRIALS, gc_after_trial=True)

    print("\n✅ BEST TRIAL")
    print(json.dumps(study.best_trial.params, indent=2))
    print("Best mAP:", study.best_value)