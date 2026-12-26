"""
Docstring for Athena_training.HpcTrainingUtils

2026-02-07

Util functions for training on HPC clusters.

"""


# Progress bar
def print_progress_bar(iteration, total, prefix='', suffix='', length=50):
    percent = f"{100 * (iteration / float(total)):.1f}"
    filled_length = int(length * iteration // total)
    bar = '=' * filled_length + '-' * (length - filled_length)
    print(f'\r{prefix} |{bar}| {percent}% {suffix}', end='', flush = True)
    if iteration == total:
        print()



#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Mask R-CNN + Ray Tune (Athena-ready, NO argparse)
Fixes: TypeError ray.cloudpickle.dumps(<ImplicitFunc>) failed
Solution #1: trainable is TOP-LEVEL and captures nothing non-serializable.
"""

import os
import time
import json

import ray
from ray import tune


# ============================================================
# HARD-CODED SETTINGS (EDIT THESE)
# ============================================================

# Dataset paths (instance masks: 0 background, 1..N instance IDs)
TRAIN_IMAGES = "/net/tscratch/people/plgpiotrszubert/data/.../images/train"
TRAIN_MASKS  = "/net/tscratch/people/plgpiotrszubert/data/.../masks/train"
VAL_IMAGES   = "/net/tscratch/people/plgpiotrszubert/data/.../images/val"
VAL_MASKS    = "/net/tscratch/people/plgpiotrszubert/data/.../masks/val"

# Output / experiment tracking
PROJECT_DIR = "/net/tscratch/people/plgpiotrszubert/logs/maskrcnn_hpo"
RUN_NAME    = "ray_tune_hpo_maskrcnn_grayscale_no_aug"

# Training (fixed like your YOLO tune script)
IMG_SIZE = 640
BATCH    = 8
EPOCHS   = 15
WORKERS  = 8
AMP      = True

# Ray resources
RAY_NUM_CPUS     = 16
RAY_NUM_GPUS     = 1
CPUS_PER_TRIAL   = 16
GPUS_PER_TRIAL   = 1
RAY_TEMP_DIR     = "/tmp/ray"

# HPO
NUM_SAMPLES      = 200
IOU_THR_FOR_MAP  = 0.5
SEED             = 42

# Optional: debug speed-up (None = full epoch)
MAX_BATCHES_PER_EPOCH = None  # e.g. 25

# ============================================================


def trainable(config, checkpoint_dir=None):
    """
    IMPORTANT:
    - This function is TOP-LEVEL (module scope).
    - It does NOT close over non-serializable objects.
    - It creates model/datasets/loaders/loggers INSIDE the function.
    This avoids Ray Tune cloudpickle failures when registering the experiment.
    """
    # Local imports to avoid pickling issues at experiment registration time
    import random
    import numpy as np
    from PIL import Image

    import torch
    import torchvision
    from torch.utils.data import Dataset, DataLoader
    from torchvision.transforms import functional as F

    # -----------------------------
    # Reproducibility
    # -----------------------------
    def seed_everything(seed=42):
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    seed_everything(SEED)
    torch.backends.cudnn.benchmark = True

    device = torch.device("cuda" if torch.cuda.is_available() and GPUS_PER_TRIAL > 0 else "cpu")

    # -----------------------------
    # Data utilities
    # -----------------------------
    def collate_fn(batch):
        batch = [b for b in batch if b is not None and b[0] is not None]
        return tuple(zip(*batch))

    class GrayscaleMaskRCNNDatasetDrive(Dataset):
        """
        Expects:
          - image_dir: .png grayscale images
          - mask_dir : .png masks with instance IDs (0=background, 1..N = instances)
        """
        def __init__(self, image_dir, mask_dir, img_ext=".png", mask_ext=".png"):
            self.image_dir = image_dir
            self.mask_dir = mask_dir
            self.image_files = sorted([f for f in os.listdir(image_dir) if f.endswith(img_ext)])
            self.mask_files = sorted([f for f in os.listdir(mask_dir) if f.endswith(mask_ext)])
            assert len(self.image_files) == len(self.mask_files), "Mismatch between images and masks"

        def __len__(self):
            return len(self.image_files)

        def __getitem__(self, idx):
            img_path = os.path.join(self.image_dir, self.image_files[idx])
            mask_path = os.path.join(self.mask_dir, self.mask_files[idx])

            try:
                img = Image.open(img_path).convert("L")
                mask = Image.open(mask_path)
            except Exception:
                return None

            img_tensor = F.to_tensor(img)  # [1,H,W], float32 [0,1]
            mask_np = np.array(mask)

            obj_ids = np.unique(mask_np)
            obj_ids = obj_ids[obj_ids != 0]

            if len(obj_ids) == 0:
                target = {
                    "boxes": torch.zeros((0, 4), dtype=torch.float32),
                    "labels": torch.zeros((0,), dtype=torch.int64),
                    "masks": torch.zeros((0, mask_np.shape[0], mask_np.shape[1]), dtype=torch.uint8),
                    "image_id": torch.tensor([idx]),
                }
                return img_tensor, target

            masks = mask_np == obj_ids[:, None, None]  # [N,H,W]

            boxes = []
            valid_masks = []
            for m in masks:
                pos = np.where(m)
                if pos[0].size == 0 or pos[1].size == 0:
                    continue
                xmin, xmax = np.min(pos[1]), np.max(pos[1])
                ymin, ymax = np.min(pos[0]), np.max(pos[0])
                if xmax <= xmin or ymax <= ymin:
                    continue
                boxes.append([xmin, ymin, xmax, ymax])
                valid_masks.append(m)

            if len(boxes) == 0:
                target = {
                    "boxes": torch.zeros((0, 4), dtype=torch.float32),
                    "labels": torch.zeros((0,), dtype=torch.int64),
                    "masks": torch.zeros((0, mask_np.shape[0], mask_np.shape[1]), dtype=torch.uint8),
                    "image_id": torch.tensor([idx]),
                }
                return img_tensor, target

            boxes = torch.as_tensor(boxes, dtype=torch.float32)
            labels = torch.ones((len(boxes),), dtype=torch.int64)  # single foreground class
            masks_tensor = torch.as_tensor(np.array(valid_masks), dtype=torch.uint8)

            target = {
                "boxes": boxes,
                "labels": labels,
                "masks": masks_tensor,
                "image_id": torch.tensor([idx]),
            }
            return img_tensor, target

    # -----------------------------
    # Model
    # -----------------------------
    def get_model_instance_segmentation(num_classes=2, img_size=640):
        # Torchvision version compatibility
        try:
            from torchvision.models.detection import maskrcnn_resnet50_fpn, MaskRCNN_ResNet50_FPN_Weights
            model = maskrcnn_resnet50_fpn(weights=MaskRCNN_ResNet50_FPN_Weights.DEFAULT)
        except Exception:
            from torchvision.models.detection import maskrcnn_resnet50_fpn
            model = maskrcnn_resnet50_fpn(pretrained=True)

        # Grayscale input
        model.backbone.body.conv1 = torch.nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)

        # Replace heads
        in_features = model.roi_heads.box_predictor.cls_score.in_features
        model.roi_heads.box_predictor = torchvision.models.detection.faster_rcnn.FastRCNNPredictor(in_features, num_classes)

        in_features_mask = model.roi_heads.mask_predictor.conv5_mask.in_channels
        model.roi_heads.mask_predictor = torchvision.models.detection.mask_rcnn.MaskRCNNPredictor(in_features_mask, 256, num_classes)

        # Fixed transform
        from torchvision.models.detection.transform import GeneralizedRCNNTransform
        model.transform = GeneralizedRCNNTransform(
            min_size=img_size,
            max_size=img_size,
            image_mean=[0.5],
            image_std=[0.5],
        )
        return model

    # -----------------------------
    # Metrics (lightweight proxy)
    # -----------------------------
    def compute_iou(pred_mask, true_mask):
        pred_mask = pred_mask.bool()
        true_mask = true_mask.bool()
        inter = (pred_mask & true_mask).sum().item()
        union = (pred_mask | true_mask).sum().item()
        return inter / union if union != 0 else 1.0

    def compute_dice(pred_mask, true_mask):
        pred_mask = pred_mask.bool()
        true_mask = true_mask.bool()
        inter = (pred_mask & true_mask).sum().item()
        total = pred_mask.sum().item() + true_mask.sum().item()
        return 2 * inter / total if total != 0 else 1.0

    def compute_pixel_accuracy(pred_mask, true_mask):
        pred_mask = pred_mask.bool()
        true_mask = true_mask.bool()
        correct = (pred_mask == true_mask).sum().item()
        return correct / true_mask.numel()

    def compute_map_proxy(outputs, targets, iou_threshold=0.5):
        precisions = []
        for output, target in zip(outputs, targets):
            if "masks" not in output or len(output["masks"]) == 0 or len(target["masks"]) == 0:
                continue

            pred_masks = (output["masks"].detach().cpu() > 0.5)
            if pred_masks.ndim == 4:
                pred_masks = pred_masks.squeeze(1)  # [N,H,W]
            pred_scores = output.get("scores", torch.ones((pred_masks.shape[0],))).detach().cpu()

            order = torch.argsort(pred_scores, descending=True)
            pred_masks = pred_masks[order]

            gt_masks = (target["masks"].detach().cpu() > 0.5)

            matched = set()
            tp, fp = 0, 0

            for pm in pred_masks:
                best_iou = 0.0
                best_j = -1
                for j, gm in enumerate(gt_masks):
                    if j in matched:
                        continue
                    iou = compute_iou(pm, gm)
                    if iou > best_iou:
                        best_iou = iou
                        best_j = j
                if best_iou >= iou_threshold and best_j >= 0:
                    tp += 1
                    matched.add(best_j)
                else:
                    fp += 1

            prec = tp / (tp + fp + 1e-6) if (tp + fp) > 0 else 0.0
            precisions.append(prec)

        return float(np.mean(precisions)) if precisions else 0.0

    @torch.no_grad()
    def validate(model, loader, amp=True):
        model.eval()
        ious, dices, accs, maps = [], [], [], []

        for images, targets in loader:
            images = [img.to(device) for img in images]
            targets = [{k: v.to(device) for k, v in t.items()} for t in targets]

            with torch.cuda.amp.autocast(enabled=(amp and device.type == "cuda")):
                outputs = model(images)

            for out, tgt in zip(outputs, targets):
                if len(out.get("masks", [])) == 0 or len(tgt.get("masks", [])) == 0:
                    continue
                pred_mask = out["masks"][0, 0] > 0.5
                true_mask = tgt["masks"][0] > 0.5
                ious.append(compute_iou(pred_mask, true_mask))
                dices.append(compute_dice(pred_mask, true_mask))
                accs.append(compute_pixel_accuracy(pred_mask, true_mask))

            maps.append(compute_map_proxy(outputs, targets, iou_threshold=IOU_THR_FOR_MAP))

        return {
            "iou": float(np.mean(ious)) if ious else 0.0,
            "dice": float(np.mean(dices)) if dices else 0.0,
            "acc": float(np.mean(accs)) if accs else 0.0,
            "map": float(np.mean(maps)) if maps else 0.0,
        }

    def train_one_epoch(model, optimizer, loader, amp=True, max_batches=None):
        model.train()
        scaler = torch.cuda.amp.GradScaler(enabled=(amp and device.type == "cuda"))

        running = 0.0
        n = 0

        for i, (images, targets) in enumerate(loader):
            if max_batches is not None and i >= max_batches:
                break

            images = [img.to(device) for img in images]
            targets = [{k: v.to(device) for k, v in t.items()} for t in targets]

            optimizer.zero_grad(set_to_none=True)

            with torch.cuda.amp.autocast(enabled=(amp and device.type == "cuda")):
                loss_dict = model(images, targets)
                loss = sum(v for v in loss_dict.values())

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            running += loss.item()
            n += 1

        return running / max(n, 1)

    # -----------------------------
    # Build everything
    # -----------------------------
    train_ds = GrayscaleMaskRCNNDatasetDrive(TRAIN_IMAGES, TRAIN_MASKS)
    val_ds   = GrayscaleMaskRCNNDatasetDrive(VAL_IMAGES, VAL_MASKS)

    train_loader = DataLoader(
        train_ds,
        batch_size=BATCH,
        shuffle=True,
        num_workers=WORKERS,
        pin_memory=True,
        persistent_workers=(WORKERS > 0),
        collate_fn=collate_fn,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=BATCH,
        shuffle=False,
        num_workers=WORKERS,
        pin_memory=True,
        persistent_workers=(WORKERS > 0),
        collate_fn=collate_fn,
    )

    model = get_model_instance_segmentation(num_classes=2, img_size=IMG_SIZE).to(device)

    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=config["lr"],
        momentum=config["momentum"],
        weight_decay=config["weight_decay"],
    )

    scheduler = None
    if config["scheduler"] == "steplr":
        scheduler = torch.optim.lr_scheduler.StepLR(
            optimizer,
            step_size=int(config["step_size"]),
            gamma=float(config["gamma"]),
        )
    elif config["scheduler"] == "plateau":
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="max",
            patience=int(config["patience"]),
            factor=float(config["factor"]),
        )

    start_epoch = 1
    best_map = -1.0

    # -----------------------------
    # Restore (Tune passes checkpoint_dir into trainable when resuming)
    # -----------------------------
    if checkpoint_dir:
        ckpt_path = os.path.join(checkpoint_dir, "state.pt")
        if os.path.exists(ckpt_path):
            state = torch.load(ckpt_path, map_location="cpu")
            model.load_state_dict(state["model"])
            optimizer.load_state_dict(state["optim"])
            if scheduler is not None and state.get("sched") is not None:
                scheduler.load_state_dict(state["sched"])
            start_epoch = int(state.get("epoch", 0)) + 1
            best_map = float(state.get("best_map", best_map))

    # -----------------------------
    # Train loop
    # -----------------------------
    for epoch in range(start_epoch, EPOCHS + 1):
        t0 = time.time()

        loss = train_one_epoch(
            model, optimizer, train_loader,
            amp=AMP, max_batches=MAX_BATCHES_PER_EPOCH
        )
        metrics = validate(model, val_loader, amp=AMP)

        # scheduler step
        if scheduler is not None:
            if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                scheduler.step(metrics["map"])
            else:
                scheduler.step()

        if metrics["map"] > best_map:
            best_map = metrics["map"]

        # checkpoint
        with tune.checkpoint_dir(step=epoch) as d:
            torch.save(
                {
                    "model": model.state_dict(),
                    "optim": optimizer.state_dict(),
                    "sched": scheduler.state_dict() if scheduler is not None else None,
                    "epoch": epoch,
                    "best_map": best_map,
                    "config": dict(config),
                },
                os.path.join(d, "state.pt"),
            )

        tune.report(
            loss=loss,
            map=metrics["map"],
            iou=metrics["iou"],
            dice=metrics["dice"],
            acc=metrics["acc"],
            best_map=best_map,
            lr=optimizer.param_groups[0]["lr"],
            epoch_time_s=time.time() - t0,
        )


def main():
    os.makedirs(PROJECT_DIR, exist_ok=True)

    # Ray init (local)
    ray.init(
        num_cpus=RAY_NUM_CPUS,
        num_gpus=RAY_NUM_GPUS,
        _temp_dir=RAY_TEMP_DIR,
        ignore_reinit_error=True,
    )

    # Search space
    space = {
        "lr": tune.loguniform(1e-5, 5e-3),
        "weight_decay": tune.loguniform(1e-6, 5e-3),
        "momentum": tune.uniform(0.80, 0.97),

        "scheduler": tune.choice(["none", "steplr", "plateau"]),
        "step_size": tune.choice([3, 5, 8, 10]),
        "gamma": tune.uniform(0.2, 0.8),

        "patience": tune.choice([2, 3, 5, 7]),
        "factor": tune.uniform(0.2, 0.8),
    }

    analysis = tune.run(
        trainable,
        config=space,
        num_samples=NUM_SAMPLES,
        resources_per_trial={"cpu": CPUS_PER_TRIAL, "gpu": GPUS_PER_TRIAL},
        metric="map",
        mode="max",
        local_dir=PROJECT_DIR,
        name=RUN_NAME,
        keep_checkpoints_num=3,
        checkpoint_score_attr="map",
        resume="AUTO",
    )

    best = analysis.get_best_trial(metric="map", mode="max", scope="all")
    print("\nBest trial config:\n", json.dumps(best.config, indent=2))
    print("\nBest trial last results:\n", json.dumps(best.last_result, indent=2))
    print("\nBest trial checkpoint:\n", best.checkpoint)


if __name__ == "__main__":
    main()
``