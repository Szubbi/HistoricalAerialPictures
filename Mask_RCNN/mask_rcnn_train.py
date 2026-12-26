#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import os
import time
import random
import argparse
from collections import OrderedDict

import numpy as np
from PIL import Image, ImageFile

import torch
import torchvision
from torch.utils.data import Dataset, DataLoader
from torchvision.transforms import functional as F
from torchvision.models.detection import maskrcnn_resnet50_fpn
from torchvision.models.detection.mask_rcnn import MaskRCNN_ResNet50_FPN_Weights
from torchvision.models.detection.transform import GeneralizedRCNNTransform


# ------------------------------------------------------------
# Args
# ------------------------------------------------------------
def parse_args():
    p = argparse.ArgumentParser(description="Mask R-CNN training (BW)")
    p.add_argument("--data", required=True, type=str, help="Dataset root folder")
    p.add_argument("--project", required=True, type=str, help="Output/log folder")
    p.add_argument("--name", default="maskrcnn_run", type=str, help="Run name (printed)")
    p.add_argument("--learning-rate", required=True, type=float, dest="lr")
    p.add_argument("--momentum", required=True, type=float)
    p.add_argument("--weight-decay", required=True, type=float, dest="weight_decay")

    p.add_argument("--epochs", default=20, type=int)
    p.add_argument("--batch", default=32, type=int)
    p.add_argument("--img-size", default=640, type=int)
    p.add_argument("--num-workers", default=8, type=int)

    p.add_argument("--cache-items-train", default=20000, type=int, help="LRU cache size (train)")
    p.add_argument("--cache-items-val", default=5000, type=int, help="LRU cache size (val)")
    p.add_argument("--max-tries", default=50, type=int, help="How many indices to try to find a valid sample")
    p.add_argument("--seed", default=42, type=int)

    # If your labels folder name differs, you can override it.
    p.add_argument("--labels-dirname", default=None, type=str,
                   help="Override labels directory name (e.g. MaskRCNN_labels or maskrcnn_labels). "
                        "If not provided, script will try both.")
    return p.parse_args()


# ------------------------------------------------------------
# Helpers
# ------------------------------------------------------------
def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def resolve_labels_dir(dataset_root: str, split: str, override: str | None):
    """
    Your earlier code had both variants: MaskRCNN_labels and maskrcnn_labels.
    We try both to avoid a silly path mismatch.
    """
    if override:
        cand = os.path.join(dataset_root, override, split)
        if os.path.isdir(cand):
            return cand
        raise RuntimeError(f"labels-dirname was set to '{override}', but folder not found: {cand}")

    candidates = [
        os.path.join(dataset_root, "MaskRCNN_labels", split),
        os.path.join(dataset_root, "maskrcnn_labels", split),
        os.path.join(dataset_root, "maskrcnn_labels", split.lower()),
        os.path.join(dataset_root, "MaskRCNN_labels", split.lower()),
    ]
    for c in candidates:
        if os.path.isdir(c):
            return c
    raise RuntimeError(
        "Could not find labels folder. Tried: \n" + "\n".join(candidates)
    )


# ------------------------------------------------------------
# Dataset (partial cache, robust)
# ------------------------------------------------------------
ImageFile.LOAD_TRUNCATED_IMAGES = True


class CachedMaskRCNNDataset(Dataset):
    """
    - Does NOT pre-filter empty masks to avoid len(dataset)==0 issues.
    - Returns None for invalid samples (corrupt / empty / no valid boxes).
    - collate_fn drops None samples (same approach as your original training).  [1](https://learning.cloud.microsoft/detail/301e0361-118e-4bb4-9059-f319841c1908?context={%22subEntityId%22:{%22source%22:%22M365Search%22}})
    """

    def __init__(self, image_dir, mask_dir, img_size=640, max_cache_items=20000, max_tries=50):
        self.image_dir = image_dir
        self.mask_dir = mask_dir
        self.img_size = img_size
        self.max_cache_items = max_cache_items
        self.max_tries = max_tries

        self.files = sorted([f for f in os.listdir(image_dir) if f.lower().endswith(".png")])

        # quick pre-filter: keep only pairs that exist and are non-empty files
        kept = []
        skipped = []
        for fn in self.files:
            ip = os.path.join(self.image_dir, fn)
            mp = os.path.join(self.mask_dir, fn)
            if not os.path.exists(mp):
                skipped.append(("missing_mask", fn))
                continue
            try:
                if os.path.getsize(ip) < 16:
                    skipped.append(("bad_img_size", fn))
                    continue
                if os.path.getsize(mp) < 16:
                    skipped.append(("bad_mask_size", fn))
                    continue
                kept.append(fn)
            except OSError as e:
                skipped.append(("stat_error", fn, str(e)))
                continue

        self.files = kept
        self.skipped = skipped

        self.cache = OrderedDict()  # idx -> (img_tensor, target)

        print(f"[Dataset] images={image_dir}")
        print(f"[Dataset] masks ={mask_dir}")
        print(f"[Dataset] kept readable pairs: {len(self.files)} / {len(kept)+len(skipped)}")
        if self.skipped:
            print("[Dataset] first skipped examples:")
            for row in self.skipped[:10]:
                print("  -", row)

    def __len__(self):
        return len(self.files)

    def _safe_open_verify(self, path: str):
        try:
            with Image.open(path) as im:
                im.verify()
            return True
        except Exception:
            return False

    def _load_sample(self, idx):
        fn = self.files[idx]
        img_path = os.path.join(self.image_dir, fn)
        mask_path = os.path.join(self.mask_dir, fn)

        # verify structure to catch truncated/corrupt PNGs early
        if not self._safe_open_verify(img_path):
            return None
        if not self._safe_open_verify(mask_path):
            return None

        try:
            img = Image.open(img_path).convert("L")
            mask = Image.open(mask_path).convert("L")
        except Exception:
            return None

        if self.img_size is not None:
            img = img.resize((self.img_size, self.img_size), resample=Image.BILINEAR)
            mask = mask.resize((self.img_size, self.img_size), resample=Image.NEAREST)

        img_tensor = F.to_tensor(img)  # (1,H,W) float32 [0..1]
        mask_np = np.array(mask, dtype=np.int64)

        obj_ids = np.unique(mask_np)
        obj_ids = obj_ids[obj_ids != 0]
        if len(obj_ids) == 0:
            return None  # empty mask -> skip (robust behaviour)

        # instance masks (N,H,W)
        masks = mask_np == obj_ids[:, None, None]

        valid_boxes = []
        valid_masks = []
        for m in masks:
            pos = np.where(m)
            if pos[0].size == 0 or pos[1].size == 0:
                continue
            xmin, xmax = int(np.min(pos[1])), int(np.max(pos[1]))
            ymin, ymax = int(np.min(pos[0])), int(np.max(pos[0]))
            if xmax <= xmin or ymax <= ymin:
                continue
            valid_boxes.append([xmin, ymin, xmax, ymax])
            valid_masks.append(m)

        if len(valid_boxes) == 0:
            return None

        boxes = torch.as_tensor(valid_boxes, dtype=torch.float32)
        masks_tensor = torch.as_tensor(np.stack(valid_masks), dtype=torch.uint8)
        labels = torch.ones((len(valid_boxes),), dtype=torch.int64)

        # optional fields (harmless, sometimes useful)
        area = (boxes[:, 3] - boxes[:, 1]) * (boxes[:, 2] - boxes[:, 0])
        iscrowd = torch.zeros((len(valid_boxes),), dtype=torch.int64)

        target = {
            "boxes": boxes,
            "labels": labels,
            "masks": masks_tensor,
            "image_id": torch.tensor([idx]),
            "area": area,
            "iscrowd": iscrowd,
        }

        return img_tensor, target

    def __getitem__(self, idx):
        # cache hit
        if idx in self.cache:
            self.cache.move_to_end(idx)
            return self.cache[idx]

        if len(self.files) == 0:
            return None

        # Try multiple indices; return None if we fail (collate_fn will drop it)
        j = idx
        sample = None
        for _ in range(self.max_tries):
            sample = self._load_sample(j)
            if sample is not None:
                break
            # random jump helps when empty masks are clustered
            j = random.randrange(0, len(self.files))

        # Cache only valid samples
        if sample is not None:
            self.cache[idx] = sample
            if len(self.cache) > self.max_cache_items:
                self.cache.popitem(last=False)

        return sample


def collate_fn(batch):
    # Drop invalid samples (None) — same idea as your original training.  [1](https://learning.cloud.microsoft/detail/301e0361-118e-4bb4-9059-f319841c1908?context={%22subEntityId%22:{%22source%22:%22M365Search%22}})
    batch = [b for b in batch if b is not None and b[0] is not None]
    if len(batch) == 0:
        return None, None
    return tuple(zip(*batch))


# ------------------------------------------------------------
# Model
# ------------------------------------------------------------
def get_model(num_classes=2):
    model = maskrcnn_resnet50_fpn(Wweights=MaskRCNN_ResNet50_FPN_Weights.DEFAULT)
    model.backbone.body.conv1 = torch.nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)

    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = torchvision.models.detection.faster_rcnn.FastRCNNPredictor(in_features, num_classes)

    in_features_mask = model.roi_heads.mask_predictor.conv5_mask.in_channels
    hidden_layer = 256
    model.roi_heads.mask_predictor = torchvision.models.detection.mask_rcnn.MaskRCNNPredictor(
        in_features_mask, hidden_layer, num_classes)

    model.transform = GeneralizedRCNNTransform(
        min_size=640,
        max_size=640,
        image_mean=[0.5],
        image_std=[0.5]
    )

    return model


# ------------------------------------------------------------
# Train / Validate
# ------------------------------------------------------------
def train_one_epoch(model, optimizer, loader, device, epoch_idx, amp_enabled=True):
    model.train()

    use_cuda = (device.type == "cuda")
    amp_enabled = bool(amp_enabled and use_cuda)

    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)

    t0 = time.time()
    running = 0.0
    steps = 0

    for step, (images, targets) in enumerate(loader, start=1):
        if images is None or targets is None:
            continue

        images = [img.to(device, non_blocking=True) for img in images]
        targets = [{k: v.to(device, non_blocking=True) for k, v in t.items()} for t in targets]

        optimizer.zero_grad(set_to_none=True)

        with torch.amp.autocast(device_type="cuda", enabled=amp_enabled):
            loss_dict = model(images, targets)
            loss = sum(loss_dict.values())

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        running += float(loss.item())
        steps += 1

        if step % 20 == 0:
            parts = " ".join([f"{k}={v.item():.3f}" for k, v in loss_dict.items()])
            print(f"[epoch {epoch_idx:03d} | step {step:04d}] loss={loss.item():.4f} {parts}")

    dt = time.time() - t0
    mean_loss = running / max(1, steps)
    return mean_loss, dt


@torch.no_grad()
def validate_loss_only(model, loader, device, amp_enabled=True):
    # torchvision detection models compute losses only in train() mode
    model.train()

    use_cuda = (device.type == "cuda")
    amp_enabled = bool(amp_enabled and use_cuda)

    total = 0.0
    steps = 0
    for images, targets in loader:
        if images is None or targets is None:
            continue

        images = [img.to(device, non_blocking=True) for img in images]
        targets = [{k: v.to(device, non_blocking=True) for k, v in t.items()} for t in targets]

        with torch.amp.autocast(device_type="cuda", enabled=amp_enabled):
            loss_dict = model(images, targets)
            loss = sum(loss_dict.values())

        total += float(loss.item())
        steps += 1

    return total / max(1, steps)


def save_checkpoint(model, optimizer, epoch, out_path, lr, momentum, weight_decay):
    torch.save(
        {
            "epoch": epoch,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "lr": lr,
            "momentum": momentum,
            "weight_decay": weight_decay,
        },
        out_path,
    )


# ------------------------------------------------------------
# Main
# ------------------------------------------------------------
def main():
    args = parse_args()

    seed_everything(args.seed)
    torch.backends.cudnn.benchmark = True

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    dataset_root = args.data
    train_images = os.path.join(dataset_root, "images/train")
    val_images = os.path.join(dataset_root, "images/val")

    train_masks = resolve_labels_dir(dataset_root, "train", args.labels_dirname)
    val_masks = resolve_labels_dir(dataset_root, "val", args.labels_dirname)

    os.makedirs(args.project, exist_ok=True)

    print(f"=== {args.name} ===")
    print(f"device={device}")
    print(f"img_size={args.img_size} batch={args.batch} epochs={args.epochs} workers={args.num_workers}")
    print(f"lr={args.lr} momentum={args.momentum} weight_decay={args.weight_decay}")
    print(f"train_images={train_images}")
    print(f"train_masks ={train_masks}")
    print(f"val_images  ={val_images}")
    print(f"val_masks   ={val_masks}")

    train_ds = CachedMaskRCNNDataset(
        train_images, train_masks,
        img_size=args.img_size,
        max_cache_items=args.cache_items_train,
        max_tries=args.max_tries
    )
    val_ds = CachedMaskRCNNDataset(
        val_images, val_masks,
        img_size=args.img_size,
        max_cache_items=args.cache_items_val,
        max_tries=args.max_tries
    )

    if len(train_ds) == 0:
        raise RuntimeError("Training dataset has 0 readable (image,mask) pairs. Check paths / labels folder naming.")
    if len(val_ds) == 0:
        print("WARNING: Validation dataset has 0 readable pairs (will always report inf/skip).")

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(args.num_workers > 0),
        collate_fn=collate_fn,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(args.num_workers > 0),
        collate_fn=collate_fn,
    )

    model = get_model(num_classes=2).to(device)

    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.SGD(
        params,
        lr=args.lr,
        momentum=args.momentum,
        weight_decay=args.weight_decay,
        nesterov=True,
    )

    best_val = float("inf")
    for epoch in range(1, args.epochs + 1):
        tr_loss, tr_time = train_one_epoch(model, optimizer, train_loader, device, epoch, amp_enabled=True)
        val_loss = validate_loss_only(model, val_loader, device, amp_enabled=True)

        print(f"[epoch {epoch:03d}] train_loss={tr_loss:.4f} val_loss={val_loss:.4f} time={tr_time/60.0:.1f} min")

        ckpt_path = os.path.join(args.project, f"checkpoint_epoch_{epoch:03d}.pth")
        save_checkpoint(model, optimizer, epoch, ckpt_path, args.lr, args.momentum, args.weight_decay)

        if val_loss < best_val:
            best_val = val_loss
            best_path = os.path.join(args.project, "best.pth")
            save_checkpoint(model, optimizer, epoch, best_path, args.lr, args.momentum, args.weight_decay)
            print(f"  -> new best val_loss, saved: {best_path}")

    print("Done.")


if __name__ == "__main__":
    main()