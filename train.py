from __future__ import annotations

import argparse
import json
import math
import random
from functools import partial
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader

from mepva.augmentation import MEPVAA9Collate
from mepva.data import KvasirDataset, load_kvasir_pairs
from mepva.losses import dice_loss, soft_dice_loss, translate
from mepva.model import build_segformer_b0


def parse_args():
    parser = argparse.ArgumentParser(description="MEPVA A9 exact reproduction")
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output", default="runs/mepva_a9_reproduction_seed42")
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--max-train-batches", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", default="")
    return parser.parse_args()


def seed_main(seed):
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def seed_worker(worker_id, seed):
    worker_seed = seed + worker_id
    random.seed(worker_seed)
    np.random.seed(worker_seed % (2**32 - 1))
    torch.manual_seed(worker_seed)


def lr_factor(epoch, warmup_epochs=20, total_epochs=200, min_lr_ratio=0.005):
    if epoch < warmup_epochs:
        return (epoch + 1) / warmup_epochs
    progress = (epoch - warmup_epochs) / max(total_epochs - warmup_epochs, 1)
    cosine = 0.5 * (math.cos(progress * math.pi) + 1.0)
    return min_lr_ratio + (1.0 - min_lr_ratio) * cosine


def build_train_loader(train_pairs, args):
    generator = torch.Generator().manual_seed(args.seed)
    return DataLoader(
        KvasirDataset(train_pairs, training=True),
        batch_size=4,
        shuffle=True,
        num_workers=args.num_workers,
        collate_fn=MEPVAA9Collate(episodes=4, frames=8, image_size=224),
        drop_last=True,
        generator=generator,
        worker_init_fn=partial(seed_worker, seed=args.seed),
    )


def build_val_loader(val_pairs, args):
    # The historical code rebuilt this loader before every validation.
    return DataLoader(
        KvasirDataset(val_pairs, training=False),
        batch_size=16,
        shuffle=False,
        num_workers=args.num_workers,
    )


def train_one_epoch(model, loader, optimizer, device, max_batches):
    model.train()
    losses, segmentation_losses, tracking_losses = [], [], []
    valid_frames = valid_pairs = 0
    for batch_index, batch in enumerate(loader):
        if max_batches is not None and batch_index >= max_batches:
            break
        images = batch["images"].to(device, dtype=torch.float32)
        masks = batch["masks"].to(device, dtype=torch.float32)
        pair_valid = batch["pair_valid"].to(device)
        pair_dxdy = batch["pair_dxdy"].to(device, dtype=torch.float32)
        valid = batch["valid_mask"].to(device)
        batch_size, frames, channels, height, width = images.shape

        optimizer.zero_grad(set_to_none=True)
        probabilities = model(images.reshape(batch_size * frames, channels, height, width))
        if probabilities.shape[-2:] != (height, width):
            probabilities = F.interpolate(probabilities, (height, width), mode="bilinear", align_corners=False)
        probabilities = probabilities.reshape(batch_size, frames, 1, height, width)
        segmentation_loss = dice_loss(
            probabilities.reshape(batch_size * frames, 1, height, width)[valid.reshape(-1)],
            masks.reshape(batch_size * frames, 1, height, width)[valid.reshape(-1)],
        )

        tracking_terms = []
        for frame in range(1, frames):
            keep = pair_valid[:, frame] & valid[:, frame - 1] & valid[:, frame]
            if not keep.any():
                continue
            warped = translate(
                probabilities[:, frame - 1][keep],
                pair_dxdy[:, frame, 0][keep],
                pair_dxdy[:, frame, 1][keep],
            )
            tracking_terms.append(soft_dice_loss(warped, masks[:, frame][keep]))
            valid_pairs += int(keep.sum())
        tracking_loss = torch.stack(tracking_terms).mean()
        loss = segmentation_loss + 0.35 * tracking_loss
        loss.backward()
        optimizer.step()

        losses.append(float(loss.detach()))
        segmentation_losses.append(float(segmentation_loss.detach()))
        tracking_losses.append(float(tracking_loss.detach()))
        valid_frames += int(valid.sum())
    return {
        "train_loss": float(np.mean(losses)),
        "train_seg_loss": float(np.mean(segmentation_losses)),
        "train_track_loss": float(np.mean(tracking_losses)),
        "train_batches": len(losses),
        "train_valid_frames": valid_frames,
        "train_valid_pairs": valid_pairs,
    }


def _batch_metrics(prediction, target):
    intersection = float((prediction * target).sum())
    prediction_sum = float(prediction.sum())
    target_sum = float(target.sum())
    dice = 1.0 if prediction_sum == target_sum == 0 else 2.0 * intersection / (prediction_sum + target_sum)
    union = prediction_sum + target_sum - intersection
    iou = 1.0 if union == 0 else intersection / union
    recall = 1.0 if target_sum == 0 else intersection / target_sum
    return dice, iou, recall


def evaluate_mainline(model, loader, device, threshold=0.3):
    """Exact historical `Dice_Val_Metric`: flatten each batch, then average batches."""
    totals = {f"{kind}_{metric}": 0.0 for kind in ("clean", "blur") for metric in ("dice", "jaccard", "recall")}
    model.eval()
    with torch.no_grad():
        for blur, clean, target in loader:
            blur = blur.permute(0, 3, 1, 2).to(device, dtype=torch.float32) / 255.0
            clean = clean.permute(0, 3, 1, 2).to(device, dtype=torch.float32) / 255.0
            target = target.permute(0, 3, 1, 2).to(device, dtype=torch.float32) / 255.0
            for kind, images in (("blur", blur), ("clean", clean)):
                prediction = (model(images) >= threshold).float()
                dice, iou, recall = _batch_metrics(prediction, target)
                totals[f"{kind}_dice"] += dice
                totals[f"{kind}_jaccard"] += iou
                totals[f"{kind}_recall"] += recall
    return {name: value / len(loader) for name, value in totals.items()}


def main():
    args = parse_args()
    seed_main(args.seed)
    train_pairs, val_pairs = load_kvasir_pairs(args.data_root, args.seed)
    train_loader = build_train_loader(train_pairs, args)
    device = torch.device(args.device)
    model = build_segformer_b0(pretrained=True).to(device)
    optimizer = AdamW(model.parameters(), lr=1e-4, weight_decay=5e-7)
    scheduler = LambdaLR(optimizer, lr_lambda=lambda epoch: lr_factor(epoch, total_epochs=args.epochs))

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    config = {
        **vars(args),
        "model": "SMP SegFormer-B0 / mit_b0 ImageNet encoder / sigmoid",
        "image_size": 224,
        "source_batch_size": 4,
        "episodes_per_batch": 4,
        "frames": 8,
        "total_frame_budget": 32,
        "tracking_mode": "polypgen_calibrated",
        "ablation_mode": "mask_tracking",
        "lambda_track": 0.35,
        "optimizer": "AdamW(lr=1e-4, weight_decay=5e-7)",
        "scheduler": "20-epoch linear warmup + cosine to 5e-7",
        "threshold": 0.3,
    }
    (output / "config.json").write_text(json.dumps(config, indent=2))

    start_epoch, best_score = 0, -1.0
    if args.resume:
        checkpoint = torch.load(args.resume, map_location="cpu")
        model.load_state_dict(checkpoint["model"], strict=True)
        optimizer.load_state_dict(checkpoint["optimizer"])
        scheduler.load_state_dict(checkpoint["scheduler"])
        start_epoch, best_score = checkpoint["epoch"] + 1, checkpoint["best_score"]

    print(f"[RUN] MEPVA A9 device={device} epochs={args.epochs} train={len(train_pairs)} val={len(val_pairs)}", flush=True)
    print("[ALIGN] source_batch=4 episodes=4 frames=8 tracking=polypgen_calibrated lambda_track=0.35", flush=True)
    print(f"[MODEL] params={sum(parameter.numel() for parameter in model.parameters())}", flush=True)

    for epoch in range(start_epoch, args.epochs):
        training = train_one_epoch(model, train_loader, optimizer, device, args.max_train_batches)
        validation = evaluate_mainline(model, build_val_loader(val_pairs, args), device, threshold=0.3)
        score = 0.5 * (validation["clean_dice"] + validation["blur_dice"])
        record = {"epoch": epoch, **training, "lr": float(scheduler.get_last_lr()[0]), **validation, "weighted_score": score}
        with (output / "metrics.jsonl").open("a") as handle:
            handle.write(json.dumps(record) + "\n")
        torch.save(model.state_dict(), output / "latest.pt")
        if score > best_score:
            best_score = score
            torch.save(model.state_dict(), output / "best.pt")
            (output / "best_summary.json").write_text(json.dumps(record, indent=2))
            print(f"[BEST] epoch={epoch} weighted={score:.6f}", flush=True)
        torch.save(
            {
                "epoch": epoch,
                "best_score": best_score,
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
            },
            output / "resume.pt",
        )
        print("[EPOCH] " + json.dumps(record), flush=True)
        scheduler.step()
    print(f"[DONE] best_weighted={best_score:.6f}", flush=True)


if __name__ == "__main__":
    main()
