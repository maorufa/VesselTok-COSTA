"""Step 4: train the VesselTok autoencoder on COSTA.

Minimal version of implicit_fn_attempt/im_training/train_val.py + train_utils.py.
Loss (paper Eq. 2): BCE(occupancy) + 0.001 * KL.
Optimizer: AdamW, lr 5e-5, linear warmup, then cosine decay to 1e-6.

Example:
    python train.py --epochs 300 --out runs/laptop_300
Resume after a stop:
    python train.py --epochs 300 --out runs/laptop_300 --resume
"""
import argparse
import csv
import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from vesseltok.data import COSTADataset, collate
from vesseltok.model import VesselTok


def get_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="DATASET_BASE/VesselTok_Data_Release/all_centerlines")
    p.add_argument("--splits", default="splits")
    p.add_argument("--out", default="runs/exp")
    p.add_argument("--epochs", type=int, default=300)
    p.add_argument("--batch", type=int, default=8)        # graphs per forward pass (memory)
    p.add_argument("--accum", type=int, default=4)        # batches per update: 8 x 4 = 32 (paper)
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--min-lr", type=float, default=1e-6)
    p.add_argument("--warmup", type=int, default=10)      # epochs (config: 320 of 10000 = 3%)
    p.add_argument("--kl-weight", type=float, default=1e-3)
    p.add_argument("--val-every", type=int, default=10)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


def get_device():
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def lr_at(epoch_float, args):
    """Linear warmup, then cosine decay from lr to min_lr."""
    if epoch_float < args.warmup:
        return args.lr * epoch_float / args.warmup
    progress = (epoch_float - args.warmup) / max(1, args.epochs - args.warmup)
    return args.min_lr + 0.5 * (args.lr - args.min_lr) * (1 + math.cos(math.pi * progress))


def train_one_epoch(model, loader, optimizer, epoch, args, device):
    model.train()
    totals = {"loss": 0.0, "bce": 0.0, "kl": 0.0}
    optimizer.zero_grad()
    for i, batch in enumerate(loader):
        lr = lr_at(epoch + i / len(loader), args)
        for g in optimizer.param_groups:
            g["lr"] = lr

        logits, kl = model(batch["points"].to(device), batch["padding_mask"].to(device),
                           batch["queries"].to(device))
        bce = F.binary_cross_entropy_with_logits(logits, batch["labels"].to(device))
        kl = kl.mean()
        loss = bce + args.kl_weight * kl
        (loss / args.accum).backward()            # gradients add up over `accum` batches

        last = (i + 1 == len(loader))
        if (i + 1) % args.accum == 0 or last:
            optimizer.step()
            optimizer.zero_grad()

        totals["loss"] += loss.item()
        totals["bce"] += bce.item()
        totals["kl"] += kl.item()
    return {k: v / len(loader) for k, v in totals.items()} | {"lr": lr}


@torch.no_grad()
def validate(model, loader, device):
    """BCE, accuracy and IoU of the 'inside' class at the val query points."""
    model.eval()
    torch.manual_seed(0)                              # same z sample every time -> comparable
    bce_sum, correct, total, inter, union = 0.0, 0, 0, 0, 0
    for batch in loader:
        labels = batch["labels"].to(device)
        logits, _ = model(batch["points"].to(device), batch["padding_mask"].to(device),
                          batch["queries"].to(device), random_start=False)
        bce_sum += F.binary_cross_entropy_with_logits(logits, labels, reduction="sum").item()
        pred = logits > 0                             # logit > 0  <=>  probability > 0.5
        gt = labels > 0.5
        correct += (pred == gt).sum().item()
        total += gt.numel()
        inter += (pred & gt).sum().item()
        union += (pred | gt).sum().item()
    return {"val_bce": bce_sum / total, "val_acc": correct / total, "val_iou": inter / max(union, 1)}


def main():
    args = get_args()
    device = get_device()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)

    print("loading data ...")
    train_ds = COSTADataset("train", args.data, args.splits)
    val_ds = COSTADataset("val", args.data, args.splits)
    train_loader = DataLoader(train_ds, batch_size=args.batch, shuffle=True, collate_fn=collate)
    val_loader = DataLoader(val_ds, batch_size=args.batch, shuffle=False, collate_fn=collate)
    print(f"device {device} | train {len(train_ds)} | val {len(val_ds)} | "
          f"effective batch {args.batch * args.accum}")

    model = VesselTok().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    print(f"parameters: {sum(p.numel() for p in model.parameters()):,}")

    start_epoch, best_iou = 0, -1.0
    if args.resume and (out / "last.pt").exists():
        ckpt = torch.load(out / "last.pt", map_location=device)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        start_epoch, best_iou = ckpt["epoch"] + 1, ckpt["best_iou"]
        print(f"resumed from epoch {ckpt['epoch']}")

    log_path = out / "log.csv"
    fields = ["epoch", "loss", "bce", "kl", "lr", "val_bce", "val_acc", "val_iou", "minutes"]
    if not log_path.exists():
        with open(log_path, "w", newline="") as f:
            csv.writer(f).writerow(fields)

    for epoch in range(start_epoch, args.epochs):
        t0 = time.time()
        row = {"epoch": epoch} | train_one_epoch(model, train_loader, optimizer, epoch, args, device)

        is_last = epoch + 1 == args.epochs
        if (epoch + 1) % args.val_every == 0 or is_last:
            row |= validate(model, val_loader, device)
            if row["val_iou"] > best_iou:
                best_iou = row["val_iou"]
                torch.save({"model": model.state_dict(), "epoch": epoch, "val_iou": best_iou},
                           out / "best.pt")
        row["minutes"] = (time.time() - t0) / 60

        torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                    "epoch": epoch, "best_iou": best_iou, "args": vars(args)}, out / "last.pt")
        with open(log_path, "a", newline="") as f:
            csv.writer(f).writerow([row.get(k, "") for k in fields])

        msg = (f"epoch {epoch + 1:4d}/{args.epochs}  loss {row['loss']:.4f}  bce {row['bce']:.4f}  "
               f"kl {row['kl']:.3f}  lr {row['lr']:.1e}  ({row['minutes']:.1f} min)")
        if "val_iou" in row:
            msg += f"  | val bce {row['val_bce']:.4f}  acc {row['val_acc']:.3f}  iou {row['val_iou']:.3f}"
        print(msg, flush=True)

    print(f"done. best val IoU {best_iou:.3f}  ->  {out / 'best.pt'}")


if __name__ == "__main__":
    main()