"""Train the bone age model. Made to fit a 4 GB GPU such as the GTX 1650.

python train.py --name r256 --size 256 --epochs 10
python train.py --name r512 --size 512 --epochs 10 --init outputs/r256/best.pt
Add --resume to carry on after an interruption.
"""
import argparse
import contextlib
import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from boneage import BoneAgeNet, HandDataset, build_cache


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--name", required=True, help="results go to outputs/<name>")
    p.add_argument("--size", type=int, default=256, help="image size in pixels")
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--batch", type=int, default=0, help="images on the GPU at once; 0 finds what fits")
    p.add_argument("--effective-batch", type=int, default=16, help="images per weight update")
    p.add_argument("--amp", choices=["auto", "on", "off"], default="auto",
                   help="16-bit precision; auto turns it off on GTX 16 cards, which can give NaN, and tests it on others")
    p.add_argument("--contrast", action="store_true", help="even out the contrast of faint X-rays")
    p.add_argument("--no-sex", action="store_true", help="hide the child's sex, to measure how much it helps")
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--data", default="data", help="dataset folder")
    p.add_argument("--init", help="start from the weights of an earlier run")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--limit", type=int, default=0, help="use only this many images, for a quick test")
    p.add_argument("--no-pretrained", action="store_true")
    p.add_argument("--allow-cpu", action="store_true")
    return p.parse_args()


def autocast(device, amp):
    return torch.autocast(device.type, dtype=torch.float16) if amp else contextlib.nullcontext()


def fake_batch(n, size, device):
    g = torch.Generator().manual_seed(0)
    x = torch.randint(0, 256, (n, 1, size, size), dtype=torch.uint8, generator=g)
    return x.to(device), torch.ones(n, 1, device=device), torch.zeros(n, device=device)


def amp_works(model, size, device):
    """Compare 16-bit with 32-bit output and check that the gradients are usable."""
    x, male, y = fake_batch(2, size, device)
    model.eval()
    with torch.no_grad():
        full = model(x, male)
    with autocast(device, True):
        half = model(x, male)
        loss = (half.float() - y).abs().mean()
    (loss * 128).backward()
    grads_ok = all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
    model.zero_grad(set_to_none=True)
    return bool(torch.isfinite(half).all() and (half - full).abs().max() < 0.1 and grads_ok)


def find_batch(model, size, device, amp, largest):
    """Largest power-of-two batch that survives a training pass."""
    n = largest
    reserve = torch.empty(300 * 2**20, dtype=torch.uint8, device=device)    # room the optimizer needs later
    while n >= 1:
        try:
            model.train()
            x, male, y = fake_batch(n, size, device)
            with autocast(device, amp):
                loss = (model(x, male).float() - y).abs().mean()
            loss.backward()
            del reserve
            return n
        except torch.OutOfMemoryError:
            n //= 2
        finally:
            model.zero_grad(set_to_none=True)
            x = male = y = loss = None
            torch.cuda.empty_cache()
    raise SystemExit("Not even one image fits in GPU memory. Close other programs or use a smaller --size.")


@torch.no_grad()
def predict(model, loader, device, amp):
    model.eval()
    out = []
    for x, male, _ in loader:
        with autocast(device, amp):
            out.append(model(x.to(device), male.to(device)).float().cpu())
    return torch.cat(out).numpy()


def score(pred, val):
    err = np.abs(pred - val.boneage.to_numpy())
    boys = val.male.to_numpy() == 1
    return {"all": float(err.mean()), "boys": float(err[boys].mean()), "girls": float(err[~boys].mean())}


def main():
    a = parse_args()
    if not torch.cuda.is_available() and not a.allow_cpu:
        raise SystemExit("PyTorch can't see an NVIDIA GPU. See step 5 in SETUP.md.")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(42)
    out = Path("outputs") / a.name
    out.mkdir(parents=True, exist_ok=True)
    if (out / "last.pt").exists() and not a.resume:
        raise SystemExit(f"{out} already holds a run. Add --resume to continue it, or choose another --name.")

    # Split and target scale from the step 1 notebook
    df = pd.read_csv("outputs/split.csv")
    stats = json.loads(Path("outputs/target_stats.json").read_text())
    mean, std = stats["mean"], stats["std"]
    cache = build_cache(df.id, a.data, a.size, a.contrast)
    df["row"] = np.arange(len(df))
    if a.limit:
        df = df.sample(min(a.limit, len(df)), random_state=0)
    train, val = df[df.split == "train"], df[df.split == "val"]
    make = lambda d, is_train: HandDataset(cache, d.row, d.male, (d.boneage - mean) / std, is_train)
    baseline = score(np.full(len(val), mean), val)

    model = BoneAgeNet(pretrained=not (a.no_pretrained or a.init or a.resume), use_sex=not a.no_sex).to(device)
    if a.init and not a.resume:
        ck = torch.load(a.init, map_location=device, weights_only=True)
        if ck.get("use_sex", True) == a.no_sex:
            raise SystemExit("--init needs a run with the same --no-sex setting, or the comparison isn't fair.")
        model.load_state_dict(ck["model"])

    if device.type == "cuda":
        # Without a cap, Windows quietly spills into system memory and training crawls.
        torch.cuda.set_per_process_memory_fraction(0.9)
        torch.backends.cudnn.benchmark = True
        gpu = torch.cuda.get_device_name()
        print(f"GPU: {gpu}, "
              f"{torch.cuda.get_device_properties(0).total_memory / 2**30:.1f} GB")
        amp = a.amp == "on" or (a.amp == "auto" and "GTX 16" not in gpu and amp_works(model, a.size, device))
        batch = a.batch or find_batch(model, a.size, device, amp, a.effective_batch)
    else:
        amp, batch = False, a.batch or 4
    accum = max(1, round(a.effective_batch / batch))
    print(f"{len(train):,} training and {len(val):,} validation images at {a.size} px")
    print(f"batch {batch} x {accum} steps per update, 16-bit precision {'on' if amp else 'off'}")

    kw = dict(num_workers=a.workers, persistent_workers=a.workers > 0, pin_memory=device.type == "cuda")
    train_loader = torch.utils.data.DataLoader(make(train, True), batch, shuffle=True, drop_last=True, **kw)
    val_loader = torch.utils.data.DataLoader(make(val, False), batch, **kw)

    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-2)
    updates = math.ceil(len(train_loader) / accum)
    total, warmup = a.epochs * updates, max(1, updates // 2)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(
        (s + 1) / warmup, 0.5 * (1 + math.cos(math.pi * min(1, s / total)))))
    scaler = torch.amp.GradScaler(device.type, enabled=amp)

    start, best, history = 0, float("inf"), []
    if a.resume:
        ck = torch.load(out / "last.pt", map_location=device, weights_only=True)
        if (ck["size"], ck["epochs"]) != (a.size, a.epochs):
            raise SystemExit(f"This run used --size {ck['size']} --epochs {ck['epochs']}. Use the same values.")
        if ck.get("contrast", False) != a.contrast:
            raise SystemExit(f"This run was started {'without' if a.contrast else 'with'} --contrast. Do the same now.")
        if ck.get("use_sex", True) == a.no_sex:
            raise SystemExit(f"This run was started {'without' if a.no_sex else 'with'} --no-sex. Do the same now.")
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        if amp and ck["scaler"]:
            scaler.load_state_dict(ck["scaler"])
        start, best, history = ck["epoch"], ck["best"], ck["history"]
        print(f"resuming after epoch {start}")

    for epoch in range(start, a.epochs):
        t0, losses = time.time(), []
        model.train()
        for step, (x, male, y) in enumerate(train_loader, 1):
            x, male, y = x.to(device), male.to(device), y.to(device)
            with autocast(device, amp):
                pred = model(x, male)
            loss = (pred.float() - y).abs().mean()
            if not torch.isfinite(loss):
                raise SystemExit("The loss became NaN. "
                                 + ("Run again with --amp off." if amp else "Try a lower --lr."))
            # The last group of an epoch can be shorter than the others
            group = accum if step <= len(train_loader) // accum * accum else len(train_loader) % accum
            scaler.scale(loss / group).backward()
            losses.append(loss.item())
            if step % accum == 0 or step == len(train_loader):
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)
                sched.step()
            if step % 200 == 0:
                left = (time.time() - t0) / step * (len(train_loader) - step) / 60
                print(f"  step {step}/{len(train_loader)}  error {np.mean(losses[-200:]) * std:.1f} months"
                      f"  about {left:.0f} min left in this epoch", flush=True)

        pred = predict(model, val_loader, device, amp) * std + mean
        if not np.isfinite(pred).all():
            raise SystemExit("Validation predictions contain NaN. Run again with --amp off.")
        mae = score(pred, val)
        minutes = (time.time() - t0) / 60
        history.append({"epoch": epoch + 1, "train": float(np.mean(losses) * std), "minutes": minutes, **mae})
        print(f"epoch {epoch + 1}/{a.epochs}  train {history[-1]['train']:.1f}  val {mae['all']:.2f} months "
              f"(boys {mae['boys']:.2f}, girls {mae['girls']:.2f})  {minutes:.1f} min", flush=True)

        info = {"model": model.state_dict(), "size": a.size, "contrast": a.contrast,
                "use_sex": not a.no_sex,
                "mean": mean, "std": std}
        if mae["all"] < best:
            best = mae["all"]
            torch.save(info, out / "best.pt")
            val[["id", "boneage", "male"]].assign(pred=pred).to_csv(out / "val_predictions.csv", index=False)
        tmp = out / "last.tmp"           # write then rename, so a crash can't ruin the checkpoint
        torch.save({**info, "opt": opt.state_dict(), "sched": sched.state_dict(), "scaler": scaler.state_dict(),
                    "epoch": epoch + 1, "epochs": a.epochs, "best": best, "history": history}, tmp)
        tmp.replace(out / "last.pt")
        pd.DataFrame(history).to_csv(out / "history.csv", index=False)

    if history:
        top = min(history, key=lambda h: h["all"])
        table = pd.DataFrame({"always the average": baseline,
                              f"model (epoch {top['epoch']})": {k: top[k] for k in ("all", "boys", "girls")}}).T
        print("\nValidation mean absolute error, in months")
        print(table.round(2).to_string())


if __name__ == "__main__":     # needed on Windows, where data workers import this file again
    main()
