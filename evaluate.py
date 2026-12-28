"""Score trained models on RSNA's separate validation set: 1,425 X-rays that played no part in this project.

python evaluate.py --names r512 r256       the first run is the main one, the others are compared with it

The first use downloads RSNA's file (1.1 GB) from the link on their challenge page:
https://www.rsna.org/artificial-intelligence/ai-image-challenge/RSNA-Pediatric-Bone-Age-Challenge-2017
"""
import argparse
import io
import time
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from analyze import bootstrap
from boneage import BoneAgeNet, load_hand

URL = "https://s3.amazonaws.com/east1.public.rsna.org/AI/2017/Bone+Age+Validation+Set.zip"
BYTES = 1_108_281_435


def download(file):
    if file.exists() and file.stat().st_size == BYTES:
        return
    file.parent.mkdir(parents=True, exist_ok=True)
    part = file.with_suffix(".part")
    print("Downloading RSNA's validation set, 1.1 GB")
    shown = -1

    def progress(blocks, block_size, _):
        nonlocal shown
        percent = min(100, blocks * block_size * 100 // BYTES)
        if percent // 10 > shown:
            shown = percent // 10
            print(f"  {percent}%", flush=True)

    urllib.request.urlretrieve(URL, part, progress)
    if part.stat().st_size != BYTES:
        raise SystemExit("The download is incomplete. Run the same command again.")
    part.replace(file)


def read_labels(z):
    name = next(n for n in z.namelist() if n.endswith("Validation Dataset.csv"))
    df = pd.read_csv(io.BytesIO(z.read(name)))
    df.columns = ["id", "male", "boneage"]
    df["male"] = df.male.astype(int)
    return df


def load_images(z, ids, size, contrast):
    """Read the X-rays straight from the zip files inside the zip file, prepared as in training."""
    row = {i: k for k, i in enumerate(ids)}
    out = np.zeros((len(ids), size, size), np.uint8)
    found = set()
    for inner in (n for n in z.namelist() if n.endswith(".zip")):
        with z.open(inner) as f, zipfile.ZipFile(f) as images, ThreadPoolExecutor(4) as pool:
            names = [n for n in images.namelist()
                     if n.endswith(".png") and Path(n).stem.isdigit() and int(Path(n).stem) in row]
            for k in range(0, len(names), 32):    # a few at a time, so the X-rays don't fill the memory
                chunk = [(int(Path(n).stem), images.read(n)) for n in names[k:k + 32]]
                for (i, _), img in zip(chunk, pool.map(lambda c: load_hand(c[1], size, contrast), chunk)):
                    out[row[i]] = img
                    found.add(i)
    if len(found) != len(ids):
        raise SystemExit(f"{len(ids) - len(found)} X-rays are missing from the downloaded file.")
    return out


@torch.no_grad()
def predict(run, images, male, device):
    model = BoneAgeNet(pretrained=False, use_sex=run.get("use_sex", True))
    model.load_state_dict(run["model"])
    model.to(device).eval()
    out = []
    for k in range(0, len(images), 4):
        x = torch.from_numpy(images[k:k + 4])[:, None].to(device)
        m = torch.tensor(male[k:k + 4], dtype=torch.float32, device=device)[:, None]
        out.append(model(x, m).cpu())
    return torch.cat(out).numpy() * run["std"] + run["mean"]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--names", nargs="+", default=["r512"], help="runs to score, in outputs/<name>")
    p.add_argument("--file", default="data/rsna-validation-set.zip", help="where to keep RSNA's file")
    p.add_argument("--cpu", action="store_true")
    a = p.parse_args()

    missing = [n for n in a.names if not (Path("outputs") / n / "best.pt").exists()]
    if missing:
        raise SystemExit(f"No trained model in outputs for: {', '.join(missing)}. Check --names.")
    device = torch.device("cuda" if torch.cuda.is_available() and not a.cpu else "cpu")
    download(Path(a.file))

    with zipfile.ZipFile(a.file) as z:
        df = read_labels(z)
        used = set(pd.read_csv("outputs/split.csv").id)
        if used & set(df.id):
            raise SystemExit("Some of these X-rays were used in this project, so this isn't an outside test.")
        print(f"{len(df):,} X-rays, none of them used in training or for choosing a model")

        truth, boys = df.boneage.to_numpy(), df.male.to_numpy() == 1
        errors, loaded = {}, (None, None)
        for name in a.names:
            t0 = time.time()
            run = torch.load(Path("outputs") / name / "best.pt", map_location="cpu", weights_only=True)
            look = (run["size"], run.get("contrast", False))
            if loaded[0] != look:                 # runs that see the same images share them
                loaded = (look, load_images(z, df.id, *look))
            pred = predict(run, loaded[1], df.male.to_numpy(), device)
            if not np.isfinite(pred).all():
                raise SystemExit(f"{name} gave predictions that aren't numbers.")
            df.assign(pred=pred).to_csv(Path("outputs") / name / "test_predictions.csv", index=False)
            errors.setdefault("always the average", np.abs(run["mean"] - truth))
            errors[name] = np.abs(pred - truth)
            print(f"  scored {name} in {time.time() - t0:.0f} s", flush=True)

    table = pd.DataFrame({k: {"all": e.mean(), "boys": e[boys].mean(), "girls": e[~boys].mean()}
                          for k, e in errors.items()}).T
    table.round(3).to_csv("outputs/test_results.csv", index_label="model")
    print("\nMean absolute error on RSNA's validation set, in months")
    print(table.round(2).to_string())

    main_run = a.names[0]
    rng = np.random.default_rng(0)
    e = errors[main_run]
    low, high = np.percentile([rng.choice(e, len(e)).mean() for _ in range(5000)], [2.5, 97.5])
    print(f"\n{main_run}: {e.mean():.2f} months, 95% interval {low:.2f} to {high:.2f}")
    if len(a.names) > 1:
        print("Improvement of the main run over the others (above 0 is better)")
        for other in a.names[1:]:
            print(f"  over {other}: {bootstrap(errors[other] - e)}")


if __name__ == "__main__":
    main()
