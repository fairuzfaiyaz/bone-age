"""See where a trained model goes wrong and where it looks.

python analyze.py --name r256              errors by age and sex; light enough to run during training
python analyze.py --name r256 --heatmaps   also draws Grad-CAM heatmaps; run it when the GPU is free
python analyze.py --name r512c --compare r512   compare two runs, and average their guesses
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BLUE, ORANGE, INK, MUTED = "#257de0", "#f47230", "#191919", "#666666"
MIN_IMAGES = 10     # an average over fewer X-rays than this says little, so it isn't drawn
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#cccccc",
                     "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK})


def errors_by_age(df, out):
    df = df.assign(sex=np.where(df.male == 1, "boys", "girls"), band=(df.boneage // 24).astype(int))
    table = (df.groupby(["band", "sex"])
               .agg(images=("id", "size"), mean_abs_error=("abs_error", "mean"), mean_error=("error", "mean"))
               .unstack("sex").reindex(range(df.band.max() + 1)))
    labels = [f"{2 * b}–{2 * b + 2}" for b in table.index]
    shown = table.copy()
    shown.index = pd.Index(labels, name="bone age, years")
    print("\nErrors in months, by true bone age (mean_error above 0 means the model guesses too old)")
    print(shown.round(1).to_string(na_rep="-"))
    flat = shown.copy()
    flat.columns = [f"{sex}_{what}" for what, sex in flat.columns]
    flat.round(2).to_csv(out / "errors_by_age.csv")

    fig, axes = plt.subplots(2, 1, figsize=(9, 7), sharex=True)
    x = np.arange(len(table))
    for ax, column, title in [(axes[0], "mean_abs_error", "Average size of the error"),
                              (axes[1], "mean_error", "Direction of the error: above 0, the model guesses too old")]:
        for sex, color, side in [("boys", BLUE, -1), ("girls", ORANGE, 1)]:
            values = table[(column, sex)].where(table[("images", sex)] >= MIN_IMAGES)
            ax.bar(x + side * 0.2, values, width=0.37, color=color, label=sex.capitalize())
        ax.set_title(title, loc="left", fontsize=11)
        ax.set_ylabel("Months")
        ax.grid(axis="y", color="#eeeeee")
        ax.set_axisbelow(True)
    axes[1].axhline(0, color=MUTED, linewidth=1)
    axes[0].legend(frameon=False, ncols=2, loc="lower right", bbox_to_anchor=(1, 1))
    axes[1].set_xticks(x, labels)
    axes[1].set_xlabel(f"True bone age (years). Groups with fewer than {MIN_IMAGES} X-rays are left out.")
    fig.tight_layout()
    fig.savefig(out / "errors_by_age.png", dpi=150)
    plt.close(fig)

    worst = df.nlargest(10, "abs_error")[["id", "sex", "boneage", "pred", "error"]]
    print("\nTen largest errors, in months")
    print(worst.round(1).to_string(index=False))


def bootstrap(diff):
    """95% interval for the average of paired differences: could it be down to which X-rays were held out?"""
    rng = np.random.default_rng(0)
    means = [rng.choice(diff, len(diff)).mean() for _ in range(5000)]
    low, high = np.percentile(means, [2.5, 97.5])
    verdict = ("includes 0, so this isn't clear evidence of a difference" if low <= 0 <= high
               else "doesn't include 0, so chance alone is an unlikely explanation")
    return f"{diff.mean():+.2f} months (95% interval {low:+.2f} to {high:+.2f}, which {verdict})"


def compare(df, name, other_name):
    other = pd.read_csv(Path("outputs") / other_name / "val_predictions.csv")
    both = df.merge(other[["id", "pred"]], on="id", suffixes=("", "_other"), validate="one_to_one")
    if len(both) != len(df) or len(both) != len(other):
        raise SystemExit("The two runs used different validation images, so they can't be compared.")
    first = both.abs_error.to_numpy()
    second = (both.pred_other - both.boneage).abs().to_numpy()
    average = ((both.pred + both.pred_other) / 2 - both.boneage).abs().to_numpy()
    boys = both.male.to_numpy() == 1
    rows = {name: first, other_name: second, "average of both": average}
    print("\nValidation mean absolute error, in months")
    print(pd.DataFrame({k: {"all": e.mean(), "boys": e[boys].mean(), "girls": e[~boys].mean()}
                        for k, e in rows.items()}).T.round(2).to_string())
    print("\nImprovement (above 0 is better). The intervals cover which X-rays were held out,")
    print("not the luck of a single training run.")
    print(f"{name} over {other_name}: {bootstrap(second - first)}")
    print(f"average of both over {name}: {bootstrap(first - average)}")


def grad_cam(model, x, male):
    """Grad-CAM on the last convolutional block.

    The model predicts a number, not a class, so evidence for an older and for a younger age both
    matter. The map shows the size of the influence in either direction, scaled to 0-1 per image.
    """
    import torch
    kept = {}

    def keep(_, __, output):
        output.retain_grad()
        kept["features"] = output

    hook = model.cnn.layer4.register_forward_hook(keep)
    try:
        model.zero_grad(set_to_none=True)
        pred = model(x, male)
        pred.sum().backward()
    finally:
        hook.remove()
    features = kept["features"]
    weights = features.grad.mean((2, 3), keepdim=True)
    cam = (weights * features).sum(1, keepdim=True).abs()
    cam = torch.nn.functional.interpolate(cam, x.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
    return (cam / cam.max().clamp_min(1e-12)).detach().cpu().numpy(), float(pred.item())


def heatmaps(df, out, data_dir, cpu):
    import torch
    from boneage import BoneAgeNet, build_cache

    device = torch.device("cuda" if torch.cuda.is_available() and not cpu else "cpu")
    ck = torch.load(out / "best.pt", map_location="cpu", weights_only=True)
    model = BoneAgeNet(pretrained=False, use_sex=ck.get("use_sex", True))
    model.load_state_dict(ck["model"])
    model.to(device).eval()

    split = pd.read_csv("outputs/split.csv")
    images = np.load(build_cache(split.id, data_dir, ck["size"], ck.get("contrast", False)), mmap_mode="r")
    row = dict(zip(split.id, range(len(split))))

    # Typical cases: in each quarter of the age range, the X-ray whose error is closest to the median
    quarter = pd.qcut(df.boneage.rank(method="first"), 4, labels=False)
    gap = (df.abs_error - df.abs_error.median()).abs()
    typical = df.loc[[gap[quarter == q].idxmin() for q in range(4)]]
    worst = df.nlargest(4, "abs_error")

    fig, axes = plt.subplots(4, 4, figsize=(12, 14), layout="constrained")
    for block, (name, cases) in enumerate([("Typical", typical), ("Largest errors", worst)]):
        for col, r in enumerate(cases.itertuples()):
            img = np.array(images[row[r.id]])
            x = torch.from_numpy(img)[None, None].to(device)
            cam, pred = grad_cam(model, x, torch.tensor([[float(r.male)]], device=device))
            pred = pred * ck["std"] + ck["mean"]
            overlay = np.zeros((*cam.shape, 4))
            overlay[..., :3] = matplotlib.colors.to_rgb(ORANGE)
            overlay[..., 3] = 0.75 * cam
            top, bottom = axes[2 * block, col], axes[2 * block + 1, col]
            top.imshow(img, cmap="gray", vmin=0, vmax=255)
            bottom.imshow(img, cmap="gray", vmin=0, vmax=255)
            bottom.imshow(overlay)
            sex = "boy" if r.male else "girl"
            top.set_title(f"{name}: {sex}, id {r.id}\ntrue {r.boneage:.0f}, predicted {pred:.0f} months", fontsize=10)
            top.axis("off")
            bottom.axis("off")
    fig.suptitle("Where the model looks: stronger orange means more influence on the predicted age", fontsize=13)
    fig.savefig(out / "heatmaps.png", dpi=130)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--name", required=True, help="the run to look at, in outputs/<name>")
    p.add_argument("--heatmaps", action="store_true")
    p.add_argument("--compare", metavar="NAME", help="another run to compare with")
    p.add_argument("--cpu", action="store_true", help="draw the heatmaps without the GPU")
    p.add_argument("--data", default="data", help="dataset folder")
    a = p.parse_args()

    out = Path("outputs") / a.name
    if not (out / "val_predictions.csv").exists():
        raise SystemExit(f"No finished epoch found in {out}. Check --name.")
    df = pd.read_csv(out / "val_predictions.csv")
    df["error"] = df.pred - df.boneage
    df["abs_error"] = df.error.abs()
    print(f"{a.name}: {len(df):,} validation images, mean absolute error {df.abs_error.mean():.2f} months")
    errors_by_age(df, out)
    if a.compare:
        compare(df, a.name, a.compare)
    if a.heatmaps:
        heatmaps(df, out, a.data, a.cpu)
    print(f"\nCharts saved in {out}")


if __name__ == "__main__":
    main()
