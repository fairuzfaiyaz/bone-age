"""Demo: upload a hand X-ray and see the predicted bone age and where the model looked.

python app.py --name r512         add --cpu while a model is training
It opens in your browser but runs only on this PC; nothing is uploaded anywhere.
"""
import argparse
import os
from pathlib import Path

os.environ["GRADIO_ANALYTICS_ENABLED"] = "False"      # set before gradio loads
os.environ["HF_HUB_OFFLINE"] = "1"

import gradio as gr
import numpy as np
import pandas as pd
import torch

from analyze import ORANGE, grad_cam
from boneage import BoneAgeNet, load_hand


def age_text(months):
    months = max(0, round(months))
    years, rest = divmod(months, 12)
    return f"{years} years {rest} months"


class Predictor:
    def __init__(self, run, cpu=False):
        ck = torch.load(run / "best.pt", map_location="cpu", weights_only=True)
        self.size, self.contrast = ck["size"], ck.get("contrast", False)
        self.mean, self.std = ck["mean"], ck["std"]
        self.device = torch.device("cuda" if torch.cuda.is_available() and not cpu else "cpu")
        self.model = BoneAgeNet(pretrained=False, use_sex=ck.get("use_sex", True))
        self.model.load_state_dict(ck["model"])
        self.model.to(self.device).eval()
        self.val = pd.read_csv(run / "val_predictions.csv")

    def usual_error(self, months, male):
        """Error that 8 in 10 of the 100 most similar validation predictions stayed within."""
        same = self.val[self.val.male == male]
        near = same.loc[(same.pred - months).abs().nsmallest(100).index]
        return float((near.pred - near.boneage).abs().quantile(0.8))

    def __call__(self, path, male):
        img = load_hand(path, self.size, self.contrast)
        x = torch.from_numpy(img)[None, None].to(self.device)
        cam, pred = grad_cam(self.model, x, torch.tensor([[male]], device=self.device))
        months = pred * self.std + self.mean
        alpha = 0.75 * cam[..., None]
        color = np.array([int(ORANGE[i:i + 2], 16) for i in (1, 3, 5)])
        overlay = (img[..., None] * (1 - alpha) + color * alpha).astype(np.uint8)
        return months, self.usual_error(months, male), overlay


def build(predictor):
    def run(path, sex, years, months):
        if not path:
            raise gr.Error("Add an X-ray image first.")
        if not sex:
            raise gr.Error("Choose boy or girl. The model needs it.")
        try:
            bone_age, spread, overlay = predictor(path, 1.0 if sex == "Boy" else 0.0)
        except ValueError:
            raise gr.Error("This file couldn't be read. Use a PNG or JPEG image.")
        text = (f"## {age_text(bone_age)}\n"
                f"Predicted bone age: **{bone_age:.0f} months**\n\n"
                f"On similar validation X-rays, 8 in 10 predictions were within **{spread:.0f} months** of the true value.")
        if years is not None or months is not None:
            real = 12 * (years or 0) + (months or 0)
            gap = round(bone_age - real)
            side = "the same as" if gap == 0 else f"{abs(gap)} months {'ahead of' if gap > 0 else 'behind'}"
            text += f"\n\nThe predicted bone age is **{side}** the real age of {age_text(real)}."
            if gap and abs(gap) <= spread:
                text += " That gap is within the model's usual error, so it may mean nothing."
        return text, overlay

    with gr.Blocks(title="Bone age from a hand X-ray", analytics_enabled=False, delete_cache=(600, 600)) as demo:
        gr.Markdown("# Bone age from a hand X-ray\n"
                    "Upload an X-ray of a child's **left hand**, with the fingers pointing up. "
                    "This is a research demo, not a medical device. Don't use it to make decisions about a child's health.")
        with gr.Row():
            with gr.Column():
                image = gr.Image(type="filepath", format="png", image_mode="L", sources=["upload"],
                                 height=480, label="Hand X-ray")
                sex = gr.Radio(["Boy", "Girl"], label="Sex")
                with gr.Row():
                    years = gr.Number(None, label="Real age: years (optional)", minimum=0, maximum=20, precision=0)
                    months = gr.Number(None, label="Months (optional)", minimum=0, maximum=240, precision=0)
                button = gr.Button("Predict bone age", variant="primary")
            with gr.Column():
                result = gr.Markdown()
                heatmap = gr.Image(label="Where the model looked: stronger orange means more influence",
                                   interactive=False, format="png", height=480,
                                   buttons=["fullscreen", "download"])     # no share button: it would upload the X-ray
        button.click(run, [image, sex, years, months], [result, heatmap], api_name="predict")
    return demo


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--name", default="r512", help="the trained run to use, in outputs/<name>")
    p.add_argument("--cpu", action="store_true", help="leave the GPU free, for example during training")
    p.add_argument("--no-browser", action="store_true")
    a = p.parse_args()
    run = Path("outputs") / a.name
    if not (run / "best.pt").exists():
        raise SystemExit(f"No trained model found in {run}. Check --name.")
    # 127.0.0.1 and share=False keep the app on this PC
    build(Predictor(run, a.cpu)).launch(server_name="127.0.0.1", share=False, inbrowser=not a.no_browser,
                                          run_history=False, footer_links=[])


if __name__ == "__main__":
    main()
