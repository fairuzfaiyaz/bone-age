![Bone age from hand X-rays: 6.14 months average error on 1,425 held-out X-rays, about 3 hours to train the final model](docs/figures/banner.svg)

Doctors X-ray a child's left hand to see how mature the bones are. That "bone age", compared with the child's real age, helps them spot growth disorders. This project trains a neural network to estimate it, and tests which choices matter.

- **Accurate:** the average error is **6.14 months**. Always guessing the average bone age gives 33.5.
- **The child's sex matters:** hiding it from the same network raises the error by 1.80 months.
- **Small enough for a home PC:** all six models trained in about 9 hours on a 4 GB GTX 1650.

This is a research and portfolio project, not a medical device.

[Results](#results) · [Where it goes wrong](#where-it-goes-wrong) · [Where it looks](#where-it-looks) · [Training time](#training-time) · [Run it](#run-it) · [Full report](docs/report.md)

## How it works

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/pipeline-dark.svg">
  <img src="docs/figures/pipeline-light.svg" width="100%" alt="The X-ray is padded to a square, resized to 512 by 512 pixels, read by a ResNet-50, joined with the child's sex, and turned into a bone age in months by two layers.">
</picture>

The model learns a normalized bone age: the age minus the training average (127.31 months), divided by the standard deviation (41.19). Its answers are converted back to months. During training, each X-ray is slightly rotated, shifted, brightened or darkened, so the model never sees exactly the same picture twice.

## Results

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/model-errors-dark.svg">
  <img src="docs/figures/model-errors-light.svg" width="100%" alt="Average error in months: always guessing the average 33.5, 256 px with sex hidden 8.77, 512 px with sex hidden 7.94, 256 px 6.76, 512 px final model 6.14.">
</picture>

| Average error in months | All | Boys | Girls |
|---|---|---|---|
| Always guess the average | 33.5 | 35.9 | 30.8 |
| Guess the average for the child's sex | 32.2 | 33.6 | 30.6 |
| 256 px, sex hidden | 8.77 | 8.65 | 8.92 |
| 512 px, sex hidden | 7.94 | 7.61 | 8.32 |
| 256 px | 6.76 | 6.48 | 7.09 |
| 512 px, contrast evened out | 6.14 | 6.08 | 6.22 |
| **512 px (final model)** | **6.14** | **6.06** | **6.23** |

**What made a difference**, on the same 1,425 X-rays, with 95% bootstrap intervals:

| Change | Months of error removed |
|---|---|
| Telling the model the child's sex, at 512 px | 1.80 (1.52 to 2.09) |
| Going from 256 px to 512 px images | 0.62 (0.43 to 0.82) |
| Averaging both 512 px models that know the sex | 0.06 (0.00 to 0.12) |
| Evening out the contrast of faint X-rays | 0.00 (−0.11 to 0.10) |

The 512 px model starts from the 256 px one, so it also had 10 more epochs of training. Its gain can't be put down to image size alone.

## Where it goes wrong

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/errors-by-age-dark.svg">
  <img src="docs/figures/errors-by-age-light.svg" width="100%" alt="Average signed error by age. Boys aged 2 to 10 are guessed 4 to 7 months too old. Girls aged 12 to 14 are guessed 4 months too young.">
</picture>

- **Best at 14 to 16 years,** with average errors of 3.7 months for boys and 3.8 for girls.
- **Worst for boys of 8 to 10,** at 9.6 months.
- **A few X-rays are far off.** The largest error is 45 months.

Groups with fewer than 10 X-rays are left out of the chart. Girls aged 16 to 18 number only 11, so that bar is uncertain.

## Where it looks

![Eight hand X-rays with orange heatmaps, mostly over the knuckles and wrist](docs/heatmaps.png)

*Top: four typical cases. Bottom: the four largest errors. Stronger orange means more influence on the predicted age. X-rays from the RSNA Pediatric Bone Age Challenge dataset, credited below.*

Most of the influence falls on the knuckles and wrist, including the growth areas at the ends of the bones. Some also falls near the "L" marker, which carries no information about age. Eight X-rays are clues, not proof.

## Training time

Everything ran on one home PC with an NVIDIA GTX 1650 (4 GB) and 8 GB of memory.

| Stage | Epochs | Minutes per epoch | Hours |
|---|---|---|---|
| 256 px images | 10 | about 3.5 | about 0.6 |
| 512 px images, starting from the 256 px model | 10 | about 14 | about 2.3 |
| **One finished model** | **20** | | **about 3** |
| **All six models** | **60** | | **about 9** |

[The training log](docs/training.md) lists every run, its settings and its time.

## Limits

- **No independent test yet.** The best epoch was chosen on the same X-rays used for scoring, so 6.14 may be slightly optimistic.
- **Imperfect labels.** Each true bone age comes from one clinical report, and doctors differ.
- **One training run per model.** The intervals cover which X-rays were held out, not the luck of a single run.
- **Two hospitals.** The model hasn't been tested on X-rays from anywhere else.

The [model card](docs/model-card.md) says what the model is and isn't suitable for.

## Run it

[SETUP.md](SETUP.md) covers everything from installing Python to training on Windows. In short:

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
# install PyTorch and run the notebook first, see SETUP.md
.\.venv\Scripts\python train.py --name r256 --size 256 --epochs 10
.\.venv\Scripts\python train.py --name r512 --size 512 --epochs 10 --init outputs/r256/best.pt
.\.venv\Scripts\python app.py --name r512
```

The last command opens a demo app on your own PC: upload an X-ray, see the predicted bone age and a heatmap.

| File | What it does |
|---|---|
| `01-data-and-baseline.ipynb` | Downloads and checks the data, plots it, makes the split, scores the baseline |
| `boneage.py` | Image preparation, dataset and model |
| `train.py` | Training |
| `analyze.py` | Errors by age and sex, comparisons between models, and heatmaps |
| `evaluate.py` | Scores trained models on RSNA's separate validation set |
| `app.py` | The demo app |
| `docs/make_figures.py` | Draws the charts on this page from the result files |

| Document | What's in it |
|---|---|
| [Report](docs/report.md) | The whole study: data, method, results, limits |
| [Training log](docs/training.md) | Every run, its settings and its time |
| [Model card](docs/model-card.md) | What the model is for, and what it isn't |
| [Setup guide](SETUP.md) | How to run everything on Windows |

## Data credit and terms

The X-rays come from the RSNA Pediatric Bone Age Challenge. The full dataset isn't included here, only a few example images. You can download the images and annotations from [RSNA's challenge page](https://www.rsna.org/artificial-intelligence/ai-image-challenge/RSNA-Pediatric-Bone-Age-Challenge-2017).

> Halabi SS, Prevedello LM, Kalpathy-Cramer J, et al. The RSNA Pediatric Bone Age Machine Learning Challenge. *Radiology* 2018; 290(2):498-503.

[RSNA's terms](https://www.rsna.org/-/media/files/rsna/education/ai-resources-and-training/ai-image-challenge/rsna-2017-ai-challenge-terms-of-use-and-attribution_final.pdf?rev=5715628510254926bd674f01f78629d3&hash=59FCA62E83FE7C923DEABF61CB0F5A66) allow academic research, education and other non-commercial use, and forbid trying to identify or contact the patients. Anyone who shares the images again must include the link and citation above.
