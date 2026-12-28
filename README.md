![Bone age from hand X-rays: 6.30 months average error on 1,425 new X-rays, about 3 hours to train the final model](docs/figures/banner.svg)

Doctors X-ray a child's left hand to see how mature the bones are. That "bone age", compared with the child's real age, helps them spot growth disorders. This project trains a neural network to estimate it, and tests which choices matter.

- **Tested on new X-rays:** the average error is **6.30 months** on 1,425 X-rays the model had never seen. Always guessing the average bone age gives 34.0.
- **The child's sex matters:** hiding it from the same network raises the error by 1.93 months.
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

The final model was chosen on 1,425 validation X-rays, then tested on RSNA's separate set of 1,425. None of those were used in training or for choosing a model.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/model-errors-dark.svg">
  <img src="docs/figures/model-errors-light.svg" width="100%" alt="Average error in months on RSNA's separate X-rays: always guessing the average 34.0, 256 px with sex hidden 9.25, 512 px with sex hidden 8.23, 256 px 7.18, 512 px final model 6.30.">
</picture>

| Average error in months | Outside test | Boys | Girls | Validation |
|---|---|---|---|---|
| Always guess the average | 33.99 | 36.15 | 31.43 | 33.52 |
| 256 px, sex hidden | 9.25 | 8.98 | 9.57 | 8.77 |
| 512 px, sex hidden | 8.23 | 7.70 | 8.84 | 7.94 |
| 256 px | 7.18 | 6.68 | 7.78 | 6.76 |
| 256 px, contrast evened out | 7.07 | 6.51 | 7.73 | 6.73 |
| 512 px, contrast evened out | 6.23 | 5.76 | 6.78 | 6.14 |
| **512 px (final model)** | **6.30** | **5.85** | **6.83** | **6.14** |

The final model's 95% interval on the outside test is 6.00 to 6.60 months.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/predicted-vs-true-dark.svg">
  <img src="docs/figures/predicted-vs-true-light.svg" width="100%" alt="Predicted against true bone age. 59% of guesses are within 6 months, 86% within 1 year and 99% within 2 years.">
</picture>

**What made a difference,** in months of error removed, with 95% bootstrap intervals:

| Change | Outside test | Validation |
|---|---|---|
| Telling the 512 px model the child's sex | 1.93 (1.63 to 2.22) | 1.80 (1.52 to 2.09) |
| Going from 256 px to 512 px images | 0.88 (0.68 to 1.11) | 0.62 (0.43 to 0.82) |
| Evening out the contrast at 512 px | 0.07 (−0.03 to 0.18) | 0.00 (−0.11 to 0.10) |

Both sets agree: the child's sex matters most, larger images help, and evening out the contrast makes no clear difference. The 512 px model starts from the 256 px one, so it also had 10 more epochs of training. Its gain can't be put down to image size alone.

**For comparison,** a 2024 study measured [6.8 months](https://pmc.ncbi.nlm.nih.gov/articles/PMC11140516) for the 2017 challenge's winning model on this same set of X-rays. That model scored [4.2](https://pmc.ncbi.nlm.nih.gov/articles/PMC6358027) on the challenge's own 200 test images, where each true age combined six readings. This project hasn't been scored on those.

## Where it goes wrong

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/errors-by-age-dark.svg">
  <img src="docs/figures/errors-by-age-light.svg" width="100%" alt="Average signed error by age on RSNA's separate X-rays. Boys aged 2 to 4 are guessed 9 months too old. Girls aged 12 to 14 are guessed 6 months too young.">
</picture>

- **Two weak spots showed up in both sets of X-rays.** Boys aged 2 to 6 are guessed too old, by 5 to 9 months here and 4 to 7 in validation. Girls aged 12 to 14 are guessed too young, by 6 months here and 4 in validation.
- **One didn't repeat.** In validation, boys aged 6 to 10 were also guessed about 5 months too old. Here the difference is 1 month or less.
- **It does well at 14 to 16 years,** with average errors of 4.0 months for boys and 4.8 for girls.
- **A few X-rays are far off.** The largest error is 46 months.

Groups with fewer than 10 X-rays are left out of the chart. Girls aged 16 to 18 number only 14, so that bar is uncertain.

## Where it looks

![Eight hand X-rays with orange heatmaps, mostly over the knuckles and wrist](docs/heatmaps.png)

*Top: four typical cases. Bottom: the four largest errors. Stronger orange means more influence on the predicted age. X-rays from the RSNA Pediatric Bone Age Challenge dataset, credited below.*

Most of the influence falls on the knuckles and wrist, including the growth areas at the ends of the bones. Some also falls near the "L" marker, which carries no information about age. Eight X-rays are clues, not proof.

## Training time

Everything ran on one home PC with an NVIDIA GTX 1650 (4 GB) and 8 GB of memory.

| Stage | Epochs | Minutes per epoch | Hours |
|---|---|---|---|
| 256 px images | 10 | 3.5 | 0.6 |
| 512 px images, starting from the 256 px model | 10 | 13.9 | 2.3 |
| **One finished model** | **20** | | **2.9** |
| **All six models** | **60** | | **8.8** |

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/learning-curve-dark.svg">
  <img src="docs/figures/learning-curve-light.svg" width="100%" alt="Training and validation error over 20 epochs. Validation error falls from 9.8 to 6.8 months at 256 px, then to 6.1 at 512 px.">
</picture>

[The training log](docs/training.md) lists every run, its settings and its time.

## Limits

- **Imperfect labels.** Each true bone age comes from one clinical report, and doctors differ.
- **One training run per model.** The intervals cover which X-rays were held out, not the luck of a single run.
- **One source.** The outside test uses new X-rays, but from the same challenge as the training ones. The model hasn't been tested on X-rays from other hospitals.
- **Possible repeat patients.** The files carry no patient identifiers, so the same child could appear in more than one set.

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
| `outputs/` | Scores, predictions and training history for every run |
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

## License

The code and documentation are under the [MIT License](LICENSE). It doesn't cover the X-ray images or the bone age labels, including those in `docs/heatmaps.png`, the notebook and `outputs/`. RSNA's terms above apply to them.
