# Bone age from hand X-rays

A neural network that looks at an X-ray of a child's left hand and predicts bone age in months. Doctors compare bone age with a child's real age to spot growth disorders.

This is a research and portfolio project, not a medical device.

## Approach

- **Data:** the [RSNA Pediatric Bone Age dataset](https://www.kaggle.com/datasets/kmader/rsna-bone-age), with 12,611 labeled training X-rays. 1,425 of them are held out for validation, balanced by sex and age.
- **Images:** padded to a square before resizing, so the hand keeps its proportions.
- **Model:** ResNet-50 pretrained on ImageNet, with the child's sex as an extra input before the final layers.
- **Target:** normalized with the training mean and standard deviation, then converted back to months.
- **Augmentation:** small rotations, shifts, and brightness and contrast changes.
- **Hardware:** a 4 GB GTX 1650. Small batches are accumulated to 16 images per update, and batch normalization keeps its ImageNet statistics.

## Results

Mean absolute error on the validation set, in months. Lower is better.

| | All | Boys | Girls |
|---|---|---|---|
| Always the average | 33.5 | 35.9 | 30.8 |
| Average for the child's sex | 32.2 | 33.6 | 30.6 |
| ResNet-50 + sex, 256 px | 6.76 | 6.48 | 7.09 |
| **ResNet-50 + sex, 512 px** | **6.14** | **6.06** | **6.23** |
| Same, with contrast evened out | 6.14 | 6.08 | 6.22 |
| Same, without the sex input | 7.94 | 7.61 | 8.32 |

The best epoch is chosen on the same validation set, so these scores are slightly optimistic.

**The sex input matters most.** Hiding the child's sex from the same network, trained the same way, raises the error by 1.80 months. The 256 px models show the same effect: 6.76 with it and 8.77 without.

Some X-rays are very faint, so a second pair of models was trained the same way on images with evened-out contrast (`--contrast`). It made no difference to the average error, so the simpler model is kept.

Differences between models, on the same 1,425 validation X-rays, with 95% bootstrap intervals:

| Comparison | Improvement in months |
|---|---|
| 512 px with the sex input over without it | 1.80 (1.52 to 2.09) |
| 512 px over 256 px | 0.62 (0.43 to 0.82) |
| Plain 512 px over contrast evened out | 0.00 (-0.10 to 0.11) |
| Average of both 512 px models over the plain one | 0.06 (0.00 to 0.12) |

Two limits apply:

- The 512 px model starts from the 256 px model's weights, so it also had 10 more epochs of training. The gain can't be put down to image size alone.
- Each model was trained once. The intervals cover which X-rays were held out, not the luck of a single training run.

### What the model gets wrong

- **Younger boys look too old to it.** Boys with a true bone age of 2 to 10 years are guessed 4 to 7 months too old on average.
- **Teenage girls look too young.** Girls aged 12 to 14 are guessed 4 months too young on average.
- **It does best at 14 to 16 years,** with average errors of 3.7 months for boys and 3.8 for girls.
- **A few X-rays are far off.** The largest error is 45 months.

### Where it looks

In Grad-CAM heatmaps of eight validation X-rays, most of the influence falls on the knuckles and wrist, including the growth areas at the ends of the bones. Some also falls near the "L" marker in the image, which carries no information about age.

![Eight hand X-rays with orange heatmaps, mostly over the knuckles and wrist](docs/heatmaps.png)

*512 px model. Top: four typical cases. Bottom: the four largest errors. Stronger orange means more influence on the predicted age. X-rays from the RSNA Pediatric Bone Age Challenge dataset, credited below.*

## Run it

[SETUP.md](SETUP.md) covers everything from installing Python to training on Windows.

| File | What it does |
|---|---|
| `01-data-and-baseline.ipynb` | Downloads and checks the data, plots it, makes the split, scores the baseline |
| `boneage.py` | Image preparation, dataset and model |
| `train.py` | Training and evaluation |
| `analyze.py` | Errors by age and sex, and heatmaps of where the model looks |
| `evaluate.py` | Scores trained models on RSNA's separate validation set |
| `app.py` | Demo app that runs on your own PC: upload an X-ray, see the predicted bone age and a heatmap |

## Data credit and terms

The X-rays come from the RSNA Pediatric Bone Age Challenge. The full dataset isn't included here, only a few example images. You can download the images and annotations from [RSNA's challenge page](https://www.rsna.org/artificial-intelligence/ai-image-challenge/RSNA-Pediatric-Bone-Age-Challenge-2017).

> Halabi SS, Prevedello LM, Kalpathy-Cramer J, et al. The RSNA Pediatric Bone Age Machine Learning Challenge. *Radiology* 2018; 290(2):498-503.

[RSNA's terms](https://www.rsna.org/-/media/files/rsna/education/ai-resources-and-training/ai-image-challenge/rsna-2017-ai-challenge-terms-of-use-and-attribution_final.pdf?rev=5715628510254926bd674f01f78629d3&hash=59FCA62E83FE7C923DEABF61CB0F5A66) allow academic research, education and other non-commercial use, and forbid trying to identify or contact the patients. Anyone who shares the images again must include the link and citation above.
