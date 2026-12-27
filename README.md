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
| ResNet-50 + sex, 512 px | to come | to come | to come |

The best epoch is chosen on the same validation set, so these scores are slightly optimistic.

## Run it

[SETUP.md](SETUP.md) covers everything from installing Python to training on Windows.

| File | What it does |
|---|---|
| `01-data-and-baseline.ipynb` | Downloads and checks the data, plots it, makes the split, scores the baseline |
| `boneage.py` | Image preparation, dataset and model |
| `train.py` | Training and evaluation |
| `analyze.py` | Errors by age and sex, and heatmaps of where the model looks |

## Data terms

The dataset is not included here. RSNA allows [academic, educational and other non-commercial use](https://www.rsna.org/artificial-intelligence/ai-image-challenge/RSNA-Pediatric-Bone-Age-Challenge-2017) with attribution.
