# Training log

## Hardware

- **GPU:** NVIDIA GTX 1650 with 4 GB of memory
- **PC:** Windows, 8 GB of memory
- **Software:** Python 3.13, PyTorch 2.14.1 with CUDA 12.6

## Runs

Six models were trained, each for 10 epochs. Each 512 px model starts from the weights of the 256 px model in the row above it.

| Run | Images | Knows the sex | Contrast evened out | Minutes per epoch | Hours | Best epoch | Validation error | Outside test error |
|---|---|---|---|---|---|---|---|---|
| `r256` | 256 px | yes | no | 3.5 to 3.9 | 0.59 | 10 | 6.76 | 7.18 |
| **`r512`** (final) | 512 px | yes | no | 13.8 to 14.2 | 2.31 | 10 | **6.14** | **6.30** |
| `r256c` | 256 px | yes | yes | 3.5 to 3.8 | 0.59 | 9 | 6.73 | 7.07 |
| `r512c` | 512 px | yes | yes | 14.1 to 14.7 | 2.38 | 9 | 6.14 | 6.23 |
| `r256n` | 256 px | no | no | 3.5 to 3.8 | 0.58 | 10 | 8.77 | 9.25 |
| `r512n` | 512 px | no | no | 13.9 to 14.3 | 2.33 | 10 | 7.94 | 8.23 |

**In total, 60 epochs took 8.8 hours.** The final model took 2.9 of them: `r256`, then `r512`. Errors are in months. Each epoch's time includes scoring the 1,425 validation X-rays. It leaves out the dataset download (9.3 GB, about 10 minutes) and preparing the resized images, which happens once per image size and contrast setting.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/learning-curve-dark.svg">
  <img src="figures/learning-curve-light.svg" width="100%" alt="Training and validation error over 20 epochs. Validation error falls from 9.8 to 6.8 months at 256 px, then to 6.1 at 512 px.">
</picture>

The numbers behind this chart are in `outputs/<run>/history.csv`.

## Settings

These are the same in every run.

| Setting | Value | Why |
|---|---|---|
| Training X-rays | 11,186 | 1,425 more are held out |
| Loss | mean absolute error | the same thing the project measures |
| Optimizer | AdamW, weight decay 0.01 | |
| Learning rate | rises to 0.0001 over half an epoch, then falls along a cosine curve | |
| Images per weight update | 16 | at 512 px only 4 fit in memory, so 4 groups are added up |
| Batch normalization | keeps its ImageNet statistics | 4 images are too few for reliable ones |
| Precision | 32-bit | 16-bit gave invalid numbers on this GPU |
| Gradient clipping | 1.0 | |
| Rotation | up to 15° either way | |
| Shift | up to 5% of the image | |
| Brightness and contrast | multiplied by 0.8 to 1.2, then up to 20 gray levels added or removed | |
| Random seed | 42 | |

## Commands

The last command is the outside test.

```powershell
.\.venv\Scripts\python train.py --name r256 --size 256 --epochs 10 --amp off
.\.venv\Scripts\python train.py --name r512 --size 512 --epochs 10 --amp off --init outputs/r256/best.pt

.\.venv\Scripts\python train.py --name r256c --size 256 --epochs 10 --amp off --contrast
.\.venv\Scripts\python train.py --name r512c --size 512 --epochs 10 --amp off --contrast --init outputs/r256c/best.pt

.\.venv\Scripts\python train.py --name r256n --size 256 --epochs 10 --amp off --no-sex
.\.venv\Scripts\python train.py --name r512n --size 512 --epochs 10 --amp off --no-sex --init outputs/r256n/best.pt

.\.venv\Scripts\python evaluate.py --names r512 r512n r512c r256 r256n r256c
```
