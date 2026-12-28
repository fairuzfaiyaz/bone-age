# Training log

## Hardware

- **GPU:** NVIDIA GTX 1650 with 4 GB of memory
- **PC:** Windows, 8 GB of memory
- **Software:** Python 3.13, PyTorch 2.14.1 with CUDA 12.6

## Runs

Six models were trained, each for 10 epochs. Each 512 px model starts from the weights of the 256 px model in the row above it.

| Run | Images | Knows the sex | Contrast evened out | Minutes per epoch | Hours | Best epoch | Error, months |
|---|---|---|---|---|---|---|---|
| `r256` | 256 px | yes | no | 3.5 to 3.9 | about 0.6 | 10 | 6.76 |
| **`r512`** (final) | 512 px | yes | no | about 14 | about 2.3 | 10 | **6.14** |
| `r256c` | 256 px | yes | yes | 3.5 to 3.8 | 0.6 | 9 | 6.73 |
| `r512c` | 512 px | yes | yes | 14.1 to 14.7 | 2.4 | 9 | 6.14 |
| `r256n` | 256 px | no | no | 3.5 to 3.8 | 0.6 | 10 | 8.77 |
| `r512n` | 512 px | no | no | 13.9 to 14.3 | 2.3 | 10 | 7.94 |

**In total, 60 epochs took about 9 hours.** Each epoch's time includes scoring the 1,425 validation X-rays. It leaves out the dataset download (9.3 GB, about 10 minutes) and preparing the resized images, which happens once per image size and contrast setting.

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

```powershell
.\.venv\Scripts\python train.py --name r256 --size 256 --epochs 10 --amp off
.\.venv\Scripts\python train.py --name r512 --size 512 --epochs 10 --amp off --init outputs/r256/best.pt

.\.venv\Scripts\python train.py --name r256c --size 256 --epochs 10 --amp off --contrast
.\.venv\Scripts\python train.py --name r512c --size 512 --epochs 10 --amp off --contrast --init outputs/r256c/best.pt

.\.venv\Scripts\python train.py --name r256n --size 256 --epochs 10 --amp off --no-sex
.\.venv\Scripts\python train.py --name r512n --size 512 --epochs 10 --amp off --no-sex --init outputs/r256n/best.pt
```
