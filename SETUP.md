# Set up your PC for the bone age project (Windows)

You need about 30 GB of free disk space: the dataset download is about 10 GB, and unzipping needs room for a second copy.

## 1. Make a project folder

Put all the project files in one folder, such as `C:\bone-age`. `SETUP.md` and `train.py` should sit directly inside it.

Avoid Desktop and Documents if OneDrive backs them up, or it will try to upload the whole dataset.

## 2. Install Python

Open PowerShell from the Start menu and run:

```powershell
winget install Python.Python.3.13
```

Close PowerShell and open it again, then check that this prints a 3.13 version:

```powershell
py -3.13 --version
```

If `winget` isn't available, install Python 3.13 from https://www.python.org/downloads/windows/ instead.

## 3. Install the packages

```powershell
cd C:\bone-age
py -3.13 -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
```

This keeps the project's packages in their own `.venv` folder, separate from the rest of your PC.

## 4. Run the notebook

```powershell
cd C:\bone-age
.\.venv\Scripts\python -m jupyter lab
```

JupyterLab opens in your browser. Open `01-data-and-baseline.ipynb` and choose **Run > Run All Cells**. The first run downloads the dataset. Keep the PowerShell window open while you work.

To come back later, only repeat this step.

## 5. Install PyTorch (before step 2)

```powershell
cd C:\bone-age
.\.venv\Scripts\python -m pip install torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cu126
.\.venv\Scripts\python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name())"
```

The second command should print `True` and your GPU's name. If it doesn't, update the NVIDIA driver from https://www.nvidia.com/drivers, restart, and try again.

## 6. Train the model (step 2)

Run the notebook first, because training uses the split it saves. Then start with a quick test of about 200 images:

```powershell
.\.venv\Scripts\python train.py --name test --size 256 --epochs 1 --limit 200
```

If that finishes, do the first real run at a small image size, then continue from it at full size:

```powershell
.\.venv\Scripts\python train.py --name r256 --size 256 --epochs 10
.\.venv\Scripts\python train.py --name r512 --size 512 --epochs 10 --init outputs/r256/best.pt
```

Each run prints the time left in the epoch, so you can see early how long it will take. Stop it with Ctrl+C whenever you need the PC. To continue from the last finished epoch, run the same command with `--resume` added.

Turn off sleep in Windows power settings during long runs, and close games and other programs that use the GPU. The resized images take up to 4 GB more disk space in a `cache` folder.

## 7. Look at the results

```powershell
.\.venv\Scripts\python analyze.py --name r256
.\.venv\Scripts\python analyze.py --name r256 --heatmaps
```

The first command shows which ages the model gets wrong, and can run while another model trains. The second also draws heatmaps of where the model looks. Run that one when the GPU is free. Both save their charts in `outputs/r256`.

## 8. Test on X-rays from outside the project

```powershell
.\.venv\Scripts\python evaluate.py --names r512 r256
```

This downloads RSNA's separate validation set (1.1 GB) the first time and scores the models on it. The first name is the main model, and the others are compared with it.

## 9. Open the demo app

```powershell
.\.venv\Scripts\python -m pip install -r requirements.txt
.\.venv\Scripts\python app.py --name r512
```

The app opens in your browser, but it runs only on your PC and nothing is uploaded. Add `--cpu` while a model is training. Press Ctrl+C in the terminal to stop it. To try it, pick any image from `data/datasets/kmader/rsna-bone-age/versions/2/boneage-training-dataset`. The validation X-rays are the ones marked `val` in `outputs/split.csv`; the others were used for training, so the app will look better on them than it really is.

## If something goes wrong

- **The download asks you to sign in or gives a 401 or 403 error.** Public datasets normally need no account. If it happens, download the zip from https://www.kaggle.com/datasets/kmader/rsna-bone-age in your browser, unzip it, and put that folder's path in `DATA_DIR` in the notebook's first code cell.
- **The last cell says `nvidia-smi` did not run.** Install the current driver from https://www.nvidia.com/drivers. Step 1 still works without it.
- **Training stops because the loss or predictions became NaN.** 16-bit precision can cause this. The script turns it off on GTX 16 cards and tests it on others, but if it still happens, delete that run's folder in `outputs` and run again with `--amp off`.
- **Training stops with "out of memory".** Add `--batch 2`, or `--batch 1` if needed.
- **`train.py` can't find the training images.** If you set `DATA_DIR` in the notebook, add `--data` with the same folder.
