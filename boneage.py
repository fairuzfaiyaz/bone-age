"""Data loading and the model for bone age prediction."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch
import torchvision

IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def even_contrast(img):
    """Brighten faint X-rays: stretch the gray range, then even out local contrast."""
    content = img[img > 8]               # leaves out the black padding
    if content.size:
        low, high = np.percentile(content, [1, 99])
        img = np.clip((img.astype(np.float32) - low) / max(high - low, 1) * 255, 0, 255).astype(np.uint8)
    return cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(img)


def load_hand(source, size, contrast=False):
    """Read an X-ray from a path or from bytes, pad it to a square so the hand isn't squashed, then resize."""
    # np.fromfile + imdecode also works for Windows folders with non-English letters.
    data = np.frombuffer(source, np.uint8) if isinstance(source, bytes) else np.fromfile(source, np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError("Could not read this image" if isinstance(source, bytes) else f"Could not read image: {source}")
    h, w = img.shape
    s = max(h, w)
    pad = np.zeros((s, s), np.uint8)
    pad[(s - h) // 2:(s - h) // 2 + h, (s - w) // 2:(s - w) // 2 + w] = img
    img = cv2.resize(pad, (size, size), interpolation=cv2.INTER_AREA)
    return even_contrast(img) if contrast else img


def build_cache(ids, data_dir, size, contrast=False, cache_dir="cache"):
    """Resize every image once and store the result, so training doesn't decode full X-rays."""
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(exist_ok=True)
    name = f"hands_{size}_contrast" if contrast else f"hands_{size}"
    file, ids_file = cache_dir / f"{name}.npy", cache_dir / f"{name}_ids.npy"
    ids = np.asarray(ids)
    if file.exists() and ids_file.exists() and np.array_equal(np.load(ids_file), ids):
        return file

    paths = {int(p.stem): p for p in Path(data_dir).rglob("*.png")
             if "training" in p.parent.name and p.stem.isdigit()}
    missing = [i for i in ids if i not in paths]
    if missing:
        raise FileNotFoundError(f"{len(missing)} training images not found under '{data_dir}'. "
                                "Run the step 1 notebook first, or pass --data with the dataset folder.")

    ids_file.unlink(missing_ok=True)     # written last, so an interrupted build is redone
    out = np.lib.format.open_memmap(file, mode="w+", dtype=np.uint8, shape=(len(ids), size, size))

    def work(k):
        out[k] = load_hand(paths[ids[k]], size, contrast)

    with ThreadPoolExecutor(4) as pool:
        for n, _ in enumerate(pool.map(work, range(len(ids))), 1):
            if n % 1000 == 0 or n == len(ids):
                print(f"  prepared {n:,} of {len(ids):,} images at {size} px", flush=True)
    out.flush()
    del out
    np.save(ids_file, ids)
    return file


def augment(img, rng):
    """Small rotation, shift, and brightness/contrast change."""
    size = img.shape[0]
    m = cv2.getRotationMatrix2D((size / 2, size / 2), rng.uniform(-15, 15), 1.0)
    m[:, 2] += rng.uniform(-0.05, 0.05, 2) * size
    img = cv2.warpAffine(img, m, (size, size), flags=cv2.INTER_LINEAR)
    img = img.astype(np.float32) * rng.uniform(0.8, 1.2) + rng.uniform(-20, 20)
    return np.clip(img, 0, 255).astype(np.uint8)


class HandDataset(torch.utils.data.Dataset):
    def __init__(self, cache_file, rows, male, target, train):
        self.cache_file, self.rows, self.train = str(cache_file), np.asarray(rows), train
        self.male = np.asarray(male, np.float32)
        self.target = np.asarray(target, np.float32)
        self.images = None

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        if self.images is None:          # opened in each worker; pickling it would copy gigabytes
            self.images = np.load(self.cache_file, mmap_mode="r")
        img = np.array(self.images[self.rows[i]])
        if self.train:
            img = augment(img, np.random.default_rng(int(torch.randint(2**31, (1,)))))
        return torch.from_numpy(img)[None], torch.tensor([self.male[i]]), torch.tensor(self.target[i])


class BoneAgeNet(torch.nn.Module):
    """ResNet-50 image features combined with the child's sex."""

    def __init__(self, pretrained=True, use_sex=True):
        super().__init__()
        self.use_sex = use_sex
        self.cnn = torchvision.models.resnet50(weights="IMAGENET1K_V2" if pretrained else None)
        n = self.cnn.fc.in_features
        self.cnn.fc = torch.nn.Identity()
        self.sex = torch.nn.Linear(1, 32)
        self.head = torch.nn.Sequential(torch.nn.Linear(n + 32, 256), torch.nn.ReLU(), torch.nn.Linear(256, 1))
        self.register_buffer("mean", IMAGENET_MEAN, persistent=False)
        self.register_buffer("std", IMAGENET_STD, persistent=False)

    def train(self, mode=True):
        """Keep batch norm on its ImageNet statistics: a 4 GB GPU only fits tiny batches."""
        super().train(mode)
        for m in self.cnn.modules():
            if isinstance(m, torch.nn.BatchNorm2d):
                m.eval()
        return self

    def forward(self, x, male):
        """x: uint8 grayscale images, shape (batch, 1, height, width)."""
        x = (x.float() / 255 - self.mean) / self.std     # one gray channel becomes three
        if not self.use_sex:             # same network, but every child looks the same to it
            male = torch.full_like(male, 0.5)
        return self.head(torch.cat([self.cnn(x), torch.relu(self.sex(male))], 1)).squeeze(1)
