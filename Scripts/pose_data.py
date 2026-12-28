
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

CANVAS = 640
INPUT = 384
HEATMAP = 96
SIGMA = 2.0

LANDMARKS = [
    "left_shoulder", "right_shoulder",
    "left_elbow", "right_elbow",
    "left_wrist", "right_wrist",
    "left_hip", "right_hip",
    "left_knee", "right_knee",
    "left_ankle", "right_ankle"
]

SWAP = torch.tensor([1, 0, 3, 2, 5, 4, 7, 6, 9, 8, 11, 10])
MEAN = torch.tensor([0.485, 0.456, 0.406])[:, None, None]
STD = torch.tensor([0.229, 0.224, 0.225])[:, None, None]

YY, XX = torch.meshgrid(
    torch.arange(HEATMAP, dtype=torch.float32),
    torch.arange(HEATMAP, dtype=torch.float32),
    indexing="ij"
)

def to_heatmap(xy):
    return (xy + 0.5) * HEATMAP / CANVAS - 0.5

def to_canvas(xy):
    return (xy + 0.5) * CANVAS / HEATMAP - 0.5

def flip_landmarks(xy, visibility):
    xy = xy[SWAP].clone()
    visibility = visibility[SWAP].clone()
    xy[:, 0] = CANVAS - 1 - xy[:, 0]
    xy[visibility == 0] = 0
    return xy, visibility

def make_heatmaps(xy, visibility):
    centers = to_heatmap(xy)
    dx = XX[None] - centers[:, 0, None, None]
    dy = YY[None] - centers[:, 1, None, None]
    hm = torch.exp(-(dx.square() + dy.square()) / (2 * SIGMA**2))
    return hm * visibility.gt(0)[:, None, None]

def decode_heatmaps(heatmaps):
    assert heatmaps.shape[-2:] == (HEATMAP, HEATMAP)
    flat = heatmaps.flatten(-2).argmax(dim=-1)
    xy = torch.stack(
        [flat % HEATMAP, flat // HEATMAP], dim=-1
    ).float()
    return to_canvas(xy)

def preprocess_image(image, brightness=1.0):
    image = image.convert("RGB").resize(
        (INPUT, INPUT), Image.Resampling.BILINEAR
    )
    arr = np.array(image, dtype=np.float32, copy=True) / 255.0
    rgb = torch.from_numpy(arr).permute(2, 0, 1)
    rgb = (rgb * brightness).clamp(0, 1)
    return (rgb - MEAN) / STD

class NatalPoseDataset(Dataset):

    def __init__(self, records, training=False, seed=20261225,
                 flip_probability=0.5, brightness_probability=0.5):
        self.records = list(records)
        self.training = bool(training)
        self.seed = int(seed)
        self.epoch = 0
        self.flip_probability = float(flip_probability)
        self.brightness_probability = float(brightness_probability)

    def set_epoch(self, epoch):
        self.epoch = int(epoch)

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        record = self.records[index]

        with Image.open(Path(record["image_path"])) as im:
            image = im.convert("RGB")

        assert image.size == (CANVAS, CANVAS)

        xy = torch.as_tensor(
            record["xy"], dtype=torch.float32
        ).clone()

        raw_v = torch.as_tensor(record["visibility"])

        assert xy.shape == (12, 2)
        assert raw_v.shape == (12,)
        assert torch.isin(raw_v, torch.tensor([0, 1, 2])).all()
        assert torch.isfinite(xy).all()

        visibility = raw_v.long()
        present = visibility > 0

        # Pixel-center convention; never silently clip references.
        assert xy[present].ge(0).all()
        assert xy[present].le(CANVAS - 1).all()

        xy[~present] = 0

        rng = np.random.default_rng(
            np.random.SeedSequence([self.seed, self.epoch, index])
        )

        flipped = False
        brightness = 1.0

        if self.training:
            if rng.random() < self.flip_probability:
                image = image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
                xy, visibility = flip_landmarks(xy, visibility)
                flipped = True

            if rng.random() < self.brightness_probability:
                brightness = float(rng.uniform(0.8, 1.2))

        return {
            "image": preprocess_image(image, brightness),
            "heatmaps": make_heatmaps(xy, visibility),
            "visibility": visibility,
            "xy_canvas": xy,
            "present_mask": visibility.gt(0),
            "sample_index": index,
            "flipped": flipped
        }
