
import math
import torch
import pose_data

DIAGONAL = 640 * math.sqrt(2)

FEATURE_NAMES = [
    "peak_confidence", "heatmap_entropy", "peak_margin",
    "spatial_spread", "predicted_visibility",
    "flip_error", "photometric_error"
]

def heatmap_statistics(logits):
    h = logits.detach().float().cpu()
    assert h.ndim == 4 and h.shape[1:] == (12, 96, 96)

    valid = torch.isfinite(h).all(dim=(-2, -1))
    h = torch.where(torch.isfinite(h), h, 0.0)
    flat = h.flatten(2)

    log_p = flat.log_softmax(dim=-1)
    p = log_p.exp()

    peak_idx = flat.argmax(dim=-1)
    confidence = flat.sigmoid().amax(dim=-1)

    entropy = -(p * log_p).sum(dim=-1) / math.log(96 * 96)

    yy, xx = torch.meshgrid(
        torch.arange(96, dtype=torch.float32),
        torch.arange(96, dtype=torch.float32),
        indexing="ij"
    )

    x, y = xx.flatten(), yy.flatten()
    peak_x = (peak_idx % 96).float()
    peak_y = (peak_idx // 96).float()

    radius_sq = (
        (x - peak_x[..., None]).square()
        + (y - peak_y[..., None]).square()
    )

    competitor = flat.sigmoid().masked_fill(
        radius_sq <= 9.0, float("-inf")
    ).amax(dim=-1)

    margin = confidence - competitor

    mean_x = (p * x).sum(dim=-1)
    mean_y = (p * y).sum(dim=-1)

    variance = (
        p * (
            (x - mean_x[..., None]).square()
            + (y - mean_y[..., None]).square()
        )
    ).sum(dim=-1)

    spread = variance.clamp_min(0).sqrt() / (96 * math.sqrt(2))

    xy = pose_data.decode_heatmaps(h)

    stats = torch.stack(
        [confidence, entropy, margin, spread], dim=-1
    )

    xy = xy.masked_fill(~valid[..., None], float("nan"))
    stats = stats.masked_fill(~valid[..., None], float("nan"))

    return xy, stats, valid


def undo_flip(xy):
    restored = xy.index_select(-2, pose_data.SWAP).clone()
    restored[..., 0] = 639.0 - restored[..., 0]
    return restored


def brightness_transform(normalized, factor):
    mean = pose_data.MEAN.to(normalized.device)
    std = pose_data.STD.to(normalized.device)

    rgb = normalized * std + mean
    rgb = (rgb * factor).clamp(0, 1)

    return (rgb - mean) / std


def distance(a, b):
    return torch.linalg.vector_norm(a - b, dim=-1) / DIAGONAL


@torch.inference_mode()
def extract_features(model, images):

    assert images.ndim == 4
    assert tuple(images.shape[1:]) == (3, 384, 384)
    assert torch.isfinite(images).all().item()

    model.eval()
    device = next(model.parameters()).device
    x = images.to(device)

    original = model(x)
    xy, stats, coordinate_valid = heatmap_statistics(
        original["heatmap_logits"]
    )

    raw_vis = original["visibility_logits"].detach().float().cpu()
    visibility = raw_vis.sigmoid()
    visibility = visibility.masked_fill(
        ~torch.isfinite(raw_vis), float("nan")
    )

    flip_out = model(torch.flip(x, dims=(-1,)))
    flip_xy, _, _ = heatmap_statistics(flip_out["heatmap_logits"])
    flip_error = distance(xy, undo_flip(flip_xy))

    photo_errors = []
    for factor in [0.8, 1.2]:
        changed = brightness_transform(x, factor)
        out = model(changed)
        changed_xy, _, _ = heatmap_statistics(out["heatmap_logits"])
        photo_errors.append(distance(xy, changed_xy))

    photometric_error = torch.stack(photo_errors).mean(dim=0)

    features = torch.cat([
        stats,
        visibility[..., None],
        flip_error[..., None],
        photometric_error[..., None]
    ], dim=-1)

    feature_valid = (
        coordinate_valid & torch.isfinite(features).all(dim=-1)
    )

    return {
        "xy_canvas": xy,
        "features": features,
        "coordinate_valid": coordinate_valid,
        "feature_valid": feature_valid
    }


def ensemble_dispersion(coordinates):
    # Expected shape: three models x batch x 12 x 2.
    xy = torch.as_tensor(coordinates).float()
    assert xy.ndim == 4 and xy.shape[0] == 3
    assert xy.shape[-2:] == (12, 2)

    center = xy.mean(dim=0)
    rms = (
        (xy - center).square().sum(dim=-1).mean(dim=0)
    ).sqrt() / DIAGONAL

    return rms
