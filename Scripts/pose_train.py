
from pathlib import Path
import hashlib, json, os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision.models import resnet50, swin_t
import pose_data

def digest_file(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()

def digest_object(obj):
    text = json.dumps(obj, sort_keys=True, separators=(",", ":"),
                      allow_nan=False)
    return hashlib.sha256(text.encode()).hexdigest()

def seed_all(seed):
    torch.manual_seed(seed)
    if torch.backends.mps.is_available():
        torch.mps.manual_seed(seed)

class PoseModel(nn.Module):

    def __init__(self, model_id, weights_path):
        super().__init__()
        self.model_id = model_id

        if model_id == "P2":
            self.backbone = resnet50(weights=None)
            channels = [256, 512, 1024, 2048]
        elif model_id == "P3":
            self.backbone = swin_t(weights=None)
            channels = [96, 192, 384, 768]
        else:
            raise ValueError("Unknown backbone")

        state = torch.load(
            weights_path, map_location="cpu", weights_only=True
        )
        self.backbone.load_state_dict(state, strict=True)

        if model_id == "P2":
            self.backbone.fc = nn.Identity()
        else:
            self.backbone.head = nn.Identity()

        self.lateral = nn.ModuleList([
            nn.Conv2d(c, 128, 1) for c in channels
        ])
        self.fusion = nn.Sequential(
            nn.Conv2d(128, 128, 3, padding=1, bias=False),
            nn.GroupNorm(8, 128), nn.GELU()
        )
        self.heatmap_head = nn.Conv2d(128, 12, 1)
        self.visibility_head = nn.Sequential(
            nn.Linear(128, 64), nn.GELU(), nn.Linear(64, 1)
        )

    def extract_features(self, x):
        b = self.backbone
        if self.model_id == "P2":
            x = b.maxpool(b.relu(b.bn1(b.conv1(x))))
            c1 = b.layer1(x)
            c2 = b.layer2(c1)
            c3 = b.layer3(c2)
            c4 = b.layer4(c3)
            return [c1, c2, c3, c4]

        features = []
        for i, stage in enumerate(b.features):
            x = stage(x)
            if i in [1, 3, 5, 7]:
                if i == 7:
                    x = b.norm(x)
                features.append(
                    x.permute(0, 3, 1, 2).contiguous()
                )
        return features

    def forward(self, x):
        features = [
            layer(f) for layer, f in
            zip(self.lateral, self.extract_features(x))
        ]
        fused = features[-1]
        for f in reversed(features[:-1]):
            fused = F.interpolate(
                fused, size=f.shape[-2:],
                mode="bilinear", align_corners=False
            ) + f

        fused = self.fusion(fused)
        hm = self.heatmap_head(fused)

        attention = hm.flatten(2).softmax(dim=-1)
        pooled = torch.bmm(
            attention, fused.flatten(2).transpose(1, 2)
        )
        vis = self.visibility_head(pooled).squeeze(-1)

        return {"heatmap_logits": hm, "visibility_logits": vis}

def pose_loss(outputs, target_hm, visibility):
    present = visibility.gt(0).float()
    target_vis = visibility.eq(2).float()
    weight = 1.0 + 20.0 * target_hm

    err = (outputs["heatmap_logits"].sigmoid() - target_hm).square()

    per_joint = (
        (weight * err).sum(dim=(-2, -1))
        / weight.sum(dim=(-2, -1)).clamp_min(1e-8)
    )

    hm_loss = (per_joint * present).sum() / present.sum().clamp_min(1)

    vis_loss = F.binary_cross_entropy_with_logits(
        outputs["visibility_logits"], target_vis, reduction="none"
    )
    vis_loss = (vis_loss * present).sum() / present.sum().clamp_min(1)

    return hm_loss + 0.1 * vis_loss, hm_loss, vis_loss

def verify_records(job, membership, records):
    roles = membership.loc[membership["job_id"].eq(job["job_id"])]
    assert len(roles) == 41
    assert roles["infant_id"].is_unique

    train = set(roles.loc[roles["role"].eq("TRAIN"), "infant_id"])
    actual = {r["infant_id"] for r in records}

    assert actual == train, "Incorrect training patient membership"
    assert len(train) == int(job["train_infants"])
    assert len(records) == int(job["train_frames"])
    assert len({r["frame_key"] for r in records}) == len(records)
    assert digest_object(sorted(train)) == job["train_membership_sha256"]
    return sorted(train)

def records_digest(records):
    cache, rows = {}, []
    for r in records:
        path = str(r["image_path"])
        if path not in cache:
            cache[path] = digest_file(path)
        rows.append({
            "frame": r["frame_key"],
            "infant": r["infant_id"],
            "image_sha256": cache[path],
            "xy": np.asarray(r["xy"]).tolist(),
            "visibility": np.asarray(r["visibility"]).tolist()
        })
    return digest_object(rows)

def atomic_json(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")
    os.replace(tmp, path)

def atomic_checkpoint(path, payload):
    tmp = path.with_suffix(".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, path)
    return digest_file(path)

def verified_load(path, expected_hash):
    assert digest_file(path) == expected_hash, "Checkpoint hash mismatch"
    return torch.load(path, map_location="cpu", weights_only=True)

def fit_job(job, membership, records, weights_path, weight_hash,
            folder, total_epochs=2, stop_after=None):

    # STEP 02-C is explicitly a synthetic smoke-test engine.
    assert job["metadata_mode"] == "SYNTHETIC"
    assert total_epochs >= 1

    train_ids = verify_records(job, membership, records)
    assert digest_file(weights_path) == weight_hash

    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    pointer = folder / "checkpoint_status.json"

    signature = digest_object({
        "job_id": job["job_id"],
        "seed": int(job["seed"]),
        "training_membership": train_ids,
        "records_sha256": records_digest(records),
        "weight_sha256": weight_hash,
        "engine_sha256": digest_file(__file__),
        "dataset_sha256": digest_file(pose_data.__file__),
        "epochs": total_epochs,
        "batch_size": 4,
        "protocol": "1.1"
    })

    saved = None
    start_epoch = 0
    history = []

    if pointer.exists():
        status = json.loads(pointer.read_text())
        assert status["signature"] == signature
        assert Path(status["filename"]).name == status["filename"]

        saved = verified_load(
            folder / status["filename"], status["sha256"]
        )
        assert saved["signature"] == signature
        assert saved["epoch"] == status["epoch"]

        if status["completed"]:
            assert saved["epoch"] == total_epochs
            assert saved["kind"] == "FINAL"
            return {**status, "action": "SKIPPED_COMPLETED"}

        start_epoch = saved["epoch"]
        history = saved["history"]
        assert len(history) == start_epoch
        assert saved["kind"] == "RESUME"

    device = torch.device("mps")
    seed = int(job["seed"])
    seed_all(seed)

    model = PoseModel(job["model"], weights_path).to(device)

    backbone = list(model.backbone.parameters())
    head = [
        p for n, p in model.named_parameters()
        if not n.startswith("backbone.")
    ]

    optimizer = torch.optim.AdamW(
        [{"params": backbone, "lr": 1e-4},
         {"params": head, "lr": 5e-4}],
        weight_decay=1e-4, foreach=False
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=total_epochs, eta_min=0.0
    )

    if saved is not None:
        model.load_state_dict(saved["model"], strict=True)
        optimizer.load_state_dict(saved["optimizer"])
        scheduler.load_state_dict(saved["scheduler"])
        assert scheduler.last_epoch == start_epoch
        del saved

    dataset = pose_data.NatalPoseDataset(
        records, training=True, seed=seed
    )
    end_epoch = min(stop_after or total_epochs, total_epochs)
    assert start_epoch < end_epoch

    for epoch in range(start_epoch + 1, end_epoch + 1):
        seed_all(seed + epoch)
        dataset.set_epoch(epoch)
        model.train()

        for layer in model.modules():
            if isinstance(layer, nn.modules.batchnorm._BatchNorm):
                layer.eval()

        loader = DataLoader(
            dataset, batch_size=4, shuffle=True,
            num_workers=0, drop_last=False,
            generator=torch.Generator().manual_seed(seed + epoch)
        )

        total_loss, seen = 0.0, 0

        for batch in loader:
            image = batch["image"].to(device)
            hm = batch["heatmaps"].to(device)
            vis = batch["visibility"].to(device)

            optimizer.zero_grad(set_to_none=True)
            loss, _, _ = pose_loss(model(image), hm, vis)
            assert torch.isfinite(loss).item()
            loss.backward()

            norm = torch.nn.utils.clip_grad_norm_(
                model.parameters(), 1.0, foreach=False
            )
            assert torch.isfinite(norm).item()
            optimizer.step()

            seen += len(image)
            total_loss += loss.detach().item() * len(image)

        assert seen == len(dataset)
        scheduler.step()
        torch.mps.synchronize()

        history.append({
            "epoch": epoch,
            "mean_loss": total_loss / seen,
            "seen_frames": seen,
            "next_backbone_lr": optimizer.param_groups[0]["lr"],
            "next_head_lr": optimizer.param_groups[1]["lr"]
        })

        completed = epoch == total_epochs

        payload = {
            "signature": signature,
            "job_id": job["job_id"],
            "epoch": epoch,
            "kind": "FINAL" if completed else "RESUME",
            "model": model.state_dict(),
            "history": history
        }

        if not completed:
            payload["optimizer"] = optimizer.state_dict()
            payload["scheduler"] = scheduler.state_dict()

        checkpoint = folder / f"epoch_{epoch:03d}.pt"
        checksum = atomic_checkpoint(checkpoint, payload)

        status = {
            "signature": signature,
            "filename": checkpoint.name,
            "sha256": checksum,
            "epoch": epoch,
            "completed": completed
        }

        # Commit pointer before removing the previous checkpoint.
        atomic_json(pointer, status)

        for old in folder.glob("epoch_*.pt"):
            if old != checkpoint:
                old.unlink()

        print(f"  Epoch {epoch}/{total_epochs} | "
              f"loss={total_loss / seen:.6f} | frames={seen}")

    return {
        **status,
        "action": "RESUMED" if start_epoch else "STARTED",
        "start_epoch": start_epoch
    }
