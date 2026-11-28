"""Prepare reference lot maps, train/val/test datasets (including matchbox_cars_parkinglot), and train SlotOccupancyNet."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from parking_ai.sample_data import _base_lot_canvas, _draw_car, ensure_local_demo_assets
from parking_ai.slot_classifier import SlotOccupancyNet, extract_slot_tensor
from parking_ai.zones import (
    ParkingZone,
    default_demo_zones,
    extract_zones_from_mask,
    generate_reference_image,
    save_zones,
)


def _label_real_lot_slots_by_asphalt_reference(
    frame: np.ndarray,
    zones: List[ParkingZone],
) -> Dict[str, int]:
    """Generate clean ground-truth labels (1=occupied, 0=empty) for 1080p overhead lot."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    labels: Dict[str, int] = {}
    for z in zones:
        x1, y1, x2, y2 = z.bbox
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)
        patch = gray[y1:y2, x1:x2]
        if patch.size == 0:
            labels[z.id] = 0
            continue
        lap_mean = float(np.abs(cv2.Laplacian(patch, cv2.CV_64F)).mean())
        std_val = float(patch.std())
        occupied = (lap_mean >= 11.0) or (std_val >= 20.0)
        labels[z.id] = 1 if occupied else 0
    return labels


def _render_synthetic_scene(
    zones: List[ParkingZone],
    occupied_ids: List[str],
    seed: int = 0,
    brightness_scale: float = 1.0,
    add_shadows: bool = False,
    partial_occlusion: bool = False,
    driving_car: bool = False,
) -> Tuple[np.ndarray, Dict[str, int]]:
    rng = np.random.default_rng(seed)
    img = _base_lot_canvas(zones)
    palette = [
        (180, 75, 55),
        (65, 130, 185),
        (85, 155, 95),
        (170, 170, 175),
        (70, 100, 175),
        (195, 145, 50),
    ]
    labels: Dict[str, int] = {}
    for z in zones:
        if z.zone_type not in ("slot", "handicapped"):
            continue
        if z.id in occupied_ids:
            x1, y1, x2, y2 = z.bbox
            color = palette[int(rng.integers(0, len(palette)))]
            _draw_car(img, x1 + 10, y1 + 10, x2 - 10, y2 - 10, color, z.id)
            labels[z.id] = 1
        else:
            labels[z.id] = 0

    if driving_car:
        _draw_car(img, 320, 225, 435, 295, (200, 175, 60), "DRV-001")

    if add_shadows:
        shadow_mask = np.zeros_like(img, dtype=np.float32)
        pts = np.array([[60, 40], [420, 120], [380, 500], [40, 460]], dtype=np.int32)
        cv2.fillPoly(shadow_mask, [pts], (0.35, 0.35, 0.35))
        img = np.clip(img.astype(np.float32) * (1.0 - shadow_mask), 0, 255).astype(np.uint8)

    if partial_occlusion:
        cv2.circle(img, (185, 65), 26, (35, 95, 45), -1)
        cv2.circle(img, (415, 65), 24, (35, 95, 45), -1)

    if brightness_scale != 1.0:
        img = np.clip(img.astype(np.float32) * brightness_scale, 0, 255).astype(np.uint8)

    return img, labels


def _prepare_matchbox_splits() -> Dict[str, List[dict]]:
    """Create deterministic 70/15/15 train/val/test split manifest for matchbox_cars_parkinglot."""
    mb_root = ROOT / "datasets" / "matchbox_cars_parkinglot"
    splits: Dict[str, List[dict]] = {"train": [], "val": [], "test": []}
    if not mb_root.exists():
        return splits

    rng = np.random.default_rng(42)
    for label_name, label_val in (("empty", 0), ("occupied", 1)):
        files = sorted((mb_root / label_name).glob("*.jpg"))
        indices = np.arange(len(files))
        rng.shuffle(indices)
        n = len(files)
        n_train = int(0.70 * n)
        n_val = int(0.15 * n)
        split_idx = {
            "train": indices[:n_train],
            "val": indices[n_train : n_train + n_val],
            "test": indices[n_train + n_val :],
        }
        for sp, idxs in split_idx.items():
            for i in idxs:
                rel = files[int(i)].relative_to(ROOT).as_posix()
                splits[sp].append({"path": rel, "label": label_val})

    manifest_path = mb_root / "splits.json"
    manifest_path.write_text(json.dumps(splits, indent=2), encoding="utf-8")
    return splits


def _build_matchbox_demo_lot(mb_splits: Dict[str, List[dict]]) -> None:
    """Create a 12-slot live video & reference image from held-out matchbox test ROIs."""
    test_items = mb_splits.get("test", [])
    if len(test_items) < 12:
        return

    empty_pool = [it["path"] for it in test_items if it["label"] == 0]
    occ_pool = [it["path"] for it in test_items if it["label"] == 1]
    if not empty_pool or not occ_pool:
        return

    out_dir = ROOT / "data" / "matchbox_lot"
    out_dir.mkdir(parents=True, exist_ok=True)

    # 2 rows of 6 slots on a 960x540 canvas
    zones: List[ParkingZone] = []
    for idx in range(12):
        row = idx // 6
        col = idx % 6
        x1 = 60 + col * 145
        y1 = 60 + row * 260
        zid = f"M{idx + 1:02d}"
        zones.append(
            ParkingZone(
                id=zid,
                name=f"Matchbox Slot {zid}",
                zone_type="slot",
                points=[(x1, y1), (x1 + 115, y1), (x1 + 115, y1 + 160), (x1, y1 + 160)],
            )
        )
    save_zones(zones, out_dir / "zones.json")

    def render_slot_grid(occ_mask: List[bool]) -> np.ndarray:
        canvas = np.full((540, 960, 3), (48, 52, 58), dtype=np.uint8)
        for x in range(40, 920, 60):
            cv2.rectangle(canvas, (x, 265), (x + 32, 275), (210, 210, 210), -1)
        for i, z in enumerate(zones):
            x1, y1, x2, y2 = z.bbox
            pool = occ_pool if occ_mask[i] else empty_pool
            src_path = ROOT / pool[i % len(pool)]
            patch = cv2.imread(str(src_path))
            if patch is not None:
                resized = cv2.resize(patch, (x2 - x1, y2 - y1), interpolation=cv2.INTER_AREA)
                canvas[y1:y2, x1:x2] = resized
            cv2.polylines(canvas, [z.to_numpy()], True, (235, 235, 235), 2)
        return canvas

    # Reference image (6 occupied, 6 empty)
    ref_frame = render_slot_grid([i % 2 == 0 for i in range(12)])
    cv2.imwrite(str(out_dir / "sample_frame.png"), ref_frame)
    generate_reference_image(out_dir / "sample_frame.png", zones, out_dir / "reference_lot_map.png")

    # 8-second MP4 video (10 FPS = 80 frames) where cars dynamically enter & leave
    writer = cv2.VideoWriter(
        str(out_dir / "matchbox_lot.mp4"),
        cv2.VideoWriter_fourcc(*"mp4v"),
        10,
        (960, 540),
    )
    rng = np.random.default_rng(7)
    states = [i < 5 for i in range(12)]
    for fidx in range(80):
        if fidx % 15 == 0 and fidx > 0:
            flip_idx = int(rng.integers(0, 12))
            states[flip_idx] = not states[flip_idx]
        writer.write(render_slot_grid(states))
    writer.release()


def build_datasets_and_train() -> dict:
    data_dir = ROOT / "data"
    assets = ensure_local_demo_assets(data_dir)
    demo_zones = default_demo_zones()
    generate_reference_image(assets["image"], demo_zones, data_dir / "reference_lot_map.png")

    real_dir = data_dir / "real_lot"
    real_zones_path = real_dir / "zones.json"
    real_zones: List[ParkingZone] = []
    if (real_dir / "mask_1920_1080.png").exists():
        real_zones = extract_zones_from_mask(real_dir / "mask_1920_1080.png")
        save_zones(real_zones, real_zones_path)
        if (real_dir / "sample_frame.png").exists():
            generate_reference_image(
                real_dir / "sample_frame.png",
                real_zones,
                real_dir / "reference_lot_map.png",
            )

    ds_root = ROOT / "datasets" / "parking_occupancy"
    for split in ("train", "val", "test"):
        (ds_root / split / "images").mkdir(parents=True, exist_ok=True)

    split_records: Dict[str, List[dict]] = {"train": [], "val": [], "test": []}

    real_vid = real_dir / "parking_1920_1080.mp4"
    if real_vid.exists() and real_zones:
        cap = cv2.VideoCapture(str(real_vid))
        frame_splits = {
            "train": [0, 90, 180, 270, 360],
            "val": [450, 540],
            "test": [660, 780],
        }
        for split, indices in frame_splits.items():
            for fidx in indices:
                cap.set(cv2.CAP_PROP_POS_FRAMES, fidx)
                ok, frame = cap.read()
                if not ok:
                    continue
                img_name = f"real_frame_{fidx:04d}.jpg"
                cv2.imwrite(str(ds_root / split / "images" / img_name), frame)
                labels = _label_real_lot_slots_by_asphalt_reference(frame, real_zones)
                split_records[split].append(
                    {
                        "image": f"images/{img_name}",
                        "lot_type": "real_overhead",
                        "zones_file": "data/real_lot/zones.json",
                        "labels": labels,
                    }
                )
        cap.release()

    parkable_ids = [z.id for z in demo_zones if z.zone_type in ("slot", "handicapped")]
    synth_specs = {
        "train": [
            ("empty", [], 10, 1.0, False, False, False),
            ("full", parkable_ids, 11, 1.0, False, False, False),
            ("partial_1", ["A1", "A3", "B2", "H1"], 12, 1.0, False, False, True),
            ("partial_2", ["A2", "A4", "A6", "B1", "B3"], 13, 0.85, True, False, False),
            ("low_light", ["A1", "A2", "B1", "B4", "H1"], 14, 0.55, False, False, False),
        ],
        "val": [
            ("val_partial", ["A1", "A5", "B2", "B4"], 20, 1.0, True, False, True),
            ("val_full", parkable_ids, 21, 0.70, False, True, False),
        ],
        "test": [
            ("test_empty", [], 30, 1.0, False, False, True),
            ("test_partial", ["A1", "A3", "A6", "B2", "H1"], 31, 1.0, True, False, True),
            ("test_low_light", ["A2", "A4", "B1", "B3"], 32, 0.50, False, True, False),
            ("test_full", parkable_ids, 33, 0.90, True, False, False),
        ],
    }

    for split, specs in synth_specs.items():
        for name, occ, seed, bright, shadow, occl, drv in specs:
            img, labels = _render_synthetic_scene(
                demo_zones,
                occ,
                seed=seed,
                brightness_scale=bright,
                add_shadows=shadow,
                partial_occlusion=occl,
                driving_car=drv,
            )
            img_name = f"synth_{name}.png"
            cv2.imwrite(str(ds_root / split / "images" / img_name), img)
            split_records[split].append(
                {
                    "image": f"images/{img_name}",
                    "lot_type": "campus_demo",
                    "zones_file": "data/zones.json",
                    "labels": labels,
                }
            )

    for split, recs in split_records.items():
        (ds_root / split / "annotations.json").write_text(
            json.dumps(recs, indent=2),
            encoding="utf-8",
        )

    # Prepare user-added matchbox_cars_parkinglot splits & live demo lot
    mb_splits = _prepare_matchbox_splits()
    _build_matchbox_demo_lot(mb_splits)

    def load_split_tensors(split: str, augment: bool = False) -> Tuple[np.ndarray, np.ndarray]:
        recs = json.loads((ds_root / split / "annotations.json").read_text(encoding="utf-8"))
        xs: List[np.ndarray] = []
        ys: List[float] = []
        zone_cache: Dict[str, List[ParkingZone]] = {}
        for rec in recs:
            zf = ROOT / rec["zones_file"]
            if rec["zones_file"] not in zone_cache:
                raw_z = json.loads(zf.read_text(encoding="utf-8"))
                zone_cache[rec["zones_file"]] = [
                    ParkingZone(z["id"], z["name"], z["zone_type"], [tuple(p) for p in z["points"]])
                    for z in raw_z
                ]
            zones = zone_cache[rec["zones_file"]]
            img = cv2.imread(str(ds_root / split / rec["image"]))
            h, w = img.shape[:2]
            for z in zones:
                if z.id not in rec["labels"]:
                    continue
                x1, y1, x2, y2 = z.bbox
                patch = img[max(0, y1) : min(h, y2), max(0, x1) : min(w, x2)]
                xs.append(extract_slot_tensor(patch))
                ys.append(float(rec["labels"][z.id]))

        # Include matchbox_cars_parkinglot ROI patches
        for item in mb_splits.get(split, []):
            patch = cv2.imread(str(ROOT / item["path"]))
            if patch is None:
                continue
            xs.append(extract_slot_tensor(patch))
            ys.append(float(item["label"]))
            if augment:
                flipped = cv2.flip(patch, 1)
                xs.append(extract_slot_tensor(flipped))
                ys.append(float(item["label"]))

        return np.stack(xs, axis=0), np.array(ys, dtype=np.float32)

    X_train, y_train = load_split_tensors("train", augment=True)
    X_val, y_val = load_split_tensors("val", augment=False)

    torch.manual_seed(42)
    model = SlotOccupancyNet()
    optimizer = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=25)
    criterion = nn.BCEWithLogitsLoss()

    train_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train)),
        batch_size=64,
        shuffle=True,
    )

    best_val_acc = 0.0
    best_state = None
    for _ in range(25):
        model.train()
        for xb, yb in train_loader:
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()
        scheduler.step()

        model.eval()
        with torch.no_grad():
            val_probs = torch.sigmoid(model(torch.from_numpy(X_val))).numpy()
            val_acc = float(((val_probs >= 0.5).astype(np.float32) == y_val).mean())
            if val_acc >= best_val_acc:
                best_val_acc = val_acc
                best_state = {k: v.clone() for k, v in model.state_dict().items()}

    models_dir = ROOT / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    weights_out = models_dir / "slot_classifier.pt"
    if best_state is not None:
        torch.save(best_state, weights_out)

    summary = {
        "train_samples": int(len(y_train)),
        "val_samples": int(len(y_val)),
        "matchbox_total": sum(len(v) for v in mb_splits.values()),
        "best_val_accuracy": round(best_val_acc * 100.0, 2),
        "weights_path": str(weights_out),
    }
    print("Dataset & Training Summary:", json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    build_datasets_and_train()
