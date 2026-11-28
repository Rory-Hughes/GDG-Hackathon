"""Train and evaluate SlotOccupancyNet on Parking Lot Monitoring System.v3i.yolov8."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from parking_ai.slot_classifier import SlotOccupancyNet, extract_slot_tensor

YOLO_DS = ROOT / "datasets" / "Parking Lot Monitoring System.v3i.yolov8"


def load_yolo_crops(split: str, augment: bool = False) -> Tuple[np.ndarray, np.ndarray, int]:
    """Load cropped parking-space patches and binary labels (0=available, 1=occupied)."""
    img_dir = YOLO_DS / split / "images"
    lbl_dir = YOLO_DS / split / "labels"
    xs: List[np.ndarray] = []
    ys: List[float] = []
    image_count = 0

    for lbl_path in sorted(lbl_dir.glob("*.txt")):
        stem = lbl_path.stem
        img_path = None
        for ext in (".jpg", ".jpeg", ".png"):
            cand = img_dir / f"{stem}{ext}"
            if cand.exists():
                img_path = cand
                break
        if img_path is None:
            continue

        img = cv2.imread(str(img_path))
        if img is None:
            continue
        h, w = img.shape[:2]
        image_count += 1

        for line in lbl_path.read_text(encoding="utf-8").splitlines():
            parts = line.strip().split()
            if len(parts) < 5:
                continue
            cls_id = int(float(parts[0]))
            cx, cy, bw, bh = map(float, parts[1:5])
            x1 = max(0, int((cx - bw * 0.5) * w))
            y1 = max(0, int((cy - bh * 0.5) * h))
            x2 = min(w, int((cx + bw * 0.5) * w))
            y2 = min(h, int((cy + bh * 0.5) * h))
            if x2 - x1 < 8 or y2 - y1 < 8:
                continue

            patch = img[y1:y2, x1:x2]
            label = 1.0 if cls_id == 1 else 0.0
            xs.append(extract_slot_tensor(patch))
            ys.append(label)
            if augment:
                xs.append(extract_slot_tensor(cv2.flip(patch, 1)))
                ys.append(label)

    return np.stack(xs, axis=0), np.array(ys, dtype=np.float32), image_count


def evaluate_arrays(model: SlotOccupancyNet, X: np.ndarray, y: np.ndarray) -> dict:
    model.eval()
    t0 = time.perf_counter()
    with torch.no_grad():
        logits = model(torch.from_numpy(X))
        probs = torch.sigmoid(logits).numpy()
    dt_ms = (time.perf_counter() - t0) * 1000.0
    preds = (probs >= 0.5).astype(np.float32)

    tp = int(((preds == 1) & (y == 1)).sum())
    fp = int(((preds == 1) & (y == 0)).sum())
    tn = int(((preds == 0) & (y == 0)).sum())
    fn = int(((preds == 0) & (y == 1)).sum())
    total = max(1, tp + fp + tn + fn)
    acc = (tp + tn) / total
    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    f1 = 2 * prec * rec / max(1e-9, prec + rec)
    return {
        "total_slot_evaluations": total,
        "accuracy_pct": round(acc * 100.0, 2),
        "precision_pct": round(prec * 100.0, 2),
        "recall_pct": round(rec * 100.0, 2),
        "f1_pct": round(f1 * 100.0, 2),
        "avg_latency_ms": round(dt_ms / max(1, total) * 20.0, 2),  # per 20-slot frame
        "effective_fps": round(1000.0 / max(0.5, dt_ms / max(1, total) * 20.0), 1),
        "occupancy_mae": round(abs(int(preds.sum()) - int(y.sum())) / max(1, total / 15.0), 2),
        "confusion_matrix": {"tp": tp, "fp": fp, "tn": tn, "fn": fn},
    }


def main() -> None:
    if not YOLO_DS.exists():
        raise FileNotFoundError(f"Dataset not found: {YOLO_DS}")

    print("Loading train/valid/test crops from Parking Lot Monitoring System.v3i.yolov8...")
    X_train, y_train, n_train_imgs = load_yolo_crops("train", augment=True)
    X_val, y_val, n_val_imgs = load_yolo_crops("valid", augment=False)
    X_test, y_test, n_test_imgs = load_yolo_crops("test", augment=False)
    print(f"Loaded crops -> train: {len(y_train)} ({n_train_imgs} imgs), val: {len(y_val)} ({n_val_imgs} imgs), test: {len(y_test)} ({n_test_imgs} imgs)")

    torch.manual_seed(42)
    model = SlotOccupancyNet()
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=25)
    criterion = nn.BCEWithLogitsLoss()

    loader = DataLoader(
        TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train)),
        batch_size=64,
        shuffle=True,
    )

    best_val_acc = 0.0
    best_state = None
    for epoch in range(25):
        model.train()
        for xb, yb in loader:
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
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

    if best_state is not None:
        model.load_state_dict(best_state)
        weights_out = ROOT / "models" / "slot_classifier.pt"
        weights_out.parent.mkdir(parents=True, exist_ok=True)
        torch.save(best_state, weights_out)

    # Evaluate on un-augmented train, val, test
    X_train_eval, y_train_eval, _ = load_yolo_crops("train", augment=False)
    res_train = evaluate_arrays(model, X_train_eval, y_train_eval)
    res_train["split"] = "train"
    res_train["frames"] = n_train_imgs

    res_val = evaluate_arrays(model, X_val, y_val)
    res_val["split"] = "val"
    res_val["frames"] = n_val_imgs

    res_test = evaluate_arrays(model, X_test, y_test)
    res_test["split"] = "test"
    res_test["frames"] = n_test_imgs

    report = {
        "model": "SlotOccupancyNet (4-ch RGB+Sobel CNN) trained on Parking Lot Monitoring System v3 (YOLOv8)",
        "dataset_name": "Parking Lot Monitoring System.v3i.yolov8",
        "splits": {
            "train": res_train,
            "val": res_val,
            "test": res_test,
        },
    }
    out_path = ROOT / "data" / "reports" / "evaluation_results.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
