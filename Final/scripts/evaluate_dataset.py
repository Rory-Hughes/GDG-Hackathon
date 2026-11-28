"""Evaluate CampusPark AI occupancy accuracy, MAE, precision, recall, latency, and FPS."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Dict, List

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from parking_ai.slot_classifier import SlotClassifier
from parking_ai.zones import ParkingZone, load_zones


def evaluate_split(split: str, classifier: SlotClassifier) -> dict:
    ds_dir = ROOT / "datasets" / "parking_occupancy" / split
    ann_path = ds_dir / "annotations.json"
    if not ann_path.exists():
        raise FileNotFoundError(f"Missing annotations: {ann_path}")

    records = json.loads(ann_path.read_text(encoding="utf-8"))
    zone_cache: Dict[str, List[ParkingZone]] = {}

    tp = fp = tn = fn = 0
    count_errors: List[float] = []
    latencies_ms: List[float] = []

    for rec in records:
        zf = rec["zones_file"]
        if zf not in zone_cache:
            zone_cache[zf] = load_zones(ROOT / zf)
        zones = zone_cache[zf]
        img = cv2.imread(str(ds_dir / rec["image"]))
        t0 = time.perf_counter()
        preds = classifier.predict_zones(img, zones)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        latencies_ms.append(dt_ms)

        gt_labels = rec["labels"]
        pred_occ_count = 0
        gt_occ_count = 0
        for zid, gt in gt_labels.items():
            pred_bool, _ = preds.get(zid, (False, 0.0))
            pred = 1 if pred_bool else 0
            pred_occ_count += pred
            gt_occ_count += int(gt)
            if pred == 1 and gt == 1:
                tp += 1
            elif pred == 1 and gt == 0:
                fp += 1
            elif pred == 0 and gt == 0:
                tn += 1
            else:
                fn += 1

        count_errors.append(abs(pred_occ_count - gt_occ_count))

    # Also evaluate matchbox_cars_parkinglot ROIs for this split
    mb_manifest = ROOT / "datasets" / "matchbox_cars_parkinglot" / "splits.json"
    if mb_manifest.exists():
        mb_splits = json.loads(mb_manifest.read_text(encoding="utf-8"))
        items = mb_splits.get(split, [])
        if items:
            patches = []
            gts = []
            for it in items:
                p = cv2.imread(str(ROOT / it["path"]))
                if p is not None:
                    patches.append(p)
                    gts.append(int(it["label"]))
            t0 = time.perf_counter()
            preds = classifier.predict_batch(patches)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            latencies_ms.append(dt_ms)
            for (pred_bool, _), gt in zip(preds, gts):
                pred = 1 if pred_bool else 0
                if pred == 1 and gt == 1:
                    tp += 1
                elif pred == 1 and gt == 0:
                    fp += 1
                elif pred == 0 and gt == 0:
                    tn += 1
                else:
                    fn += 1

    total = max(1, tp + fp + tn + fn)
    accuracy = (tp + tn) / total
    precision = tp / max(1, tp + fp)
    recall = tp / max(1, tp + fn)
    f1 = 2 * precision * recall / max(1e-9, precision + recall)
    avg_lat = float(np.mean(latencies_ms)) if latencies_ms else 0.0
    eff_fps = 1000.0 / avg_lat if avg_lat > 0 else 0.0

    return {
        "split": split,
        "frames": len(records),
        "total_slot_evaluations": total,
        "accuracy_pct": round(accuracy * 100.0, 2),
        "precision_pct": round(precision * 100.0, 2),
        "recall_pct": round(recall * 100.0, 2),
        "f1_pct": round(f1 * 100.0, 2),
        "occupancy_mae": round(float(np.mean(count_errors)) if count_errors else 0.0, 2),
        "avg_latency_ms": round(avg_lat, 2),
        "effective_fps": round(eff_fps, 1),
        "confusion_matrix": {"tp": tp, "fp": fp, "tn": tn, "fn": fn},
    }


def evaluate_matchbox_only(classifier: SlotClassifier) -> dict:
    mb_manifest = ROOT / "datasets" / "matchbox_cars_parkinglot" / "splits.json"
    if not mb_manifest.exists():
        return {}
    mb_splits = json.loads(mb_manifest.read_text(encoding="utf-8"))
    out = {}
    for split in ("train", "val", "test"):
        items = mb_splits.get(split, [])
        patches, gts = [], []
        for it in items:
            p = cv2.imread(str(ROOT / it["path"]))
            if p is not None:
                patches.append(p)
                gts.append(int(it["label"]))
        t0 = time.perf_counter()
        preds = classifier.predict_batch(patches)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        tp = fp = tn = fn = 0
        for (pred_bool, _), gt in zip(preds, gts):
            pred = 1 if pred_bool else 0
            if pred == 1 and gt == 1:
                tp += 1
            elif pred == 1 and gt == 0:
                fp += 1
            elif pred == 0 and gt == 0:
                tn += 1
            else:
                fn += 1
        total = max(1, tp + fp + tn + fn)
        acc = (tp + tn) / total
        prec = tp / max(1, tp + fp)
        rec = tp / max(1, tp + fn)
        out[split] = {
            "samples": total,
            "accuracy_pct": round(acc * 100.0, 2),
            "precision_pct": round(prec * 100.0, 2),
            "recall_pct": round(rec * 100.0, 2),
            "batch_latency_ms": round(dt_ms, 2),
        }
    return out


def main() -> None:
    classifier = SlotClassifier(ROOT / "models" / "slot_classifier.pt")
    results = {
        "model": "SlotOccupancyNet (4-ch RGB+Sobel CNN) trained on Matchbox Cars + Aerial + Campus Lots",
        "splits": {
            split: evaluate_split(split, classifier)
            for split in ("train", "val", "test")
        },
        "matchbox_cars_benchmark": evaluate_matchbox_only(classifier),
    }
    out_path = ROOT / "data" / "reports" / "evaluation_results.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
