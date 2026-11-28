"""Live Dataset Explorer for Parking Lot Monitoring System.v3i.yolov8."""
from __future__ import annotations

import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from parking_ai.occupancy import (
    build_deterministic_recommendation,
    classify_availability_level,
)
from parking_ai.slot_classifier import SlotClassifier


class DatasetExplorer:
    def __init__(self, root_dir: Path, classifier: SlotClassifier) -> None:
        self.root = root_dir
        self.ds_root = self.root / "datasets" / "Parking Lot Monitoring System.v3i.yolov8"
        self.classifier = classifier
        self._index: Dict[str, List[Tuple[Path, Path]]] = {}
        self._build_index()

    def _build_index(self) -> None:
        if not self.ds_root.exists():
            return
        for split in ("test", "valid", "train"):
            img_dir = self.ds_root / split / "images"
            lbl_dir = self.ds_root / split / "labels"
            pairs: List[Tuple[Path, Path]] = []
            if img_dir.exists() and lbl_dir.exists():
                for lbl in sorted(lbl_dir.glob("*.txt")):
                    for ext in (".jpg", ".jpeg", ".png"):
                        cand = img_dir / f"{lbl.stem}{ext}"
                        if cand.exists():
                            pairs.append((cand, lbl))
                            break
            self._index[split] = pairs

    def summary(self) -> dict:
        return {
            "dataset_name": "Parking Lot Monitoring System v3 (YOLOv8)",
            "available": self.ds_root.exists(),
            "splits": {k: len(v) for k, v in self._index.items()},
        }

    def _parse_boxes(
        self,
        lbl_path: Path,
        img_w: int,
        img_h: int,
    ) -> List[Tuple[int, int, int, int, int]]:
        boxes: List[Tuple[int, int, int, int, int]] = []
        for line in lbl_path.read_text(encoding="utf-8").splitlines():
            parts = line.strip().split()
            if len(parts) < 5:
                continue
            cls_id = int(float(parts[0]))
            cx, cy, bw, bh = map(float, parts[1:5])
            x1 = max(0, int((cx - bw * 0.5) * img_w))
            y1 = max(0, int((cy - bh * 0.5) * img_h))
            x2 = min(img_w, int((cx + bw * 0.5) * img_w))
            y2 = min(img_h, int((cy + bh * 0.5) * img_h))
            if x2 - x1 >= 8 and y2 - y1 >= 8:
                boxes.append((x1, y1, x2, y2, cls_id))
        # Sort top-to-bottom, left-to-right for consistent slot numbering
        boxes.sort(key=lambda b: (b[1] // 40, b[0]))
        return boxes

    def analyze_item(self, split: str, index: int) -> dict:
        pairs = self._index.get(split, [])
        if not pairs:
            raise FileNotFoundError(f"No images found for split '{split}'")
        idx = index % len(pairs)
        img_path, lbl_path = pairs[idx]
        img = cv2.imread(str(img_path))
        if img is None:
            raise FileNotFoundError(f"Could not read image {img_path}")
        h, w = img.shape[:2]
        boxes = self._parse_boxes(lbl_path, w, h)

        patches = [img[y1:y2, x1:x2] for (x1, y1, x2, y2, _) in boxes]
        t0 = time.perf_counter()
        preds = self.classifier.predict_batch(patches)
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        spaces = []
        correct_count = 0
        occupied_count = 0
        available_count = 0

        for i, ((x1, y1, x2, y2, gt_cls), (pred_occ, prob)) in enumerate(zip(boxes, preds), start=1):
            gt_state = "occupied" if gt_cls == 1 else "available"
            pred_state = "occupied" if pred_occ else "available"
            conf = round(prob if pred_occ else (1.0 - prob), 3)
            is_correct = pred_state == gt_state
            if is_correct:
                correct_count += 1
            if pred_state == "occupied":
                occupied_count += 1
            else:
                available_count += 1
            spaces.append(
                {
                    "id": f"S{i:02d}",
                    "name": f"Space S{i:02d}",
                    "state": pred_state,
                    "gt_state": gt_state,
                    "correct": is_correct,
                    "confidence": conf,
                    "bbox": [x1, y1, x2, y2],
                }
            )

        total = len(spaces)
        occ_rate = round((occupied_count / total) * 100.0, 1) if total > 0 else 0.0
        level = classify_availability_level(occ_rate, "connected", available_count, 0, total)
        rec = build_deterministic_recommendation(
            f"Dataset Frame #{idx + 1}",
            level,
            available_count,
            occ_rate,
        )
        frame_acc = round((correct_count / total) * 100.0, 1) if total > 0 else 100.0

        return {
            "split": split,
            "index": idx,
            "total_images": len(pairs),
            "filename": img_path.name,
            "width": w,
            "height": h,
            "total_capacity": total,
            "occupied_spaces": occupied_count,
            "available_spaces": available_count,
            "unknown_spaces": 0,
            "occupancy_rate": occ_rate,
            "availability_level": level,
            "recommendation": rec,
            "frame_accuracy_pct": frame_acc,
            "latency_ms": latency_ms,
            "spaces": spaces,
        }

    def render_image(self, split: str, index: int, annotated: bool = True) -> bytes:
        pairs = self._index.get(split, [])
        if not pairs:
            raise FileNotFoundError(f"No images found for split '{split}'")
        idx = index % len(pairs)
        img_path, _ = pairs[idx]
        img = cv2.imread(str(img_path))
        if img is None:
            raise FileNotFoundError(f"Could not read image {img_path}")

        if annotated:
            info = self.analyze_item(split, idx)
            for sp in info["spaces"]:
                x1, y1, x2, y2 = sp["bbox"]
                is_occ = sp["state"] == "occupied"
                color = (68, 68, 239) if is_occ else (34, 197, 94)  # Red or Green (BGR)
                cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
                tag = f"{sp['id']} {'OCC' if is_occ else 'FREE'} {int(sp['confidence']*100)}%"
                (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1)
                cv2.rectangle(img, (x1, max(0, y1 - th - 6)), (x1 + tw + 6, y1), color, -1)
                cv2.putText(
                    img,
                    tag,
                    (x1 + 3, max(th + 2, y1 - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.42,
                    (255, 255, 255),
                    1,
                    cv2.LINE_AA,
                )

        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 86])
        return buf.tobytes() if ok else b""

    def analyze_uploaded_image(self, image_bytes: bytes, filename: str, yolo_detector) -> dict:
        """Run YOLO11n vehicle detection on any user-uploaded parking lot image."""
        import base64

        arr = np.frombuffer(image_bytes, dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError("Invalid image file. Could not decode JPG/PNG.")

        h, w = img.shape[:2]
        t0 = time.perf_counter()
        dets = yolo_detector.detect(img, use_tracker=False)
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        annotated = img.copy()
        spaces = []
        for i, d in enumerate(dets, start=1):
            x1, y1, x2, y2 = d.bbox
            cv2.rectangle(annotated, (x1, y1), (x2, y2), (68, 68, 239), 2)
            tag = f"V{i:02d} {d.label} {int(d.confidence * 100)}%"
            (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.48, 1)
            cv2.rectangle(annotated, (x1, max(0, y1 - th - 6)), (x1 + tw + 6, y1), (68, 68, 239), -1)
            cv2.putText(
                annotated,
                tag,
                (x1 + 3, max(th + 2, y1 - 4)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )
            spaces.append(
                {
                    "id": f"V{i:02d}",
                    "name": f"Detected {d.label.title()} #{i}",
                    "state": "occupied",
                    "confidence": round(d.confidence, 3),
                    "bbox": [x1, y1, x2, y2],
                }
            )

        ok, buf = cv2.imencode(".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, 88])
        b64_img = base64.b64encode(buf.tobytes()).decode("ascii") if ok else ""

        return {
            "filename": filename,
            "width": w,
            "height": h,
            "detected_vehicles": len(dets),
            "latency_ms": latency_ms,
            "annotated_data_url": f"data:image/jpeg;base64,{b64_img}",
            "spaces": spaces,
            "recommendation": (
                f"Detected {len(dets)} parked/present vehicle(s) in uploaded image ({latency_ms} ms)."
                if dets
                else f"No vehicles detected in uploaded image ({latency_ms} ms)."
            ),
        }
