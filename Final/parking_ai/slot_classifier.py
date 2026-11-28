"""Lightweight PyTorch CNN slot occupancy classifier for overhead/small-slot cameras."""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn

from parking_ai.zones import ParkingZone


class SlotOccupancyNet(nn.Module):
    """Compact 32x32 RGB+Edge CNN for binary parking slot occupancy classification."""

    def __init__(self) -> None:
        super().__init__()
        # Input: 4 channels (R, G, B, Sobel-edge magnitude) at 32x32
        self.features = nn.Sequential(
            nn.Conv2d(4, 16, kernel_size=3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 16x16
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 8x8
            nn.Conv2d(32, 48, kernel_size=3, padding=1),
            nn.BatchNorm2d(48),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(48, 24),
            nn.ReLU(inplace=True),
            nn.Dropout(0.15),
            nn.Linear(24, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x)).squeeze(-1)


def extract_slot_tensor(patch_bgr: np.ndarray) -> np.ndarray:
    """Convert a BGR slot crop into a normalized (4, 32, 32) float32 tensor."""
    if patch_bgr.size == 0:
        return np.zeros((4, 32, 32), dtype=np.float32)
    resized = cv2.resize(patch_bgr, (32, 32), interpolation=cv2.INTER_AREA)
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.sqrt(gx * gx + gy * gy) / 255.0
    mag = np.clip(mag, 0.0, 1.0)[..., None]
    stacked = np.concatenate([rgb, mag], axis=-1)  # (32, 32, 4)
    return np.transpose(stacked, (2, 0, 1)).astype(np.float32)


class SlotClassifier:
    """Batched CPU inference wrapper for SlotOccupancyNet."""

    def __init__(self, weights_path: str | Path = "models/slot_classifier.pt") -> None:
        self.weights_path = Path(weights_path)
        self.device = torch.device("cpu")
        self.model = SlotOccupancyNet().to(self.device)
        self.loaded = False
        if self.weights_path.exists():
            state = torch.load(self.weights_path, map_location=self.device, weights_only=True)
            self.model.load_state_dict(state)
            self.model.eval()
            self.loaded = True

    def predict_batch(self, patches_bgr: Sequence[np.ndarray]) -> List[Tuple[bool, float]]:
        """Return list of (is_occupied, probability) for each BGR patch."""
        if not patches_bgr:
            return []
        if not self.loaded:
            # Fallback heuristic if weights not yet trained
            out: List[Tuple[bool, float]] = []
            for p in patches_bgr:
                if p.size == 0:
                    out.append((False, 0.5))
                    continue
                gray = cv2.cvtColor(p, cv2.COLOR_BGR2GRAY)
                lap = float(np.abs(cv2.Laplacian(gray, cv2.CV_64F)).mean())
                prob = float(np.clip((lap - 8.0) / 18.0, 0.02, 0.98))
                out.append((prob >= 0.5, prob))
            return out

        batch = np.stack([extract_slot_tensor(p) for p in patches_bgr], axis=0)
        tensor = torch.from_numpy(batch).to(self.device)
        with torch.no_grad():
            logits = self.model(tensor)
            probs = torch.sigmoid(logits).cpu().numpy()
        return [(bool(p >= 0.5), float(p)) for p in probs]

    def predict_zones(
        self,
        frame: np.ndarray,
        zones: Sequence[ParkingZone],
    ) -> Dict[str, Tuple[bool, float]]:
        """Predict occupancy probability for every parkable zone in a frame."""
        h, w = frame.shape[:2]
        patches: List[np.ndarray] = []
        valid_zones: List[ParkingZone] = []
        for z in zones:
            if z.zone_type not in ("slot", "handicapped"):
                continue
            x1, y1, x2, y2 = z.bbox
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w, x2), min(h, y2)
            patches.append(frame[y1:y2, x1:x2])
            valid_zones.append(z)

        preds = self.predict_batch(patches)
        return {z.id: pred for z, pred in zip(valid_zones, preds)}
