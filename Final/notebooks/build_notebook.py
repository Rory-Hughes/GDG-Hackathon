"""Script to generate notebooks/smart_parking_local.ipynb cleanly."""
from pathlib import Path
import nbformat as nbf

nb = nbf.v4.new_notebook()

cells = [
    nbf.v4.new_markdown_cell(
        "# Local Smart Parking & Illegal Parking Detection\n\n"
        "This notebook runs **100% locally** (inspired by the Kaggle parking-spot CNN notebook, upgraded with local polygon zones, "
        "vehicle detection/tracking, dwell-time violation filtering, privacy blurring, and local authority report generation).\n\n"
        "### Workflow\n"
        "1. Generate or load local parking lot image/video & `data/zones.json`\n"
        "2. Visualize mapped parking slots, handicapped bays, no-parking zones, and fire lanes\n"
        "3. Run local vehicle detection (`synthetic_cv` for the built-in demo or `yolo` for real CCTV/images)\n"
        "4. Evaluate occupancy, dwell-time illegal parking, and privacy blurring\n"
        "5. Inspect the saved local authority report (`data/reports/violations.json`)"
    ),
    nbf.v4.new_code_cell(
        "import sys\n"
        "from pathlib import Path\n\n"
        "# Ensure project root is on sys.path\n"
        "ROOT = Path.cwd().parent if Path.cwd().name == 'notebooks' else Path.cwd()\n"
        "if str(ROOT) not in sys.path:\n"
        "    sys.path.insert(0, str(ROOT))\n\n"
        "import cv2\n"
        "import matplotlib.pyplot as plt\n"
        "import pandas as pd\n\n"
        "from parking_ai.sample_data import ensure_local_demo_assets\n"
        "from parking_ai.zones import load_zones\n"
        "from parking_ai.detector import ParkingDetector\n"
        "from parking_ai.violations import ParkingMonitor, load_violations\n\n"
        "print('Project root:', ROOT)"
    ),
    nbf.v4.new_markdown_cell("## 1. Load Local Demo Assets & Mapped Zones"),
    nbf.v4.new_code_cell(
        "DATA_DIR = ROOT / 'data'\n"
        "assets = ensure_local_demo_assets(DATA_DIR)\n"
        "zones = load_zones(assets['zones'])\n"
        "print(f'Loaded {len(zones)} mapped zones from {assets[\"zones\"]}')\n\n"
        "img = cv2.imread(str(assets['image']))\n"
        "plt.figure(figsize=(11, 6))\n"
        "plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))\n"
        "plt.title('Local Sample Parking Lot')\n"
        "plt.axis('off')\n"
        "plt.show()"
    ),
    nbf.v4.new_markdown_cell(
        "## 2. Run Vehicle Detection & Occupancy + Violation Logic\n"
        "Switch `backend='yolo'` and `model_path='yolo11n.pt'` when running on real CCTV or Kaggle parking lot photos."
    ),
    nbf.v4.new_code_cell(
        "detector = ParkingDetector(backend='synthetic_cv', conf=0.25)\n"
        "monitor = ParkingMonitor(\n"
        "    zones=zones,\n"
        "    dwell_threshold_sec=2.0,\n"
        "    privacy_blur=True,\n"
        "    evidence_dir=DATA_DIR / 'evidence',\n"
        "    reports_path=DATA_DIR / 'reports' / 'violations.json',\n"
        ")\n\n"
        "detections = detector.detect(img, use_tracker=False)\n"
        "result = monitor.process_frame(img, detections, current_time_sec=3.0)\n\n"
        "print('Open slots:', result['empty_slots'], '| Occupied:', result['occupied_slots'])\n"
        "print('Active violations:', len(result['active_violations']))\n\n"
        "plt.figure(figsize=(11, 6))\n"
        "plt.imshow(cv2.cvtColor(result['annotated_frame'], cv2.COLOR_BGR2RGB))\n"
        "plt.title('Annotated Occupancy, Privacy Blur & Violations')\n"
        "plt.axis('off')\n"
        "plt.show()"
    ),
    nbf.v4.new_markdown_cell("## 3. Process Local Video with Dwell-Time Filtering\nPassing traffic is ignored while stationary violators trigger local evidence capture."),
    nbf.v4.new_code_cell(
        "cap = cv2.VideoCapture(str(assets['video']))\n"
        "fps = cap.get(cv2.CAP_PROP_FPS) or 15.0\n"
        "frame_idx = 0\n"
        "video_monitor = ParkingMonitor(\n"
        "    zones=zones,\n"
        "    dwell_threshold_sec=2.0,\n"
        "    privacy_blur=True,\n"
        "    evidence_dir=DATA_DIR / 'evidence',\n"
        "    reports_path=DATA_DIR / 'reports' / 'violations.json',\n"
        ")\n\n"
        "while cap.isOpened():\n"
        "    ok, frame = cap.read()\n"
        "    if not ok:\n"
        "        break\n"
        "    dets = detector.detect(frame, use_tracker=True)\n"
        "    last = video_monitor.process_frame(frame, dets, current_time_sec=frame_idx / fps)\n"
        "    frame_idx += 1\n"
        "cap.release()\n"
        "print(f'Processed {frame_idx} frames.')"
    ),
    nbf.v4.new_markdown_cell("## 4. Inspect Local Authority Violation Reports"),
    nbf.v4.new_code_cell(
        "records = load_violations(DATA_DIR / 'reports' / 'violations.json')\n"
        "df = pd.DataFrame([vars(r) for r in records])\n"
        "df[['violation_id', 'timestamp', 'violation_type', 'zone_id', 'dwell_seconds', 'status']].head(10)"
    ),
]

nb["cells"] = cells
out_path = Path("notebooks/smart_parking_local.ipynb")
out_path.parent.mkdir(parents=True, exist_ok=True)
with out_path.open("w", encoding="utf-8") as f:
    nbf.write(nb, f)
print(f"Generated {out_path}")
