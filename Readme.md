# Parking Lot Tracker

Build a local dashboard that replays a 28-second public parking clip beside a cartoon lot map. Process the clip with YOLO before judging. As the video plays, the map shows which of six monitored stalls are available or occupied, along with the total monitored capacity.

## Run the demo

From the project directory on Windows, use Python 3.13 and open `http://127.0.0.1:5000` after starting Flask.

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe flask_app/app.py
```

The cropped MP4 and YOLO results are included. Once Flask is installed, playback works offline. The original footage plays on the left while the animated map on the right displays stall occupancy only. During judging, scrub to 5 seconds to see A5 available, then to 14 seconds to see A2 available as well.

## Regenerate the YOLO results

Use the same crop and stall calibration in `data/stalls.json`. The analyzer samples the clip twice per second and writes `shared/static/replay.json`. The first run downloads the pretrained `yolo11n-obb.pt` weights.

```powershell
.\.venv\Scripts\python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements-vision.txt
.\.venv\Scripts\python.exe analyze_clip.py
```

To recreate the checked-in clip, download the 1080p MP4 and save it as `source.mp4` outside this repository. Use FFmpeg with the following crop. [1080p download](https://videos.pexels.com/video-files/5587732/5587732-hd_1920_1080_30fps.mp4)

```powershell
ffmpeg -i path/to/source.mp4 -an -vf 'crop=384:304:1080:284' -c:v libx264 -pix_fmt yuv420p -movflags +faststart shared/static/lot.mp4
```

Footage by Oleh Shtohryn. [Aerial Footage of a Parking Lot](https://www.pexels.com/video/aerial-footage-of-a-parking-lot-5587732/) · [Pexels license](https://www.pexels.com/license/)

Flask layout and base styles adapted from the [Hackathon UI Kit](https://github.com/Kiruthika162003/hackathon-ui-kit). Inference uses [Ultralytics YOLO11n-OBB](https://docs.ultralytics.com/tasks/obb/).

## Build the demo

1. **Use one clip and mark six stalls.** Use Oleh Shtohryn’s aerial parking footage. I checked the 1080p clip and found two vehicles leaving stalls in the same row. Crop a `384 × 304` region starting at `(1080, 284)` to frame that row and its aisle. Save the crop as a local H.264 MP4. Mark the six right-hand stalls with four corners each and assign stable IDs `A1` through `A6`. [Pexels source](https://www.pexels.com/video/aerial-footage-of-a-parking-lot-5587732/) · [1080p MP4](https://videos.pexels.com/video-files/5587732/5587732-hd_1920_1080_30fps.mp4)
2. **Run YOLO on two still frames per second.** The Python analyzer reads the cropped MP4 with OpenCV and loads the aerial `yolo11n-obb.pt` model once on CPU. It keeps small and large vehicle detections at confidence `0.25` or higher. A stall is occupied when a vehicle box’s center falls inside its polygon. The first sample sets the initial state. Two consecutive samples confirm each change. [YOLO oriented boxes](https://docs.ultralytics.com/tasks/obb/) · [OpenCV point-in-polygon check](https://docs.opencv.org/4.x/dc/d48/tutorial_point_polygon_test.html)
3. **Connect the replay to the kit’s Flask page.** Keep the kit’s layout and styling. Replace the generic form with the video, six labeled CSS stalls, and three counters for **Available**, **Occupied**, and **Total capacity**. Show a cartoon car in occupied stalls and use text alongside color. The vision script writes `replay.json` with ordered `spotIds` and timestamped `samples`, each containing `timeSec` and `occupiedIds`. Flask serves the video and JSON locally. The browser uses the latest sample at or before the video’s current time, including after a seek, and derives all counts from that sample. Label the page **Recorded demo** and show a loading or error message if the replay data is unavailable. [Hackathon UI Kit](https://github.com/Kiruthika162003/hackathon-ui-kit)

## Two-hour schedule

| Time | Deliverable |
|---|---|
| 0–15 min | Start Flask, download and crop the clip, and verify YOLO detects parked cars on one frame. |
| 15–50 min | Split the work. Vision marks stalls and generates JSON. UI builds the cartoon lot against a two-sample fixture using the agreed JSON shape. |
| 50–85 min | Connect the real output, check both departures, and adjust polygons if cars in the aisle trigger a stall. |
| 85–120 min | Rehearse from a fresh browser tab with Wi-Fi off. Keep the working MP4 and matching JSON together for judging. |

## Done when

- A judge can play, pause, and scrub the clip. At least one visible departure changes the correct stall to **Available** and updates both counts.
- Manually check all six stalls at three timestamps, including before and after a departure. Confirm an aisle-only vehicle leaves the counts unchanged and **available + occupied = 6** throughout.
- Prioritize the working replay over visual polish. Keep camera setup, model training, automatic stall mapping, and deployment outside this build.
