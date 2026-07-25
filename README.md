# Football Match Analyzer

Automated computer vision pipeline that detects players, referees and the ball in football (soccer) match footage, tracks them across frames, assigns each player to a team, estimates ball speed, and detects kick events. A full write-up of the approach is in `docs/football_analysis_research_paper.docx`.

## What it does

- Detects players, goalkeepers, referees and the ball using a YOLOv8 model fine-tuned on the Roboflow "football-players-detection" dataset (663 images).
- Tracks players and referees across frames with ByteTrack, keeping a consistent ID per person.
- Interpolates missing ball detections and smooths the ball's trajectory with a Kalman filter.
- Estimates ball speed in km/h, assuming a 68m pitch width visible in frame.
- Assigns each player to one of two teams using KMeans clustering on jersey color.
- Assigns ball possession per frame using distance-to-feet, ball height and ball speed checks (to avoid false positives on passes and crosses).
- Detects kick events from possession transitions and displays them, along with team colors and ball speed, on the output video.

## Project structure

```
football-match-analyzer/
├── main.py                     # pipeline entry point
├── yolo_interference.py        # standalone YOLO inference sanity check
├── trackers/                   # detection + ByteTrack + speed estimation + drawing
├── team_assigner/              # jersey-color KMeans team assignment
├── player_ball_assigner/       # per-frame possession assignment
├── kick_detector/               # possession-transition kick detection
├── utils/                       # bbox math, video read/write helpers
├── models/                      # best.pt / last.pt (trained) and yolov8n.pt (base)
├── training/                    # dataset README + YOLOv5 training notebook
├── development_analysis/        # KMeans jersey-color exploration notebook
├── docs/                        # research paper (.docx)
├── input_videos/                # put your source match clip here (not tracked in git)
├── output_videos/                # annotated output is written here (not tracked in git)
└── stubs/                        # cached tracking results for faster re-runs (not tracked in git)
```

`input_videos/`, `output_videos/` and `stubs/` ship as empty folders (with a `.gitkeep`) since match footage, rendered output and the tracking cache are large binary files that don't belong in version control. See `.gitignore`.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate   # on Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Usage

1. Drop your match clip into `input_videos/` and update the filename in `main.py` (`read_video("input_videos/your_clip.mp4")`).
2. Run:
   ```bash
   python main.py
   ```
3. The annotated video is written to `output_videos/output_video.avi`.

The first run detects and tracks every frame from scratch and caches the result to `stubs/track_stubs.pkl`. Subsequent runs reuse that cache (`read_from_stub=True` in `main.py`) unless you delete it or point to a new stub path.

## Notes on the trained model

`models/best.pt` and `models/last.pt` were produced by fine-tuning YOLOv8 for 100 epochs (image size 640, batch size 16) on the Roboflow dataset referenced in `training/football-players-detection-1/README.roboflow.txt`. `models/yolov8n.pt` is the untrained base checkpoint, kept for reference.

## Paper

`docs/football_analysis_research_paper.docx` — "Building an Automated Football Match Analysis System Using Computer Vision", Nehal Deepak Nemade, October 2025.
