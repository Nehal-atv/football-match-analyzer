# About This Paper

This folder contains "Building an Automated Football Match Analysis System Using Computer Vision," written by Nehal Deepak Nemade in October 2025. The paper discusses regarding the full pipeline built in this repository, from the YOLOv8 detector and the ByteTrack based tracking, through K means jersey color clustering for team assignment, Kalman filtered ball speed estimation, and the rule based possession and kick detection logic, and it is meant to be read as a companion to the code rather than a standalone academic exercise.

## What it covers

The paper is organized into eleven sections: an abstract and introduction, data and model training (the 663 image Roboflow dataset and the 100 epoch YOLOv8 training run), a system architecture section with a module breakdown table, detection and tracking, ball speed estimation with the full formula, team assignment, player ball possession assignment, kick event detection, visualisation, and a discussion of limitations before the conclusion. Table 1 in Section 3 maps each module in the paper directly onto a file in this repository, tracker.py, team_assigner.py, player_ball_assigner.py, kick_detector.py and ball_filter.py, so the paper can be read section by section alongside the actual code without much translation needed.

## A note on references

This paper does not include a formal references section, and that is a deliberate choice rather than an oversight. It documents original engineering work carried out on this specific codebase, so every claim in it, the 68 metre pitch width assumption, the 35 km/h dribble speed cutoff, the 10 frame kick cooldown, is backed directly by the implementation sitting in this repository, rather than by external literature that needs to be cited. The tools and libraries it relies on, YOLOv8 through Ultralytics, ByteTrack through the supervision library, K means clustering through scikit-learn, and OpenCV for video handling and the Kalman filter, are named directly in the body of the paper itself. If this paper is ever shared somewhere more formal, such as arXiv or ResearchGate, adding a short bibliography for these tools and the Roboflow dataset would be a reasonable addition, though it is not required for the paper to be read and understood on its own.

## Files in this folder

- `football_analysis_research_paper.docx`, the paper itself.

For the code the paper describes, see the project root and its `README.md`.
