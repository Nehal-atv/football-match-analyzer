from ultralytics import YOLO
import supervision as sv
import pickle
import os
import numpy as np
import pandas as pd
import sys
import cv2
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from utils.bbox_utils import *
from .ball_filter import BallFilter




class Tracker:
    def __init__(self, model_path):
        self.model = YOLO(model_path)
        self.tracker = sv.ByteTrack()

    def interpolate_ball_positions(self, ball_positions):
        ball_positions = [x.get(1,{}).get('bbox',[])for x in ball_positions]
        df_ball_positions = pd.DataFrame(ball_positions, columns = ['x1', 'y1', 'x2', 'y2'])

        df_ball_positions = df_ball_positions.interpolate()
        df_ball_positions = df_ball_positions.bfill()

        ball_positions = [{1: {'bbox':x}}for x in df_ball_positions.to_numpy().tolist()]

        return ball_positions

    def detect_frames(self, frames):
        batch_size = 20
        detections = []
        for i in range(0, len(frames), batch_size):
            detections_batch = self.model.predict(frames[i:i + batch_size], conf=0.1)
            detections += detections_batch
        return detections

    def get_object_tracks(self, frames, read_from_stub=False, stub_path=None):

        if read_from_stub == True and stub_path is not None and os.path.exists(stub_path):
            with open(stub_path, 'rb') as f:
                tracks = pickle.load(f)
            return tracks

        detections = self.detect_frames(frames)

        tracks={
            "players": [],
            "referees": [],
            "ball": []
        }

        for frame_num, detection in enumerate(detections):
            cls_names = detection.names
            cls_names_inv = {v:k for k,v in cls_names.items()}

            detection_supervision = sv.Detections.from_ultralytics(detection)

            # goalkeepers get folded into the player class here, since for team assignment
            # and possession a keeper is just another player on the pitch
            for object_ind , class_id in enumerate(detection_supervision.class_id):
                if cls_names[class_id] == 'goalkeeper':
                    detection_supervision.class_id[object_ind] = cls_names_inv['player']

            detection_with_tracks = self.tracker.update_with_detections(detection_supervision)

            tracks["players"].append({})
            tracks["referees"].append({})
            tracks["ball"].append({})

            for frame_detection in detection_with_tracks:
                bbox = frame_detection[0].tolist()
                cls_id = frame_detection[3]
                track_id = frame_detection[4]

                if cls_id == cls_names_inv["player"]:
                    tracks["players"][frame_num][track_id] = {'bbox':bbox}

                if cls_id == cls_names_inv["referee"]:
                    tracks["referees"][frame_num][track_id] = {'bbox':bbox}


            for frame_detection in detection_supervision:
                bbox = frame_detection[0].tolist()
                cls_id = frame_detection[3]
                track_id = frame_detection[4]

                if cls_id == cls_names_inv["ball"]:
                    tracks["ball"][frame_num][1] = {'bbox':bbox}

        if stub_path is not None:
            with open(stub_path, 'wb') as f:
                pickle.dump(tracks, f)

        return tracks

    def draw_ellipse(self, frame, bbox, color, track_id):
        x1, y1, x2, y2 = bbox
        cx = int((x1 + x2) / 2)
        cy = int(y2)

        axis_x = int((x2 - x1) / 2)
        axis_y = int((x2 - x1) / 6)

        # clamp so cv2 doesn't choke on a zero or negative axis
        axis_x = max(axis_x, 1)
        axis_y = max(axis_y, 1)

        cv2.ellipse(
            frame,
            (cx, cy),
            (axis_x, axis_y),
            0,
            0, 360,
            color,
            -1
        )

        cv2.putText(
            frame,
            str(track_id),
            (cx - 10, cy - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            2
        )

        return frame


    def draw_triangle(self, frame, bbox, color, track_id):
        if bbox is None or len(bbox) != 4:
            return frame

        x1, y1, x2, y2 = bbox
        x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)

        cx = (x1 + x2) // 2
        cy = y1

        pts = [
            (cx, cy - 20),
            (cx - 10, cy),
            (cx + 10, cy)
        ]

        pts = np.array(pts, dtype=np.int32)

        cv2.fillPoly(frame, [pts], color)

        return frame


    def draw_annotations(self, video_frames, tracks, ball_speeds=None, kick_events=None):

        output_video_frames = []
        for frame_num, frame in enumerate(video_frames):
            frame = frame.copy()

            player_dict = tracks["players"][frame_num]
            referee_dict = tracks["referees"][frame_num]
            ball_dict = tracks["ball"][frame_num]

            for track_id, player in player_dict.items():
                # falls back to red if a team color hasn't been assigned yet
                color = player.get('team_color', (0, 0, 255))
                frame = self.draw_ellipse(frame, player['bbox'],(0,0,255), track_id)

                if player.get('has_ball', False):
                    frame = self.draw_triangle(frame, player['bbox'], (0,0,255), track_id)

            for track_id, referee in referee_dict.items():
                frame = self.draw_ellipse(frame, referee['bbox'],(0,255,255), track_id)

            for track_id, ball in ball_dict.items():
                frame = self.draw_triangle(frame, ball['bbox'], (0,255,0), track_id)

                if ball_speeds:
                    v = ball_speeds[frame_num]
                    x1, y1 = int(ball['bbox'][0]), int(ball['bbox'][1])
                    cv2.putText(frame,
                                f"{int(v)} km/h",
                                (int(x1), int(y1) - 25),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                0.6,
                                (0,0,0),
                                2)

            if kick_events:
                y_offset = 50
                for i, event in enumerate(kick_events):
                    if event["frame"] <= frame_num <= event["display_until"]:
                        y = y_offset + i * 40
                        text = f"Player {int(event['player_id'])} – Kick: {int(event['power'])} km/h"

                        # drawing the text twice, a black shadow behind and white on top,
                        # so it stays readable over any background
                        cv2.putText(frame,
                                    text,
                                    (52, y+2),
                                    cv2.FONT_HERSHEY_SIMPLEX,
                                    1.0,
                                    (0, 0, 0),
                                    4,
                                    cv2.LINE_AA)

                        cv2.putText(frame,
                                    text,
                                    (50, y),
                                    cv2.FONT_HERSHEY_SIMPLEX,
                                    1.0,
                                    (255, 255, 255),
                                    2,
                                    cv2.LINE_AA)

            output_video_frames.append(frame)

        return output_video_frames


    def estimate_shot_speeds(self, ball_tracks, fps=24.0, meters_per_pixel=0.025):
        speeds_kmh = []
        prev_center = None
        ball_filter = BallFilter()

        for frame_dict in ball_tracks:
            ball_entry = frame_dict.get(1)
            if not ball_entry:
                speeds_kmh.append(0.0)
                prev_center = None
                continue

            center = get_centre_of_bbox(ball_entry['bbox'])

            x, y = ball_filter.update(center[0], center[1])
            center = (x, y)

            if prev_center is None:
                speeds_kmh.append(0.0)
            else:
                dx = center[0] - prev_center[0]
                dy = center[1] - prev_center[1]
                pixel_dist = (dx**2 + dy**2) ** 0.5
                dist_m = pixel_dist * meters_per_pixel
                speed = dist_m * fps * 3.6
                speeds_kmh.append(speed)

            prev_center = center

        return speeds_kmh
