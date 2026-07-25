from utils import read_video, save_video
from trackers import Tracker
import cv2
from team_assigner import TeamAssigner
from player_ball_assigner import PlayerBallAssigner
from kick_detector import KickDetector

def get_video_fps(path):
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 24.0
    cap.release()
    return fps

def main():
    video_frames = read_video("input_videos/08fd33_4.mp4")

    fps = get_video_fps("input_videos/08fd33_4.mp4")
    frame_h, frame_w = video_frames[0].shape[:2]
    # pitch is roughly 105m long and 68m wide, so this only holds if the full width is visible in frame
    meters_per_pixel = 68.0 / float(frame_w)

    tracker = Tracker(model_path="models/best.pt")

    tracks = tracker.get_object_tracks(video_frames,
                                       read_from_stub=True,
                                       stub_path="stubs/track_stubs.pkl")

    tracks["ball"] = tracker.interpolate_ball_positions(tracks["ball"])

    # need ball speed before assigning possession, so a fast ball flying past a player
    # doesn't get wrongly counted as them having control of it
    ball_speeds = tracker.estimate_shot_speeds(tracks["ball"], fps=fps, meters_per_pixel=meters_per_pixel)

    team_assigner = TeamAssigner()
    team_assigner.assign_team_color(video_frames[0], tracks["players"][0])

    for frame_num, player_track in enumerate(tracks["players"]):
        for player_id, track in player_track.items():
            team = team_assigner.get_player_team(video_frames[frame_num], track['bbox'], player_id)
            tracks["players"][frame_num][player_id]['team'] = team
            team_idx = int(team)
            team_color = tuple(int(c) for c in team_assigner.team_colors.get(team_idx, (0, 0, 0)))
            tracks["players"][frame_num][player_id]['team_color'] = team_color

    player_ball_assigner = PlayerBallAssigner()

    for frame_num, player_track in enumerate(tracks["players"]):
        for player_id, track in player_track.items():
            ball_bbox = tracks["ball"][frame_num][1]['bbox']
            current_ball_speed = ball_speeds[frame_num] if frame_num < len(ball_speeds) else 0.0

            # passing speed in so the assigner can filter out flyovers, since standing near a fast
            # moving ball isn't the same as having it
            assigned_player = player_ball_assigner.assign_ball_to_player(
                player_track,
                ball_bbox,
                current_ball_speed
            )

            if assigned_player != -1:
                tracks["players"][frame_num][assigned_player]['has_ball'] = True

    kick_detector = KickDetector()
    for frame_num, player_track in enumerate(tracks["players"]):
        ball_speed = ball_speeds[frame_num]
        kick_detector.detect_kicks(player_track, ball_speed, frame_num)

    kick_events = kick_detector.get_kick_events()

    for event in kick_events:
        event["display_until"] = event["frame"] + int(fps * 2)

    output_video_frames = tracker.draw_annotations(video_frames, tracks, ball_speeds, kick_events)

    save_video(output_video_frames, "output_videos/output_video.avi")

if __name__ == "__main__":
    main()
