import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from utils import get_centre_of_bbox, measure_distance

class PlayerBallAssigner:
    def __init__(self):
        self.max_player_ball_distance = 70
        # if the ball is faster than 35 km/h it's a pass or a shot, not a dribble,
        # so a player shouldn't get possession just because they're standing near the line of fire
        self.max_dribble_speed = 35.0

    def assign_ball_to_player(self, players, ball_bbox, ball_speed):
        ball_position = get_centre_of_bbox(ball_bbox)

        # a ball flying at 80 km/h over a player's head shouldn't be read as them having control of it
        if ball_speed > self.max_dribble_speed:
            return -1

        # small bounding box height usually means the ball is airborne, so skip assignment
        ball_height = abs(ball_bbox[3] - ball_bbox[1])
        if ball_height < 10:
            return -1

        minimum_distance = 99999
        assigned_player = -1

        for player_id, player in players.items():
            player_bbox = player['bbox']

            # distance is measured to the player's feet, since that's what's actually touching the ball
            foot_x = (player_bbox[0] + player_bbox[2]) // 2
            foot_y = player_bbox[3]
            player_feet = (foot_x, foot_y)

            distance = measure_distance(player_feet, ball_position)

            # if the ball sits above the player's waist in the frame, they're not dribbling it,
            # even if it visually looks close, so skip them
            ball_y = ball_position[1]
            if ball_y < (player_bbox[1] + player_bbox[3]) / 2:
                continue

            # the smaller the ball looks, the less confident the distance reading is,
            # so tighten the threshold as ball_height drops
            height_penalty = max(0, 20 - ball_height)
            effective_threshold = self.max_player_ball_distance - height_penalty

            if distance < effective_threshold:
                if distance < minimum_distance:
                    minimum_distance = distance
                    assigned_player = player_id

        return assigned_player
