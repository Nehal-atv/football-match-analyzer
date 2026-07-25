class KickDetector:
    def __init__(self):
        self.prev_has_ball = {}
        self.kick_events = []
        self.last_kick_frame = -1
        self.kick_cooldown = 10  # roughly half a second at 24fps

    def detect_kicks(self, players, ball_speed, frame_num):
        # skip detection for a few frames right after a kick, so the same kick
        # doesn't get counted twice in a crowded scene
        if self.last_kick_frame != -1 and (frame_num - self.last_kick_frame) < self.kick_cooldown:
            for player_id, pdata in players.items():
                self.prev_has_ball[player_id] = pdata.get("has_ball", False)
            return

        for player_id, pdata in players.items():
            current_has_ball = pdata.get("has_ball", False)
            prev_has = self.prev_has_ball.get(player_id, False)

            # a kick is: player had the ball, now doesn't, and the ball is moving fast enough
            # that this is a strike and not just the ball rolling to a stop at their feet
            if prev_has and not current_has_ball and ball_speed > 10:

                event = {
                    "frame": frame_num,
                    "player_id": player_id,
                    "power": ball_speed
                }
                self.kick_events.append(event)
                self.last_kick_frame = frame_num

                # break after the first match so two players losing the ball in the same
                # frame doesn't get logged as two separate kicks
                self.prev_has_ball[player_id] = current_has_ball
                break

            self.prev_has_ball[player_id] = current_has_ball

    def get_kick_events(self):
        return self.kick_events
