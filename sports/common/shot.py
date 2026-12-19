from collections import deque
from dataclasses import dataclass

import numpy as np
import supervision as sv

# Distances are in rim boxes and times in seconds, so the same values work for any
# resolution, camera distance or frame rate.
HIGH_ABOVE_RIM = 1.0  # a shot is first seen this many rim heights over the rim line
HIGH_SIDE_LIMIT = 4.0  # and at most this many rim widths to the side
MAX_FALL_SECONDS = 1.0  # from there it reaches the rim within this time
RIM_SIDE_LIMIT = 1.5  # wider than the rim, so close airballs count as shots
BOUNCE_ABOVE_RIM = 0.3  # back this many rim heights over the rim line is a bounce
WATCH_SECONDS = 1.5  # how long to look for the ball below the rim
UNDER_NET = 1.0  # how many rim heights under the rim box still count as below
MADE_SIGHTINGS = 2  # one sighting below the rim can be a stray detection
COOLDOWN_SECONDS = 2.0  # a rim bounce can come down on the rim again
MIN_BALL_WIDTH = 0.3  # in rim widths, narrower is only a slice of a ball
MIN_BALL_ASPECT = 0.5  # height over width, flatter is not a ball


@dataclass(frozen=True)
class Shot:
    """
    A finished shot.

    Attributes:
        timestamp (float): When the ball reached the rim, in seconds.
        made (bool): True for a make, False for a miss.
    """

    timestamp: float
    made: bool


class RimShotTracker:
    """
    Finds basketball shots and calls them made or missed from ball and rim boxes only.

    A shot is the ball coming down from above the rim to rim level. It is made when the
    ball is then seen below the rim, and missed when it bounces up or is not seen there.
    The ball has to come from well above the rim, so low layups are not found.

    Attributes:
        rim_boxes (deque): Recent rim boxes. Their median steadies the rim position.
    """

    def __init__(self, rim_buffer_size: int = 30):
        self.rim_boxes = deque(maxlen=rim_buffer_size)
        self._last_high: float | None = None
        self._shot_time: float | None = None
        self._watching = False
        self._sightings = 0

    def update(
        self, ball: sv.Detections, rim: sv.Detections, timestamp: float
    ) -> Shot | None:
        """
        Processes one frame.

        Args:
            ball (sv.Detections): The frame's ball detections.
            rim (sv.Detections): The frame's rim detections, with boxes around the rim
                and net.
            timestamp (float): The frame's time in seconds.

        Returns:
            Shot | None: The shot decided on this frame, if any.
        """
        self._update_rim(rim)
        if not self.rim_boxes:
            return None

        left, top, right, bottom = np.median(self.rim_boxes, axis=0)
        width, height = right - left, bottom - top
        bounced = below_rim = False

        for x1, y1, x2, y2 in ball.xyxy:
            if y2 - y1 < MIN_BALL_ASPECT * (x2 - x1):
                continue
            x, y = (x1 + x2) / 2, (y1 + y2) / 2
            side = abs(x - (left + right) / 2) / width

            if (
                self._watching
                and y <= top - BOUNCE_ABOVE_RIM * height
                and side <= RIM_SIDE_LIMIT
            ):
                bounced = True

            if y <= top - HIGH_ABOVE_RIM * height and side <= HIGH_SIDE_LIMIT:
                self._last_high = timestamp
            elif (
                y2 >= top
                and y <= bottom
                and side <= RIM_SIDE_LIMIT
                and self._can_start(timestamp)
            ):
                self._shot_time = timestamp
                self._watching = True
                self._sightings = 0
                self._last_high = None

            if (
                left <= x <= right
                and y1 >= top
                and y <= bottom + UNDER_NET * height
                and x2 - x1 >= MIN_BALL_WIDTH * width
            ):
                below_rim = True

        if not self._watching:
            return None
        self._sightings += below_rim
        if bounced:
            return self._finish_shot(made=False)
        if self._sightings >= MADE_SIGHTINGS:
            return self._finish_shot(made=True)
        if timestamp - self._shot_time >= WATCH_SECONDS:
            return self._finish_shot(made=False)
        return None

    def finish(self) -> Shot | None:
        """
        Call when the video ends. A shot still at the rim counts as missed.

        Returns:
            Shot | None: The unfinished shot, if any.
        """
        return self._finish_shot(made=False) if self._watching else None

    def _finish_shot(self, made: bool) -> Shot:
        self._watching = False
        return Shot(timestamp=self._shot_time, made=made)

    def _can_start(self, timestamp: float) -> bool:
        fell = (
            self._last_high is not None
            and timestamp - self._last_high <= MAX_FALL_SECONDS
        )
        cooled_down = (
            self._shot_time is None or timestamp - self._shot_time >= COOLDOWN_SECONDS
        )
        return fell and cooled_down and not self._watching

    def _update_rim(self, rim: sv.Detections) -> None:
        if len(rim) == 0:
            return
        if self.rim_boxes:
            # With two rims in view, stay on the one already being followed.
            current = np.median(self.rim_boxes, axis=0)
            index = np.abs(rim.xyxy[:, :2] - current[:2]).sum(axis=1).argmin()
        else:
            index = 0 if rim.confidence is None else rim.confidence.argmax()
        self.rim_boxes.append(rim.xyxy[index])
