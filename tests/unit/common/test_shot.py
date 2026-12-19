"""Black-box tests for ``RimShotTracker``.

Each test feeds one frame per ball position and checks the shots that come out.
"""

import numpy as np
import pytest
import supervision as sv

from sports.common.shot import RimShotTracker, Shot

FPS = 30
# Rim and net box: the rim line is y=400 and the centre is x=330.
RIM = sv.Detections(xyxy=np.array([[300, 400, 360, 460]], dtype=float))
# A shot dropping in from the upper left. It reaches the rim on the last position.
ARC_TO_RIM = [(240, 300), (270, 330), (300, 360), (330, 390)]
THROUGH_NET = [(330, 425), (330, 445), (330, 520)]
# Two seconds without a ball, longer than the tracker watches the rim.
NO_BALL = [None] * (2 * FPS)


def ball_at(position, half_width=18, half_height=18) -> sv.Detections:
    if position is None:
        return sv.Detections.empty()
    x, y = position
    box = [x - half_width, y - half_height, x + half_width, y + half_height]
    return sv.Detections(xyxy=np.array([box], dtype=float))


def play(path, fps=FPS, rim=RIM, **ball_size) -> list[Shot]:
    tracker = RimShotTracker()
    shots = [
        tracker.update(ball_at(position, **ball_size), rim, i / fps)
        for i, position in enumerate(path)
    ]
    return [shot for shot in [*shots, tracker.finish()] if shot]


def test_ball_dropping_through_the_net_is_made_at_the_time_it_reached_the_rim():
    assert play(ARC_TO_RIM + THROUGH_NET) == [Shot(timestamp=3 / FPS, made=True)]


@pytest.mark.parametrize(
    "after_rim",
    [
        pytest.param([(300, 350), (260, 340), (220, 380)], id="bounces-up-off-rim"),
        pytest.param([], id="ball-lost-at-rim"),
        pytest.param([(330, 430)], id="one-stray-sighting-below-rim"),
    ],
)
def test_ball_not_seen_dropping_through_is_missed(after_rim):
    shots = play(ARC_TO_RIM + after_rim + NO_BALL)
    assert [shot.made for shot in shots] == [False]


def test_airball_beside_the_rim_is_missed():
    airball = [(180, 300), (210, 330), (240, 360), (270, 390), (280, 440), (290, 500)]
    assert [shot.made for shot in play(airball + NO_BALL)] == [False]


def test_ball_that_never_rises_above_the_rim_is_not_a_shot():
    dribble = [(330, 520 + 40 * (i % 2)) for i in range(3 * FPS)]
    assert play(dribble) == []


def test_high_rim_bounce_counts_as_one_shot():
    up = [(320, 390 - 6 * i) for i in range(1, 27)]
    assert len(play(ARC_TO_RIM + up + up[::-1] + NO_BALL)) == 1


def test_two_shots_in_a_row_are_both_found():
    shot = ARC_TO_RIM + THROUGH_NET + NO_BALL
    assert [s.made for s in play(shot + shot)] == [True, True]


def test_flat_box_is_not_a_ball():
    assert play(ARC_TO_RIM + THROUGH_NET, half_height=6) == []


def test_sliver_of_a_ball_below_the_rim_does_not_count_as_made():
    assert [s.made for s in play(ARC_TO_RIM + THROUGH_NET, half_width=6)] == [False]


def test_video_ending_at_the_rim_still_reports_the_shot():
    assert [shot.made for shot in play(ARC_TO_RIM)] == [False]


def test_rim_hidden_after_first_frame_is_remembered():
    tracker = RimShotTracker()
    path = ARC_TO_RIM + THROUGH_NET
    shots = [
        tracker.update(ball_at(p), RIM if i == 0 else sv.Detections.empty(), i / FPS)
        for i, p in enumerate(path)
    ]
    assert [shot.made for shot in shots if shot] == [True]


def test_no_rim_yields_no_shot():
    assert play(ARC_TO_RIM + THROUGH_NET, rim=sv.Detections.empty()) == []


def test_second_hoop_does_not_replace_the_one_being_followed():
    far = np.array([[900, 100, 960, 160]], dtype=float)
    both = sv.Detections(
        xyxy=np.vstack([far, RIM.xyxy]), confidence=np.array([0.99, 0.5])
    )
    tracker = RimShotTracker()
    tracker.update(sv.Detections.empty(), RIM, 0.0)
    shots = [
        tracker.update(ball_at(p), both, 1 + i / FPS)
        for i, p in enumerate(ARC_TO_RIM + THROUGH_NET)
    ]
    assert [shot.made for shot in shots if shot] == [True]


@pytest.mark.parametrize("fps", [15, 60])
def test_frame_rate_does_not_change_the_result(fps):
    """The same 0.4 s drop through the net, sampled at different rates."""
    path = [(330, 300 + 500 * i / fps) for i in range(int(0.4 * fps) + 1)]
    assert [shot.made for shot in play(path, fps=fps)] == [True]
