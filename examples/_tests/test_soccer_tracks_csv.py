"""Tests for optional CSV export of tracked player coordinates."""

import __future__

import ast
import csv
import io
from enum import Enum
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
MAIN = ROOT / "examples/soccer/main.py"


class FakeDetections:
    def __init__(self, tracker_ids, xy):
        self.tracker_id = None if tracker_ids is None else np.array(tracker_ids)
        self._xy = np.asarray(xy, dtype=float)

    @classmethod
    def from_ultralytics(cls, result):
        return result

    def get_anchors_coordinates(self, anchor):
        return self._xy


def load_tracking_namespace(detections_by_frame, frames):
    class FakeModel:
        def to(self, device):
            return self

        def __call__(self, frame, imgsz, verbose):
            return [detections_by_frame[int(frame.flat[0])]]

    class FakeTracker:
        def __init__(self, minimum_consecutive_frames):
            pass

        def update_with_detections(self, detections):
            return detections

    sv = SimpleNamespace(
        Position=SimpleNamespace(BOTTOM_CENTER="bottom_center"),
        Detections=SimpleNamespace(from_ultralytics=FakeDetections.from_ultralytics),
        ByteTrack=FakeTracker,
        get_video_frames_generator=lambda source_path: iter(frames),
    )
    tree = ast.parse(MAIN.read_text())
    functions = [
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef)
        and node.name in {"write_track_rows", "run_player_tracking"}
    ]
    assert len(functions) == 2
    module = ast.Module(body=functions, type_ignores=[])
    env = {
        "csv": csv,
        "np": np,
        "sv": sv,
        "YOLO": lambda path: FakeModel(),
        "PLAYER_DETECTION_MODEL_PATH": "unused",
        "ELLIPSE_ANNOTATOR": SimpleNamespace(annotate=lambda frame, detections: frame),
        "ELLIPSE_LABEL_ANNOTATOR": SimpleNamespace(
            annotate=lambda frame, detections, labels=None: frame
        ),
    }
    exec(  # noqa: S102
        compile(module, str(MAIN), "exec", flags=__future__.annotations.compiler_flag),
        env,
    )
    return env


def test_tracks_csv_writes_rows_for_each_tracked_player(tmp_path):
    frames = [np.full((2, 2, 3), index, dtype=np.uint8) for index in range(3)]
    detections = [
        FakeDetections([1, 5], [[10.5, 20.0], [30.25, 40.75]]),
        FakeDetections([], np.empty((0, 2))),
        FakeDetections([1], [[11.0, 21.0]]),
    ]
    env = load_tracking_namespace(detections, frames)
    output = tmp_path / "tracks.csv"

    annotated = list(
        env["run_player_tracking"](
            source_video_path="video.mp4", device="cpu", tracks_csv=str(output)
        )
    )

    assert len(annotated) == len(frames)
    with output.open(newline="") as file:
        rows = list(csv.reader(file))
    assert rows == [
        ["frame", "track_id", "x", "y"],
        ["0", "1", "10.5", "20.0"],
        ["0", "5", "30.25", "40.75"],
        ["2", "1", "11.0", "21.0"],
    ]


def test_run_player_tracking_without_tracks_csv(tmp_path):
    frames = [np.zeros((2, 2, 3), dtype=np.uint8)]
    detections = [FakeDetections([1], [[5.0, 6.0]])]
    env = load_tracking_namespace(detections, frames)

    annotated = list(
        env["run_player_tracking"](source_video_path="video.mp4", device="cpu")
    )

    assert len(annotated) == 1
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize(
    ("tracker_ids", "xy", "expected"),
    [
        ([7, None], [[1.0, 2.0], [3.0, 4.0]], [["0", "7", "1.0", "2.0"]]),
        (None, [[1.0, 2.0]], []),
        ([], np.empty((0, 2)), []),
    ],
)
def test_write_track_rows_skips_missing_tracker_ids(tracker_ids, xy, expected):
    env = load_tracking_namespace([], [])
    stream = io.StringIO()
    writer = csv.writer(stream)
    env["write_track_rows"](writer, 0, FakeDetections(tracker_ids, xy))
    assert list(csv.reader(io.StringIO(stream.getvalue()))) == expected


def test_main_only_accepts_tracks_csv_in_player_tracking():
    captured = {}

    def fake_run_player_tracking(**kwargs):
        captured.update(kwargs)
        return iter(())

    class Sink:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    tree = ast.parse(MAIN.read_text())
    nodes = [
        node
        for node in tree.body
        if (isinstance(node, ast.ClassDef) and node.name == "Mode")
        or (isinstance(node, ast.FunctionDef) and node.name == "main")
    ]
    assert len(nodes) == 2
    env = {
        "Enum": Enum,
        "sv": SimpleNamespace(
            VideoInfo=SimpleNamespace(from_video_path=lambda path: object()),
            VideoSink=lambda path, info: Sink(),
        ),
        "cv2": SimpleNamespace(destroyAllWindows=lambda: None),
        "run_player_tracking": fake_run_player_tracking,
    }
    exec(  # noqa: S102
        compile(
            ast.Module(body=nodes, type_ignores=[]),
            str(MAIN),
            "exec",
            flags=__future__.annotations.compiler_flag,
        ),
        env,
    )

    with pytest.raises(ValueError, match="PLAYER_TRACKING"):
        env["main"](
            "video.mp4", "out.mp4", "cpu", env["Mode"].PLAYER_DETECTION, "tracks.csv"
        )

    env["main"](
        "video.mp4", "out.mp4", "cpu", env["Mode"].PLAYER_TRACKING, "tracks.csv"
    )
    assert captured["tracks_csv"] == "tracks.csv"
