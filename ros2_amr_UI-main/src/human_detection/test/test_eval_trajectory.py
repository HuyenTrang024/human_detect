"""Smoke test công cụ đo sai số quỹ đạo (không cần ROS)."""

import csv
import random

from human_detection.tools.eval_trajectory import evaluate, read_frames


def write_walk(path, seconds=12.0, fps=10, noise=0.03, seed=0):
    rnd = random.Random(seed)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["t", "track_id", "x", "y", "std"])
        for i in range(int(seconds * fps)):
            t = i / fps
            w.writerow([f"{t:.3f}", 1, f"{3.0 + 0.4 * t + rnd.gauss(0, noise):.4f}",
                        f"{-1.0 + 0.2 * t + rnd.gauss(0, noise):.4f}", 0.05])


def test_straight_walk_has_small_error_and_reasonable_coverage(tmp_path):
    p = tmp_path / "walk.csv"
    write_walk(p)
    errs, cover = evaluate(read_frames([str(p)]), horizon=2.0, step=0.25, min_hits=5, lost_sec=1.0,
                           accel_std=0.5, init_vel_std=2.0, tol=0.15, max_gap=0.5)
    assert errs, "không có cặp dự đoán/thực tế"
    far = errs[2.0]
    assert sum(far) / len(far) < 0.3            # đi thẳng đều, sai số sau 2 s phải nhỏ
    assert sum(cover[2.0]) / len(cover[2.0]) > 0.8


def test_gap_in_track_does_not_pair_across_the_gap(tmp_path):
    p = tmp_path / "gap.csv"
    with open(p, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["t", "track_id", "x", "y", "std"])
        for i in range(30):                              # 3 s có người, rồi mất 5 s, rồi xuất hiện lại ở chỗ rất khác
            w.writerow([f"{i / 10:.3f}", 1, 2.0, 0.0, 0.05])
        for i in range(80, 110):
            w.writerow([f"{i / 10:.3f}", 1, 9.0, 5.0, 0.05])
    errs, _ = evaluate(read_frames([str(p)]), 2.0, 0.25, 5, 1.0, 1.0, 2.0, 0.15, 0.5)
    assert all(e < 0.5 for v in errs.values() for e in v)   # nếu ghép qua chỗ đứt thì sai số sẽ là vài mét
