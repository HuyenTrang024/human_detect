"""
Đo sai số dự đoán quỹ đạo của IMM (tracking/imm_predictor.py) trên dữ liệu đã ghi, để chỉnh accel_std /
init_vel_std / horizon_sec bằng số liệu thay vì đoán. Không cần ROS.

Dữ liệu: CSV do trajectory_node ghi khi đặt tham số `log_csv_path`, cột `t, track_id, x, y, std`
(mỗi dòng là một quan sát; các người cùng một frame có cùng `t`).

    python -m human_detection.tools.eval_trajectory --data quan_sat.csv
    python -m human_detection.tools.eval_trajectory --data a.csv b.csv --sweep 0.3 0.6 1.0 2.0
    # tham số mặc định = mặc định của IMMParams. --imm-meas range_bearing chỉ đúng khi CSV ở hệ camera (camera ở gốc)

Cách tính: tại mỗi frame có quỹ đạo, với mỗi điểm dự đoán sau h giây, tìm quan sát THẬT của cùng track_id
ở thời điểm t + h (sai lệch thời gian cho phép --tol) và đo khoảng cách. In theo từng mốc h:
    sai số trung bình, p90, và "độ phủ": tỉ lệ vị trí thật nằm trong vòng bán kính 2,448 x sigma
    quanh điểm dự đoán. Với sai số Gauss 2 chiều, bán kính này phủ 95% xác suất, nên độ phủ thấp hơn
    nhiều = sigma đang bị đánh giá THẤP (nguy hiểm vì nguy cơ va chạm tin vào sigma), cao hơn nhiều
    = quá thận trọng.
Chỉ so các cặp nằm trong cùng một đoạn quan sát liên tục của track (không vượt qua chỗ mất người).
Sai số ADE/FDE ở đây là trung bình trên các mốc / riêng mốc xa nhất.
"""

from __future__ import annotations

import argparse
import bisect
import csv
import math
import time
from collections import defaultdict
from typing import Dict, List, Sequence, Tuple

from ..tracking.imm_predictor import IMMParams, IMMTrajectoryPredictor
from ..tracking.types import Observation

R95_2D = 2.448          # bán kính phủ 95% của phân bố Gauss 2 chiều đẳng hướng, tính theo sigma


def read_frames(paths: Sequence[str]) -> List[Tuple[List[Tuple[float, List[Observation]]], dict]]:
    """Mỗi file -> (danh sách (stamp, quan sát của frame đó) theo thời gian, bảng tra {id: ([t], [(x,y)])})."""
    out = []
    for path in paths:
        by_t: Dict[float, List[Observation]] = defaultdict(list)
        with open(path, newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                t = float(r["t"])
                by_t[t].append(Observation(int(float(r["track_id"])), float(r["x"]), float(r["y"]),
                                           float(r["std"])))
        frames = sorted(by_t.items())
        lookup: Dict[int, Tuple[List[float], List[Tuple[float, float]]]] = defaultdict(lambda: ([], []))
        for t, obs in frames:
            for o in obs:
                lookup[o.track_id][0].append(t)
                lookup[o.track_id][1].append((o.x, o.y))
        out.append((frames, lookup))
    return out


def evaluate(datasets, horizon: float, step: float, min_hits: int, lost_sec: float, accel_std: float,
             init_vel_std: float, tol: float, max_gap: float, imm: "IMMParams | None" = None,
             moving: "Dict | None" = None, moving_speed: float = 0.3):
    """Trả {t_dự_đoán: ([sai số], [có nằm trong 95% không])}.
    imm: tham số IMM đầy đủ; None = mặc định với accel_std cho CV và CT. moving: dict rỗng truyền vào thì được điền
    {h: ([sai số], [phủ])} chỉ của lúc người đang đi (tốc độ ước lượng > moving_speed)."""
    errs: Dict[float, List[float]] = defaultdict(list)
    cover: Dict[float, List[float]] = defaultdict(list)
    if imm is None:
        imm = IMMParams(cv_accel_std=accel_std, ct_accel_std=accel_std)
    for frames, lookup in datasets:
        pred = IMMTrajectoryPredictor(horizon_sec=horizon, step_sec=step, min_hits=min_hits, lost_sec=lost_sec,
                                      init_vel_std=init_vel_std, params=imm)
        for stamp, obs in frames:
            for tr in pred.update(stamp, obs):
                if tr.coasting:                       # frame này không thấy người: chỉ đánh giá khi có quan sát
                    continue
                ts, pts = lookup[tr.track_id]
                for p in tr.future:
                    target = stamp + p.t
                    j = bisect.bisect_left(ts, target)
                    cands = [k for k in (j - 1, j) if 0 <= k < len(ts) and abs(ts[k] - target) <= tol]
                    if not cands:
                        continue
                    k = min(cands, key=lambda c: abs(ts[c] - target))
                    # bỏ cặp nếu giữa stamp và target track bị đứt quá max_gap (đã mất người rồi xuất hiện lại)
                    i0 = bisect.bisect_left(ts, stamp)
                    if any(ts[m + 1] - ts[m] > max_gap for m in range(i0, k)):
                        continue
                    e = math.hypot(pts[k][0] - (p.x), pts[k][1] - (p.y))
                    c = 1.0 if e <= R95_2D * p.sigma else 0.0
                    errs[round(p.t, 6)].append(e)
                    cover[round(p.t, 6)].append(c)
                    if moving is not None and tr.speed > moving_speed:
                        me, mc = moving.setdefault(round(p.t, 6), ([], []))
                        me.append(e)
                        mc.append(c)
    return errs, cover


def percentile(values: Sequence[float], q: float) -> float:
    v = sorted(values)
    return v[min(len(v) - 1, int(math.ceil(q * len(v))) - 1)] if v else float("nan")


def report(errs, cover, unit: str) -> None:
    allv: List[float] = []
    for h in sorted(errs):
        e = errs[h]
        allv += e
        print(f"  sau {h:4.2f}s: sai số TB {sum(e) / len(e):7.3f} {unit}, p90 {percentile(e, 0.9):7.3f} {unit}, "
              f"độ phủ 95% {100 * sum(cover[h]) / len(cover[h]):3.0f}%  (n={len(e)})")
    if allv:
        last = errs[max(errs)]
        print(f"  ADE={sum(allv) / len(allv):.3f} {unit}   FDE={sum(last) / len(last):.3f} {unit}")
    else:
        print("  (không có cặp dự đoán/thực tế nào: dữ liệu quá ngắn, hoặc --tol quá nhỏ)")


def main() -> None:
    ap = argparse.ArgumentParser(description="Sai số dự đoán quỹ đạo trên dữ liệu đã ghi")
    ap.add_argument("--data", nargs="+", required=True, help="một hay nhiều file CSV (t,track_id,x,y,std)")
    ap.add_argument("--horizon", type=float, default=2.0)
    ap.add_argument("--step", type=float, default=0.25)
    ap.add_argument("--min-hits", type=int, default=5)
    ap.add_argument("--lost-sec", type=float, default=1.0)
    ap.add_argument("--accel-std", type=float, default=IMMParams.cv_accel_std, help="m/s^1.5, cho CV và CT")
    ap.add_argument("--init-vel-std", type=float, default=2.0, help="m/s")
    ap.add_argument("--tol", type=float, default=0.15, help="sai lệch thời gian tối đa khi ghép quan sát thật (giây)")
    ap.add_argument("--max-gap", type=float, default=0.5, help="khoảng đứt quan sát tối đa trong một cặp (giây)")
    ap.add_argument("--sweep", type=float, nargs="*", help="thử nhiều giá trị accel-std")
    ap.add_argument("--moving-speed", type=float, default=0.3, help="tốc độ (m/s) coi là đang đi, cho bảng tổng hợp")
    ap.add_argument("--imm-meas", choices=("range_bearing", "xy"), default=IMMParams.measurement)
    ap.add_argument("--imm-modes", nargs="+", default=["CV", "CA", "CT"])
    ap.add_argument("--imm-stay", type=float, default=IMMParams.mode_stay_prob, help="xác suất ở lại mô hình sau 1/30 s")
    ap.add_argument("--ca-jerk", type=float, default=IMMParams.ca_jerk_std)
    ap.add_argument("--ct-turn", type=float, default=IMMParams.ct_turn_std)
    args = ap.parse_args()

    unit, init_vel = "m", args.init_vel_std
    datasets = read_frames(args.data)
    n_obs = sum(len(o) for frames, _ in datasets for _, o in frames)
    print(f"{len(args.data)} file, {n_obs} quan sát")
    summary = []
    for accel in (args.sweep or [args.accel_std]):
        imm = IMMParams(cv_accel_std=accel, ct_accel_std=accel, ca_jerk_std=args.ca_jerk, ct_turn_std=args.ct_turn,
                        mode_stay_prob=args.imm_stay, measurement=args.imm_meas, modes=tuple(args.imm_modes))
        print(f"\n[IMM {'/'.join(args.imm_modes)}, do {args.imm_meas}] accel_std = {accel}  jerk = {args.ca_jerk}  "
              f"turn = {args.ct_turn}  o lai = {args.imm_stay}  init_vel_std = {init_vel}")
        moving: Dict = {}
        t0 = time.perf_counter()
        errs, cover = evaluate(datasets, args.horizon, args.step, args.min_hits, args.lost_sec, accel, init_vel,
                               args.tol, args.max_gap, imm, moving=moving, moving_speed=args.moving_speed)
        secs = time.perf_counter() - t0
        report(errs, cover, unit)
        if errs:
            summary.append((accel, _summ(errs, cover), _summ(moving, None), secs))
    if len(summary) > 1:
        print_summary(summary, unit, args.moving_speed)


def _summ(errs, cover):
    """(ADE, FDE, độ phủ tại mốc xa nhất %, số mẫu tại mốc xa nhất) từ {h: [sai số]} hoặc {h: ([sai số], [phủ])}."""
    if not errs:
        return None
    if cover is None:
        cover = {h: v[1] for h, v in errs.items()}
        errs = {h: v[0] for h, v in errs.items()}
    allv = [e for h in errs for e in errs[h]]
    hmax = max(errs)
    last = errs[hmax]
    return (sum(allv) / len(allv), sum(last) / len(last), 100 * sum(cover[hmax]) / len(cover[hmax]), len(last))


def print_summary(summary, unit: str, moving_speed: float) -> None:
    print("\n" + "=" * 78)
    print(f"BANG TONG HOP (FDE / do phu tai moc xa nhat; 'di' = toc do > {moving_speed} m/s)")
    print("=" * 78)
    print(f"  {'accel':>6} {'ADE':>8} {'FDE':>8} {'phu95':>6} | {'ADE di':>8} {'FDE di':>8} {'phu95 di':>9} "
          f"{'n di':>6} | {'thoi gian':>9}")
    for a, s, m, t in summary:
        line = f"  {a:>6} {s[0]:>8.3f} {s[1]:>8.3f} {s[2]:>5.0f}% | "
        line += (f"{m[0]:>8.3f} {m[1]:>8.3f} {m[2]:>8.1f}% {m[3]:>6} | " if m
                 else f"{'(khong co doan dang di)':>34} | ")
        print(line + f"{t:>8.1f}s")
    print(f"  don vi: {unit}. Do phu 95% tot ~90-97%: thap hon = sigma qua nho (qua tu tin), cao hon = qua than trong.")


if __name__ == "__main__":
    main()
