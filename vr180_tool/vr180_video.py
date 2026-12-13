#!/usr/bin/env python
"""横にパンした 360 度動画から VR180 静止画を作る.

カメラを左右に動かしながら撮った 360 度動画の 2 フレームを左目・右目として
切り出し、180 度分を左右に連結する。

重要: 立体になるのは **カメラが並進した** ときだけ。三脚などで光学中心のまわりに
回しただけでは視差が生まれない。腕を伸ばして体の軸で回ると半径 r の円弧上を
動くので、相対角 dtheta に対して基線長はおよそ r*dtheta になる
(r=0.6m, 65mm 相当なら約 6.2 度)。

例::

    python vr180_video.py pan.mp4 --left 3.0 --right 3.4 --auto
    python vr180_video.py pan.mp4 --auto-frames --search-start 2 --search-end 8 --auto
"""

from __future__ import annotations

import argparse
import math
import os

import numpy as np

from vr180 import align, cliutil, meta, videoio


def _add_frame_args(p: argparse.ArgumentParser) -> None:
    g = p.add_argument_group("フレームの指定")
    g.add_argument("--left", type=float, default=None, metavar="SEC",
                   help="左目にするフレームの開始秒 (float)")
    g.add_argument("--right", type=float, default=None, metavar="SEC",
                   help="右目にするフレームの開始秒 (float)")
    g.add_argument("--left-frame", type=int, default=None, metavar="N",
                   help="左目にするフレーム番号")
    g.add_argument("--right-frame", type=int, default=None, metavar="N",
                   help="右目にするフレーム番号")
    g.add_argument("--exact-frame", action="store_true",
                   help="フレーム番号を厳密に復号して取り出す (遅い)")

    a = p.add_argument_group("フレームの自動選択")
    a.add_argument("--auto-frames", action="store_true",
                   help="基線長が目標に近く、ブレていないフレーム対を自動で選ぶ")
    a.add_argument("--search-start", type=float, default=0.0, metavar="SEC")
    a.add_argument("--search-end", type=float, default=None, metavar="SEC")
    a.add_argument("--search-step", type=int, default=2, metavar="N",
                   help="走査するフレーム間隔")
    a.add_argument("--target-baseline-deg", type=float, default=None, metavar="DEG",
                   help="目標とするフレーム間の相対角 [deg] (既定 6.0)")
    a.add_argument("--arm-radius", type=float, default=None, metavar="M",
                   help="旋回半径 [m]。--baseline-mm と組み合わせて目標角を決める")
    a.add_argument("--baseline-mm", type=float, default=65.0, metavar="MM",
                   help="狙う基線長 [mm] (既定 65 = 平均的な瞳孔間距離)")
    a.add_argument("--min-sharpness", type=float, default=0.5, metavar="RATIO",
                   help="許容するシャープネス (走査範囲の中央値に対する比)")


def _target_deg(args: argparse.Namespace) -> float:
    if args.target_baseline_deg is not None:
        return float(args.target_baseline_deg)
    if args.arm_radius:
        return math.degrees(args.baseline_mm / 1000.0 / args.arm_radius)
    return 6.0


def _pick_frames(path: str, args: argparse.Namespace, info: videoio.VideoInfo):
    """走査して (左フレーム番号, 右フレーム番号) を返す。

    相対角は **先頭フレームを基準にした直接推定** で求める。隣接フレームの
    差を積算すると、1 ステップごとの偏りが溜まって実際の数倍になってしまう
    (実素材で 0.8 deg の揺れが 3.2 deg に化けた)。
    """
    target = _target_deg(args)
    end = args.search_end if args.search_end is not None else info.duration
    print(f"フレーム走査      : {args.search_start:.2f}s - {end:.2f}s "
          f"(間隔 {args.search_step} frames, 目標相対角 {target:.2f} deg)")

    idxs: list[int] = []
    sharp: list[float] = []
    yaws: list[float] = []
    frames: list[np.ndarray] = []
    for idx, _t, small in videoio.scan_frames(
        path, args.search_start, end, args.search_step, 512, info
    ):
        idxs.append(idx)
        frames.append(small)
        sharp.append(align.sharpness(small, args.yaw, work_width=384))
        yaws.append(
            0.0 if not frames[:-1]
            else align.estimate_yaw_shift(frames[0], small, args.yaw, work_width=384)[0]
        )
    if len(idxs) < 2:
        raise SystemExit(
            "走査できたフレームが足りません。--search-start/--search-end を見直してください。"
        )

    sharp_arr = np.array(sharp)
    yaw_arr = np.array(yaws)
    ok = sharp_arr >= args.min_sharpness * float(np.median(sharp_arr))

    best = None
    for i in range(len(idxs)):
        if not ok[i]:
            continue
        for j in range(i + 1, len(idxs)):
            if not ok[j]:
                continue
            net = yaw_arr[j] - yaw_arr[i]
            # 行って戻ってくる区間は、見かけの相対角のわりに視点が動いていない
            path_len = float(np.abs(np.diff(yaw_arr[i : j + 1])).sum())
            if path_len > 1.8 * abs(net) + 1e-6:
                continue
            score = (abs(abs(net) - target), -(sharp_arr[i] + sharp_arr[j]))
            if best is None or score < best[0]:
                best = (score, i, j, abs(net))
    if best is None:
        raise SystemExit(
            "条件に合うフレーム対が見つかりませんでした。--min-sharpness を緩めてください。"
        )

    _score, i, j, coarse = best
    # 位相相関は視差の影響を受けるので、選んだ対だけ特徴点ベースで検算する
    fine = abs(align.estimate_alignment(frames[i], frames[j], args.yaw, work_width=512).yaw)
    radius = args.arm_radius or 0.6
    print(f"選んだフレーム    : {idxs[i]} / {idxs[j]} "
          f"(t={idxs[i] / info.fps:.3f}s / {idxs[j] / info.fps:.3f}s)")
    print(f"  相対角          : {fine:.2f} deg (走査時の概算 {coarse:.2f} deg) "
          f"→ 半径 {radius:.2f}m なら基線長 約 {radius * math.radians(fine) * 1000:.0f}mm")
    print(f"  再現するには    : --left-frame {idxs[i]} --right-frame {idxs[j]}")
    if fine < 0.5 * target:
        print(f"  ! このクリップのパン量では目標の {target:.2f} deg に届きません。"
              "基線長が足りず立体感が弱くなります。もっと大きく動かして撮り直すか、"
              "--target-baseline-deg を下げてください。")
    return idxs[i], idxs[j]


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        description="横にパンした 360 度動画から VR180 静止画を生成する",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("video", help="360 度動画 (equirectangular)")
    _add_frame_args(p)
    cliutil.add_geometry_args(p)
    cliutil.add_output_args(p)
    args = p.parse_args(argv)

    info = videoio.probe(args.video)
    print(f"入力              : {info.width}x{info.height} {info.fps:.3f}fps "
          f"{info.duration:.2f}s {info.n_frames}frames")

    by_time = args.left is not None or args.right is not None
    by_frame = args.left_frame is not None or args.right_frame is not None
    if args.auto_frames:
        if by_time or by_frame:
            p.error("--auto-frames とフレームの明示指定は同時に使えません")
        lf, rf = _pick_frames(args.video, args, info)
        args.left_frame, args.right_frame = lf, rf
        by_frame = True
    if by_time == by_frame:
        p.error("--left/--right (秒) か --left-frame/--right-frame のどちらかを指定してください")
    if by_time and (args.left is None or args.right is None):
        p.error("--left と --right は両方指定してください")
    if by_frame and (args.left_frame is None or args.right_frame is None):
        p.error("--left-frame と --right-frame は両方指定してください")

    kw = dict(info=info, exact=args.exact_frame)
    if by_time:
        img_a = videoio.extract_frame(args.video, time=args.left, **kw)
        img_b = videoio.extract_frame(args.video, time=args.right, **kw)
        tag = f"t{args.left:.3f}-{args.right:.3f}"
        label_a, label_b = f"t={args.left:.3f}s", f"t={args.right:.3f}s"
    else:
        img_a = videoio.extract_frame(args.video, frame=args.left_frame, **kw)
        img_b = videoio.extract_frame(args.video, frame=args.right_frame, **kw)
        tag = f"f{args.left_frame}-{args.right_frame}"
        label_a, label_b = f"frame {args.left_frame}", f"frame {args.right_frame}"

    if not args.auto:
        print("ヒント: パン撮影ではフレーム間に相対 yaw が付きます。"
              "--auto を付けると自動で打ち消します。")

    res = cliutil.build_vr180(img_a, img_b, args, label_a, label_b)
    stem, _ = os.path.splitext(args.video)
    out = args.output or f"{stem}_{tag}{meta.FILENAME_SUFFIX}.jpg"
    cliutil.write_outputs(res, args, out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
