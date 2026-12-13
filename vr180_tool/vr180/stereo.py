"""左右画像の連結とプレビュー."""

from __future__ import annotations

import cv2
import numpy as np

__all__ = [
    "make_sbs",
    "anaglyph",
    "overview",
    "disparity_advice",
    "vertical_advice",
    "COMFORT_LIMIT_DEG",
    "VERTICAL_LIMIT_DEG",
]

# 快適に見られる視差の目安 [deg]。IPD 65mm で約 1.1m の距離に相当する。
COMFORT_LIMIT_DEG = 3.0
# 縦視差はこのくらいまでに収めたい [deg]
VERTICAL_LIMIT_DEG = 0.2


def make_sbs(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    """左目・右目画像を横に連結して VR180 の SBS 画像にする。"""
    if left.shape != right.shape:
        raise ValueError(f"左右の画像サイズが違います: {left.shape} vs {right.shape}")
    return np.hstack([left, right])


def anaglyph(left: np.ndarray, right: np.ndarray, scale: float = 1.0) -> np.ndarray:
    """赤シアンのアナグリフを作る。位置合わせの目視確認用。

    赤メガネなしでも、縦方向のずれ (= 疲れる原因) は色の分離として見える。
    """
    if scale != 1.0:
        size = (int(left.shape[1] * scale), int(left.shape[0] * scale))
        left = cv2.resize(left, size, interpolation=cv2.INTER_AREA)
        right = cv2.resize(right, size, interpolation=cv2.INTER_AREA)
    out = right.copy()  # B, G を右目から
    out[:, :, 2] = left[:, :, 2]  # R を左目から
    return out


def overview(img, scores=None, yaw: float = 0.0, width: int = 1600) -> np.ndarray:
    """360 度全体の俯瞰図。どの ``--yaw`` を使うか決めるための下見用。

    30 度ごとの目盛りと、いま切り出される 180 度の範囲を描く。``scores``
    (``align.scan_directions`` の結果) を渡すと、方向ごとの立体の出やすさも
    帯グラフで重ねる。
    """
    h = width // 2
    view = cv2.resize(img, (width, h), interpolation=cv2.INTER_AREA)
    bar_h = 0 if scores is None else 96
    canvas = np.zeros((h + bar_h, width, 3), dtype=np.uint8)
    canvas[:h] = view

    def x_of(deg: float) -> int:
        return int(round((deg + 180.0) / 360.0 * width)) % width

    # いま切り出される 180 度 (= yaw +-90) を明るく、外側を暗くする
    deg = (np.arange(width) + 0.5) / width * 360.0 - 180.0
    outside = np.abs((deg - yaw + 180.0) % 360.0 - 180.0) > 90.0
    canvas[:h][:, outside] = (canvas[:h][:, outside] * 0.45).astype(np.uint8)

    for deg in range(-180, 180, 30):
        x = x_of(deg)
        cv2.line(canvas, (x, 0), (x, h), (90, 90, 90), 1)
        cv2.putText(canvas, f"{deg:+d}", (x + 4, 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
    for edge in (yaw - 90.0, yaw + 90.0):
        cv2.line(canvas, (x_of(edge), 0), (x_of(edge), h), (0, 255, 255), 2)
    cv2.putText(canvas, f"yaw {yaw:+.0f}", (x_of(yaw) - 40, h - 14),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2, cv2.LINE_AA)

    if scores:
        colors = {
            "good": (80, 200, 80),
            "excess": (40, 150, 240),
            "weak": (120, 120, 120),
            "none": (60, 60, 60),
        }
        step = 360.0 / len(scores)
        for s in scores:
            x0, x1 = x_of(s.yaw - step / 2), x_of(s.yaw + step / 2)
            if x1 <= x0:
                x1 = width
            level = min(1.0, s.spread / COMFORT_LIMIT_DEG)
            bh = max(2, int(round((bar_h - 26) * level)))
            cv2.rectangle(canvas, (x0 + 1, h + bar_h - bh), (x1 - 1, h + bar_h),
                          colors[s.grade], -1)
        cv2.putText(canvas, "parallax: green=good  orange=too much  gray=too little",
                    (8, h + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (220, 220, 220), 1,
                    cv2.LINE_AA)
    return canvas


def disparity_advice(disparity_pct: dict[str, float]) -> list[str]:
    """視差の統計から、見やすさについての注意を組み立てる。"""
    msgs: list[str] = []
    if not disparity_pct:
        return msgs
    worst = max(abs(disparity_pct.get("5", 0.0)), abs(disparity_pct.get("95", 0.0)))
    if worst > COMFORT_LIMIT_DEG:
        msgs.append(
            f"視差が最大 {worst:.2f} deg あります (目安 {COMFORT_LIMIT_DEG:.1f} deg)。"
            "近すぎる被写体が入っているか、2 枚の間隔が広すぎます。"
        )
    if worst < 0.05:
        msgs.append(
            "視差がほとんどありません。立体に見えない可能性があります "
            "(視点がずれていない / 遠景しか写っていない)。"
        )
    return msgs


def vertical_advice(vertical_pct: dict[str, float]) -> list[str]:
    """補正後に残った縦視差についての注意。縦視差は横視差と違って害しかない。"""
    if not vertical_pct:
        return []
    worst = max(abs(vertical_pct.get("5", 0.0)), abs(vertical_pct.get("95", 0.0)))
    if worst <= VERTICAL_LIMIT_DEG:
        return []
    return [
        f"縦視差が最大 {worst:.2f} deg 残っています (目安 {VERTICAL_LIMIT_DEG:.1f} deg)。"
        "2 枚の間に前後の移動や被写体の動きがあると、剛体の補正では取り切れません。"
        "アナグリフで確認してください。"
    ]
