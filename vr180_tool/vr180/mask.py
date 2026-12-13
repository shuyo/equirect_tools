"""VR180 の SBS 画像の端を黒塗り・ぼかし・単眼化する (違和感の軽減を試すための実験機能).

基線長を広げると、片眼画像の端のほうで両眼の像が大きく食い違い、脳が融合
できない領域ができる。端を落とす (black / blur)、または両眼を同じ絵に
そろえる (mono) ことでそれが和らぐかを試す。

角度の規約は equirect.py と同じ。片眼画像は N x N で lon, lat とも [-90, +90]。

- inner  : 左目の右端 (lon=+90) と右目の左端 (lon=-90)。SBS の中央の継ぎ目側。
- outer  : 左目の左端 (lon=-90) と右目の右端 (lon=+90)。SBS の外側。
- top / bottom : 両眼の上端 (lat=+90) / 下端 (lat=-90)。

注意: ビューアでは両眼の画像が同じ球面に貼られるので、inner だけを落とすと
「右を向いたとき左目だけ黒い」という **左右非対称** な見え方になる。
inner と outer を同じ幅で落とすと左右対称になる。

mono は inner だけに効く。左目の右端を右目の同じ方向の絵に、右目の左端を
左目の同じ方向の絵に差し替える (鼻梁で隠れる側を、見えている側の目で補う形)。
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

__all__ = ["MaskSpec", "edge_alpha", "apply_to_eye", "apply_to_sbs"]

_STRIP = 512  # 合成を行単位で分割して、巨大画像でもメモリを抑える


@dataclass(frozen=True)
class MaskSpec:
    """どの端を何度ぶん、どう処理するか。

    各幅は「端から何度までを完全に処理するか」[deg]。その内側に ``feather`` 度の
    なだらかな移行帯が付く (境目が線として目立たないように)。
    """

    inner: float = 0.0
    outer: float = 0.0
    top: float = 0.0
    bottom: float = 0.0
    feather: float = 10.0
    mode: str = "blur"  # "black" | "blur" | "mono"
    blur: float = 2.0  # ぼかしの強さ (ガウスの sigma) [deg]
    dim: float = 0.0  # blur のとき、処理範囲をどれだけ暗くするか (0..1)

    def __post_init__(self):
        if self.mode not in ("black", "blur", "mono"):
            raise ValueError(f"mode は black / blur / mono のどれかです: {self.mode!r}")
        for name in ("inner", "outer", "top", "bottom", "feather", "blur"):
            if getattr(self, name) < 0:
                raise ValueError(f"{name} は 0 以上にしてください")
        if not 0.0 <= self.dim <= 1.0:
            raise ValueError("dim は 0〜1 にしてください")
        if self.mode == "mono":
            if self.outer or self.top or self.bottom:
                raise ValueError("mono で指定できるのは inner だけです")
            # 90 を超えると左右の移行帯が正面で重なり、両眼の絵が入れ替わってしまう
            if self.inner + self.feather > 90.0:
                raise ValueError("mono では inner + feather を 90 度以下にしてください")

    @property
    def active(self) -> bool:
        return any(w > 0 for w in (self.inner, self.outer, self.top, self.bottom))

    def tag(self) -> str:
        """出力ファイル名に入れる短い識別子 (例: ``in20-tb15-blur2``)。"""
        parts = []
        if self.inner and self.inner == self.outer:
            parts.append(f"side{self.inner:g}")
        else:
            if self.inner:
                parts.append(f"in{self.inner:g}")
            if self.outer:
                parts.append(f"out{self.outer:g}")
        if self.top and self.top == self.bottom:
            parts.append(f"tb{self.top:g}")
        else:
            if self.top:
                parts.append(f"top{self.top:g}")
            if self.bottom:
                parts.append(f"bot{self.bottom:g}")
        if self.mode == "mono":
            # 移行帯の幅が二重像の出かたを左右するので名前に残す
            parts += ["mono", f"f{self.feather:g}"]
        else:
            parts.append("black" if self.mode == "black" else f"blur{self.blur:g}")
        if self.mode == "blur" and self.dim:
            parts.append(f"dim{self.dim:g}")
        return "-".join(parts)


def _ramp(dist: np.ndarray, width: float, feather: float) -> np.ndarray:
    """端からの距離 ``dist`` [deg] → 処理の強さ 0..1。

    ``dist <= width`` で 1、``width + feather`` で 0 まで smoothstep で下がる。
    """
    if width <= 0:
        return np.zeros_like(dist)
    if feather <= 0:
        return (dist <= width).astype(np.float32)
    t = np.clip((width + feather - dist) / feather, 0.0, 1.0)
    return (t * t * (3.0 - 2.0 * t)).astype(np.float32)


def edge_alpha(n: int, left: float, right: float, top: float, bottom: float,
               feather: float) -> tuple[np.ndarray, np.ndarray]:
    """片眼 (n x n) の処理の強さを、列方向と行方向の 1 次元配列で返す。

    2 次元の強さは ``max(col[None, :], row[:, None])``。分離できるので
    巨大な画像でも 2 次元配列を丸ごと作らずに済む。
    """
    # 画素中心の、先頭側の端からの角度 [deg]。列なら左端から、行なら上端から。
    from_start = (np.arange(n, dtype=np.float32) + 0.5) / n * 180.0
    from_end = 180.0 - from_start
    col = np.maximum(_ramp(from_start, left, feather), _ramp(from_end, right, feather))
    row = np.maximum(_ramp(from_start, top, feather), _ramp(from_end, bottom, feather))
    return col, row


def _blurred(eye: np.ndarray, sigma_deg: float) -> np.ndarray:
    """角度で指定した強さのぼかし。縮小してからぼかすので巨大画像でも速い。"""
    n = eye.shape[0]
    sigma_px = sigma_deg * n / 180.0
    if sigma_px < 0.5:
        return eye.copy()
    scale = max(1.0, sigma_px / 4.0)
    small_n = max(8, int(round(n / scale)))
    small = cv2.resize(eye, (small_n, small_n), interpolation=cv2.INTER_AREA)
    small = cv2.GaussianBlur(small, (0, 0), sigma_px * small_n / n)
    return cv2.resize(small, (eye.shape[1], n), interpolation=cv2.INTER_LINEAR)


def apply_to_eye(eye: np.ndarray, spec: MaskSpec, left: float, right: float,
                 other: np.ndarray | None = None) -> np.ndarray:
    """片眼画像に、左右の端の幅 ``left`` / ``right`` [deg] と上下の指定を適用する。

    ``other`` は反対の目の画像 (mono のときだけ使う)。
    """
    n = eye.shape[0]
    if eye.shape[1] != n:
        raise ValueError(f"片眼画像は正方形のはずです: {eye.shape[1]}x{n}")
    col, row = edge_alpha(n, left, right, spec.top, spec.bottom, spec.feather)
    if not (col.any() or row.any()):
        return eye.copy()

    if spec.mode == "black":
        fill = None
    elif spec.mode == "mono":
        if other is None:
            raise ValueError("mono には反対の目の画像が必要です")
        fill = other
    else:
        fill = _blurred(eye, spec.blur)
    dim = spec.dim if spec.mode == "blur" else 0.0

    out = np.empty_like(eye)
    for y0 in range(0, n, _STRIP):
        y1 = min(n, y0 + _STRIP)
        a = np.maximum(col[None, :], row[y0:y1, None])[:, :, None]
        src = eye[y0:y1].astype(np.float32)
        if fill is None:
            mixed = src * (1.0 - a)
        else:
            f = fill[y0:y1].astype(np.float32) * (1.0 - dim)
            mixed = src * (1.0 - a) + f * a
        out[y0:y1] = np.clip(mixed + 0.5, 0, 255).astype(np.uint8)
    return out


def apply_to_sbs(sbs: np.ndarray, spec: MaskSpec) -> np.ndarray:
    """左右連結 (2N x N) の VR180 画像に適用する。"""
    h, w = sbs.shape[:2]
    if w != 2 * h:
        raise ValueError(f"VR180 SBS は 2:1 のはずです: {w}x{h}")
    n = h
    eye_l, eye_r = sbs[:, :n], sbs[:, n:]
    left = apply_to_eye(eye_l, spec, left=spec.outer, right=spec.inner, other=eye_r)
    right = apply_to_eye(eye_r, spec, left=spec.inner, right=spec.outer, other=eye_l)
    return np.hstack([left, right])
