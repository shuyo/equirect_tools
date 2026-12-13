"""正距円筒図法 (equirectangular) 画像の投影・回転・片眼切り出し.

座標の規約
----------
- 入力 360 度画像は shape (H, W, 3) の BGR uint8 で、W = 2*H を想定する。
- 列 x の経度   : lon = (x + 0.5) / W * 360 - 180   [deg]  (x=0 → 真後ろ, 中央列 → 正面 lon=0)
- 行 y の緯度   : lat = 90 - (y + 0.5) / H * 180    [deg]  (y=0 → 天頂)
- 経度は東回り (画像右方向) が正。

- 片眼画像 (half-equirectangular) は N x N で lon in [-90, +90], lat in [-90, +90] を覆う。
  列 u → lon_out = (u + 0.5) / N * 180 - 90 、 行 v → lat_out = 90 - (v + 0.5) / N * 180。

ベクトル表現は右手系 (x: 右/東, y: 上, z: 前) を使う::

    d = (cos(lat) sin(lon), sin(lat), cos(lat) cos(lon))
"""

from __future__ import annotations

import math

import cv2
import numpy as np

__all__ = [
    "load_equirect",
    "check_equirect",
    "lonlat_grid",
    "dir_from_lonlat",
    "lonlat_from_dir",
    "rotation_matrix",
    "sample_sphere",
    "hemisphere",
    "rotate_equirect",
    "band",
]

# 片眼画像が覆う水平/垂直の視野角 [deg]
HEMI_FOV = 180.0


def load_equirect(path: str) -> np.ndarray:
    """360 度画像を BGR uint8 で読み込む。2:1 から外れていたら警告する。"""
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        raise OSError(f"画像を読み込めませんでした: {path}")
    check_equirect(img, path)
    return img


def check_equirect(img: np.ndarray, label: str = "image") -> None:
    h, w = img.shape[:2]
    if abs(w - 2 * h) > max(2, 0.01 * w):
        import warnings

        warnings.warn(
            f"{label}: {w}x{h} は 2:1 ではありません。"
            "equirectangular 360 度画像を想定しています。",
            stacklevel=2,
        )


# --------------------------------------------------------------------------- #
# 座標変換
# --------------------------------------------------------------------------- #


def dir_from_lonlat(lon: np.ndarray, lat: np.ndarray) -> np.ndarray:
    """lon/lat [deg] → 単位方向ベクトル。戻り値 shape = lon.shape + (3,)。"""
    lo = np.deg2rad(lon)
    la = np.deg2rad(lat)
    cla = np.cos(la)
    return np.stack([cla * np.sin(lo), np.sin(la), cla * np.cos(lo)], axis=-1)


def lonlat_from_dir(d: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """単位方向ベクトル (..., 3) → lon/lat [deg]。"""
    x, y, z = d[..., 0], d[..., 1], d[..., 2]
    lon = np.rad2deg(np.arctan2(x, z))
    lat = np.rad2deg(np.arcsin(np.clip(y, -1.0, 1.0)))
    return lon, lat


def rotation_matrix(yaw: float, pitch: float, roll: float) -> np.ndarray:
    """``R = Ry(yaw) @ Rx(pitch) @ Rz(roll)``。

    出力画素の方向 ``d_out`` に対し ``d_src = R @ d_out`` が元画像で参照する方向。
    つまり roll → pitch → yaw の順に、出力座標系で適用される。

    - yaw   : 正で視線が東 (画像右) へ回る。正面の lon が +yaw になる。
    - pitch : 正で視線が上へ向く。正面の lat が +pitch になる
              (lon=±90 方向では垂直移動は起きない: dlat ≈ pitch*cos(lon))。
    - roll  : 正で画像の右側が上がる (dlat ≈ roll*sin(lon))。
    """
    cy, sy = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))
    cp, sp = math.cos(math.radians(pitch)), math.sin(math.radians(pitch))
    cr, sr = math.cos(math.radians(roll)), math.sin(math.radians(roll))
    ry = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]])
    rx = np.array([[1.0, 0.0, 0.0], [0.0, cp, sp], [0.0, -sp, cp]])
    rz = np.array([[cr, -sr, 0.0], [sr, cr, 0.0], [0.0, 0.0, 1.0]])
    return ry @ rx @ rz


def lonlat_grid(width: int, height: int, lon_span: float, lat_span: float) -> tuple[np.ndarray, np.ndarray]:
    """中心が (0, 0) で lon_span x lat_span [deg] を覆う画素中心の lon/lat 格子。"""
    u = (np.arange(width, dtype=np.float64) + 0.5) / width
    v = (np.arange(height, dtype=np.float64) + 0.5) / height
    lon = u * lon_span - lon_span / 2.0
    lat = lat_span / 2.0 - v * lat_span
    return np.meshgrid(lon, lat)


# --------------------------------------------------------------------------- #
# リサンプリング
# --------------------------------------------------------------------------- #

_WRAP_PAD = 8  # x 方向の循環パディング量 (継ぎ目の補間用)


def sample_sphere(
    img: np.ndarray,
    lon: np.ndarray,
    lat: np.ndarray,
    interp: int = cv2.INTER_LANCZOS4,
) -> np.ndarray:
    """equirect 画像から任意の lon/lat [deg] 格子をサンプリングする。"""
    h, w = img.shape[:2]
    padded = np.concatenate([img[:, -_WRAP_PAD:], img, img[:, :_WRAP_PAD]], axis=1)
    map_x = ((lon + 180.0) / 360.0 * w - 0.5) % w + _WRAP_PAD
    map_y = (90.0 - lat) / 180.0 * h - 0.5
    return cv2.remap(
        padded,
        map_x.astype(np.float32),
        map_y.astype(np.float32),
        interp,
        borderMode=cv2.BORDER_REPLICATE,
    )


def _rotate_lonlat(
    lon: np.ndarray, lat: np.ndarray, yaw: float, pitch: float, roll: float
) -> tuple[np.ndarray, np.ndarray]:
    if pitch == 0.0 and roll == 0.0:
        return lon + yaw, lat
    rot = rotation_matrix(yaw, pitch, roll)
    d = dir_from_lonlat(lon, lat)
    return lonlat_from_dir(d @ rot.T)


def hemisphere(
    img: np.ndarray,
    yaw: float = 0.0,
    pitch: float = 0.0,
    roll: float = 0.0,
    size: int | None = None,
    interp: int = cv2.INTER_LANCZOS4,
    rot: np.ndarray | None = None,
    lat_scale: float = 1.0,
) -> np.ndarray:
    """360 度画像から 180 度 x 180 度の片眼画像 (size x size) を切り出す。

    ``rot`` に 3x3 の回転行列を渡すと yaw/pitch/roll の代わりにそれを使う
    (複数の回転を厳密に合成したい場合)。

    ``lat_scale`` は回転の **前** に緯度へ掛ける係数。剛体回転では取り切れない
    緯度比例の縦ずれ (撮影位置の前後ドリフトなどによる) を均すための補正で、
    厳密な回転ではない。

    pitch/roll が 0 で size が入力高さに等しく、yaw が整数画素に対応する場合は
    補間なしの純粋なスライス (無劣化) になる。
    """
    h, w = img.shape[:2]
    n = int(size) if size else h

    if rot is None:
        shift = (90.0 + yaw) * w / 360.0
        if (
            pitch == 0.0
            and roll == 0.0
            and lat_scale == 1.0
            and n == h
            and abs(shift - round(shift)) < 1e-9
        ):
            idx = (np.arange(n) + int(round(shift))) % w
            return img[:, idx]

    lon, lat = lonlat_grid(n, n, HEMI_FOV, HEMI_FOV)
    if lat_scale != 1.0:
        lat = np.clip(lat * lat_scale, -90.0, 90.0)
    if rot is not None:
        d = dir_from_lonlat(lon, lat) @ np.asarray(rot).T
        lon, lat = lonlat_from_dir(d)
    else:
        lon, lat = _rotate_lonlat(lon, lat, yaw, pitch, roll)
    return sample_sphere(img, lon, lat, interp)


def rotate_equirect(
    img: np.ndarray,
    yaw: float = 0.0,
    pitch: float = 0.0,
    roll: float = 0.0,
    interp: int = cv2.INTER_LANCZOS4,
) -> np.ndarray:
    """360 度画像全体を回転させた 360 度画像を返す (テスト・合成素材用)。"""
    h, w = img.shape[:2]
    lon, lat = lonlat_grid(w, h, 360.0, 180.0)
    lon, lat = _rotate_lonlat(lon, lat, yaw, pitch, roll)
    return sample_sphere(img, lon, lat, interp)


def band(
    img: np.ndarray,
    yaw: float = 0.0,
    lon_span: float = 120.0,
    lat_span: float = 60.0,
    width: int = 1024,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """位置合わせ用に、指定方向まわりの帯状領域を低解像度で切り出す。

    Returns
    -------
    (patch, lon, lat)
        patch は (height, width, 3)。lon/lat は各画素の **帯中心からの相対角**
        [deg] の格子 (lon=0 が yaw 方向)。hemisphere() の回転規約と同じ局所座標。
    """
    height = max(8, int(round(width * lat_span / lon_span)))
    # エイリアスを避けるため、角解像度を揃えてから remap する
    # (cv2.remap は INTER_AREA 非対応のため)。
    target_w = int(round(width * 360.0 / lon_span))
    h, w = img.shape[:2]
    if target_w < w:
        img = cv2.resize(
            img,
            (target_w, max(1, int(round(target_w * h / w)))),
            interpolation=cv2.INTER_AREA,
        )
    lon0, lat0 = lonlat_grid(width, height, lon_span, lat_span)
    patch = sample_sphere(img, lon0 + yaw, lat0, cv2.INTER_LINEAR)
    return patch, lon0, lat0
