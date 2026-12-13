"""2 枚の 360 度画像の自動位置合わせと視差統計.

考え方
------
片方の画像 (A) を基準とし、もう片方 (B) を切り出すときに渡す
``(yaw, pitch, roll)`` を推定する。``equirect.hemisphere()`` と同じ回転規約なので、
推定値をそのまま ``hemisphere(B, yaw=..., pitch=..., roll=...)`` に渡せばよい。

- 微小角では、B で見つかった特徴点の緯度差は
  ``dlat = pitch*cos(lon) + roll*sin(lon)`` で表せる (lat には依存しない)。
  これを頑健な最小二乗で解くと **縦ずれと傾き** が得られる。両眼の縦視差は
  眼精疲労の主因なので、ここは必ず打ち消す。
- 経度差 ``dlon`` は「2 枚の相対 yaw」と「被写体距離による視差」の和。
  視差は 1/距離 に比例するので分布は片側に裾を引く。密な側が遠景であり、
  その位置を 0 に合わせると遠景が画面面・近景が手前に飛び出す自然な立体になる。
  ``converge`` でどこを視差 0 にするかを選ぶ。
- 裾の向きは **どちらの画像が左目か** も教えてくれる。左目画像では近景が
  右目画像より右 (lon が大きい側) に写る。
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from . import equirect as E

__all__ = [
    "Alignment",
    "DirectionScore",
    "estimate_alignment",
    "scan_directions",
    "estimate_yaw_shift",
    "sharpness",
]

# 水平方向の解析に使う範囲。|lon| が大きいと視差が cos(lon) で縮み、
# |lat| が大きいと pitch/roll が経度差に漏れ込むため絞る。
_LON_LIMIT = 40.0
_LAT_LIMIT = 25.0


@dataclass
class Alignment:
    """B を切り出すときに渡すオフセットと、その根拠となる統計."""

    yaw: float = 0.0
    pitch: float = 0.0
    roll: float = 0.0
    # 緯度に比例する縦ずれを均す係数 (1.0 = 補正なし)。剛体回転ではない。
    lat_scale: float = 1.0
    swap: bool = False
    n_matches: int = 0
    n_inliers: int = 0
    # dlon (= 相対 yaw + 視差) のパーセンタイル [deg]
    dlon_pct: dict[str, float] = field(default_factory=dict)
    # 輻輳補正後の視差 [deg]
    disparity_pct: dict[str, float] = field(default_factory=dict)
    # pitch/roll 補正後に残る縦視差 [deg] (0 に近いほどよい)
    vertical_residual_pct: dict[str, float] = field(default_factory=dict)
    far_side_low: bool = True
    confidence: float = 0.0
    warnings: list[str] = field(default_factory=list)

    def report(self) -> str:
        swapped = "あり (B が左目)" if self.swap else "なし (A が左目)"
        lines = [
            f"  マッチ数        : {self.n_inliers} / {self.n_matches} (inlier/total)",
            f"  推定 yaw        : {self.yaw:+.4f} deg",
            f"  推定 pitch      : {self.pitch:+.4f} deg",
            f"  推定 roll       : {self.roll:+.4f} deg",
            f"  垂直スケール    : {self.lat_scale:.5f} ({(self.lat_scale - 1.0) * 100:+.2f}%)",
            f"  左右入れ替え    : {swapped}",
            f"  信頼度          : {self.confidence:.2f}",
        ]
        if self.dlon_pct:
            p = self.dlon_pct
            body = " ".join(f"p{k}={p[k]:+.3f}" for k in ("5", "10", "50", "90", "95"))
            lines.append(f"  dlon 分布       : {body} deg")
        if self.disparity_pct:
            p = self.disparity_pct
            body = " ".join(f"p{k}={p[k]:+.3f}" for k in ("5", "50", "95"))
            lines.append(f"  補正後の視差    : {body} deg")
        if self.vertical_residual_pct:
            p = self.vertical_residual_pct
            body = " ".join(f"p{k}={p[k]:+.3f}" for k in ("5", "50", "95"))
            lines.append(f"  残る縦視差      : {body} deg")
        for w in self.warnings:
            lines.append(f"  ! {w}")
        return "\n".join(lines)


def _detector(name: str = "auto"):
    if name in ("auto", "sift") and hasattr(cv2, "SIFT_create"):
        return cv2.SIFT_create(nfeatures=4000), "sift"
    if name == "sift":
        raise RuntimeError("この OpenCV には SIFT がありません")
    return cv2.ORB_create(nfeatures=6000), "orb"


_EMPTY = (np.zeros((0, 2)), np.zeros((0, 2)))


def _match(patch_a: np.ndarray, patch_b: np.ndarray, detector: str, ratio: float):
    det, kind = _detector(detector)
    ga = cv2.cvtColor(patch_a, cv2.COLOR_BGR2GRAY)
    gb = cv2.cvtColor(patch_b, cv2.COLOR_BGR2GRAY)
    ka, da = det.detectAndCompute(ga, None)
    kb, db = det.detectAndCompute(gb, None)
    if da is None or db is None or len(ka) < 8 or len(kb) < 8:
        return (*_EMPTY, kind)
    norm = cv2.NORM_HAMMING if kind == "orb" else cv2.NORM_L2
    bf = cv2.BFMatcher(norm)
    pairs = [
        m[0]
        for m in bf.knnMatch(da, db, k=2)
        if len(m) == 2 and m[0].distance < ratio * m[1].distance
    ]
    if not pairs:
        return (*_EMPTY, kind)
    # 相互最近傍 (cross check)
    back = {m.trainIdx: m.queryIdx for m in bf.match(db, da)}
    pairs = [m for m in pairs if back.get(m.queryIdx) == m.trainIdx]
    if not pairs:
        return (*_EMPTY, kind)
    pa = np.array([ka[m.queryIdx].pt for m in pairs], dtype=np.float64)
    pb = np.array([kb[m.trainIdx].pt for m in pairs], dtype=np.float64)
    return pa, pb, kind


def _px_to_lonlat(pts: np.ndarray, shape, lon_span: float, lat_span: float):
    h, w = shape[:2]
    lon = (pts[:, 0] + 0.5) / w * lon_span - lon_span / 2.0
    lat = lat_span / 2.0 - (pts[:, 1] + 0.5) / h * lat_span
    return lon, lat


def _robust_lsq(design: np.ndarray, y: np.ndarray, iters: int = 3):
    """MAD による外れ値除去を繰り返す最小二乗。戻り値 (係数, inlier マスク)."""
    n_param = design.shape[1]
    keep = np.ones(len(y), dtype=bool)
    coef = np.zeros(n_param)
    for _ in range(iters):
        if keep.sum() < n_param + 2:
            break
        coef, *_ = np.linalg.lstsq(design[keep], y[keep], rcond=None)
        resid = y - design @ coef
        center = np.median(resid[keep])
        mad = np.median(np.abs(resid[keep] - center))
        thr = max(3.0 * 1.4826 * mad, 1e-4)
        new = np.abs(resid - center) < thr
        if new.sum() < n_param + 2 or np.array_equal(new, keep):
            break
        keep = new
    return coef, keep


def estimate_alignment(
    img_a: np.ndarray,
    img_b: np.ndarray,
    yaw: float = 0.0,
    converge: str | float = "far",
    lon_span: float = 120.0,
    lat_span: float = 90.0,
    work_width: int = 1024,
    detector: str = "auto",
    ratio: float = 0.75,
    vertical_stretch: bool = True,
) -> Alignment:
    """A を基準に B の (yaw, pitch, roll, lat_scale) と左右の並びを推定する。

    Parameters
    ----------
    yaw : 解析する方向 (出力の正面方向) [deg]。
    converge : "far" / "median" / "near" または視差 0 にする dlon [deg]。
    vertical_stretch : 緯度比例の縦ずれも均すか (剛体回転ではないが実素材では効く)。
    """
    res = Alignment()
    pa_patch, _, _ = E.band(img_a, yaw, lon_span, lat_span, work_width)
    pb_patch, _, _ = E.band(img_b, yaw, lon_span, lat_span, work_width)
    pa, pb, kind = _match(pa_patch, pb_patch, detector, ratio)
    res.n_matches = len(pa)
    if len(pa) < 12:
        res.warnings.append(
            f"特徴点の対応が {len(pa)} 組しかありません ({kind})。"
            "自動位置合わせは信頼できません。"
        )
        return res

    lon_a, lat_a = _px_to_lonlat(pa, pa_patch.shape, lon_span, lat_span)
    lon_b, lat_b = _px_to_lonlat(pb, pb_patch.shape, lon_span, lat_span)
    dlon = lon_b - lon_a
    dlat = lat_b - lat_a
    lon_m = 0.5 * (lon_a + lon_b)
    lat_m = 0.5 * (lat_a + lat_b)

    # 粗い外れ値除去 (帯の 1/4 以上動く対応は誤マッチ)
    ok = (np.abs(dlon) < lon_span / 4.0) & (np.abs(dlat) < lat_span / 3.0)
    if ok.sum() < 12:
        res.warnings.append("もっともらしい対応が少なすぎます。")
        return res
    dlat, lon_m, lat_m = dlat[ok], lon_m[ok], lat_m[ok]
    lon_a, lat_a = lon_a[ok], lat_a[ok]
    lon_b, lat_b = lon_b[ok], lat_b[ok]

    # --- 縦ずれ・傾き ---------------------------------------------------------
    # dlat = pitch*cos(lon) + roll*sin(lon) [+ k*lat]
    # 第 3 項は剛体回転では説明できない緯度比例の成分。実素材では撮影位置の
    # 前後ドリフトなどで必ず出るので、既定では一緒に推定して均す。
    rad = np.deg2rad(lon_m)
    cols = [np.cos(rad), np.sin(rad)]
    if vertical_stretch:
        cols.append(lat_a)
    design = np.stack(cols, axis=1)
    coef, inliers = _robust_lsq(design, dlat)
    res.pitch, res.roll = float(coef[0]), float(coef[1])
    res.lat_scale = 1.0 + float(coef[2]) if vertical_stretch else 1.0
    res.n_inliers = int(inliers.sum())

    # 推定した補正を当てた座標で経度差を取り直す。pitch/roll は |lat| が大きい
    # ところで経度にも漏れ込む (dlon に ~tan(lat) の項が乗る) ため、
    # 先に取り除かないと輻輳の判定が鈍る。
    rot = E.rotation_matrix(0.0, res.pitch, res.roll)
    lon_bc, lat_pre = E.lonlat_from_dir(E.dir_from_lonlat(lon_b, lat_b) @ rot)
    lat_bc = lat_pre / res.lat_scale
    dlon = lon_bc - lon_a
    res.vertical_residual_pct = {
        k: float(np.percentile((lat_bc - lat_a)[inliers], int(k))) for k in ("5", "50", "95")
    }

    # --- 水平: 輻輳の決定 ----------------------------------------------------
    sel = inliers & (np.abs(lon_m) < _LON_LIMIT) & (np.abs(lat_m) < _LAT_LIMIT)
    if sel.sum() < 12:
        sel = inliers
        res.warnings.append("中央付近の対応が少ないため、帯全体で視差を評価しました。")
    d = dlon[sel]
    pct = {k: float(np.percentile(d, int(k))) for k in ("5", "10", "50", "90", "95")}
    res.dlon_pct = pct
    lo_tail = pct["50"] - pct["5"]
    hi_tail = pct["95"] - pct["50"]
    res.far_side_low = lo_tail < hi_tail

    if isinstance(converge, (int, float)):
        yaw_b = float(converge)
    elif converge == "median":
        yaw_b = pct["50"]
    elif converge == "near":
        # 近景側は分布の裾なので、遠景側より外側のパーセンタイルを見る
        yaw_b = pct["95"] if res.far_side_low else pct["5"]
    elif converge == "far":
        yaw_b = pct["10"] if res.far_side_low else pct["90"]
    else:
        raise ValueError(f"converge の値が不正です: {converge!r}")
    res.yaw = float(yaw_b)

    disp = d - yaw_b
    res.disparity_pct = {k: float(np.percentile(disp, int(k))) for k in ("5", "50", "95")}

    # --- 左右の並び ----------------------------------------------------------
    # 左目画像では近景が右目画像より lon が大きい側に写る。
    # 遠景が低パーセンタイル側 (= 視差の裾が + 方向) なら、A が右目。
    res.swap = bool(res.far_side_low)

    spread = pct["95"] - pct["5"]
    asym = abs(lo_tail - hi_tail) / spread if spread > 1e-6 else 0.0
    res.confidence = float(
        min(1.0, res.n_inliers / 150.0)
        * min(1.0, asym / 0.25)
        * min(1.0, spread / 0.05)
    )
    if spread < 0.02:
        res.swap = False
        res.warnings.append(
            "視差の広がりがほとんどありません。2 枚の視点が同じ (純回転) か"
            "遠景だけの可能性があります。左右の判定はできないので入れ替えません。"
        )
    elif res.confidence < 0.3:
        res.warnings.append(
            "左右どちらが左目かの判定が不確実です。アナグリフで確認し、"
            "必要なら --swap / --no-auto-swap を使ってください。"
        )
    if abs(res.pitch) > 3.0 or abs(res.roll) > 3.0:
        res.warnings.append(
            f"縦ずれ/傾きが大きいです (pitch={res.pitch:+.2f}, roll={res.roll:+.2f} deg)。"
            "撮影時の水平出しを見直すと品質が上がります。"
        )
    return res


# 方向ごとの視差の広がりの判定しきい値 [deg]
WEAK_SPREAD_DEG = 0.15
EXCESS_SPREAD_DEG = 3.0


@dataclass
class DirectionScore:
    """ある方向での視差の出かた.

    視差は「基線のうち視線に垂直な成分 / 被写体距離」で決まるので、
    方向による違いは基線の向きだけでなく **その方向に何が写っているか** にもよる。
    近いものがあれば視差は大きく、空や遠景しかなければ小さい。
    """

    yaw: float
    spread: float  # 視差の広がり (p95-p5) [deg]
    n_inliers: int

    @property
    def grade(self) -> str:
        """``none`` / ``weak`` / ``good`` / ``excess``."""
        if self.n_inliers < 40:
            return "none"
        if self.spread < WEAK_SPREAD_DEG:
            return "weak"
        if self.spread > EXCESS_SPREAD_DEG:
            return "excess"
        return "good"

    @property
    def label(self) -> str:
        return {
            "none": "判定不能",
            "weak": "立体感が乏しい",
            "good": "良好",
            "excess": "視差が大きい (要確認)",
        }[self.grade]


def scan_directions(
    img_a: np.ndarray,
    img_b: np.ndarray,
    step: float = 15.0,
    work_width: int = 384,
    prescale_width: int = 3072,
) -> list[DirectionScore]:
    """全方位を一周して、方向ごとの視差の出かたを測る。

    被写体がどの方向にあるかは中身の問題なので自動では決められないが、
    「その方向で立体として成立するか」は測れる。``--yaw`` を決めるときに、
    俯瞰図で被写体の位置を見ながらこの判定を併せて使う。
    """
    def shrink(img):
        h, w = img.shape[:2]
        if w <= prescale_width:
            return img
        return cv2.resize(
            img, (prescale_width, max(1, round(prescale_width * h / w))),
            interpolation=cv2.INTER_AREA,
        )

    small_a, small_b = shrink(img_a), shrink(img_b)
    out = []
    for i in range(int(round(360.0 / step))):
        yaw = -180.0 + i * step
        res = estimate_alignment(small_a, small_b, yaw=yaw, work_width=work_width)
        spread = (
            res.disparity_pct["95"] - res.disparity_pct["5"] if res.disparity_pct else 0.0
        )
        out.append(DirectionScore(yaw, float(spread), res.n_inliers))
    return out


def estimate_yaw_shift(
    img_a: np.ndarray,
    img_b: np.ndarray,
    yaw: float = 0.0,
    lon_span: float = 120.0,
    lat_span: float = 60.0,
    work_width: int = 512,
) -> tuple[float, float]:
    """位相相関による粗い相対 yaw [deg] と応答の鋭さ (信頼度) を返す。

    動画のフレーム走査のように、安価に何度も呼びたい場合に使う。
    """
    pa, _, _ = E.band(img_a, yaw, lon_span, lat_span, work_width)
    pb, _, _ = E.band(img_b, yaw, lon_span, lat_span, work_width)
    ga = cv2.cvtColor(pa, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gb = cv2.cvtColor(pb, cv2.COLOR_BGR2GRAY).astype(np.float32)
    win = cv2.createHanningWindow((ga.shape[1], ga.shape[0]), cv2.CV_32F)
    (dx, _dy), response = cv2.phaseCorrelate(ga, gb, win)
    return float(dx / ga.shape[1] * lon_span), float(response)


def sharpness(img: np.ndarray, yaw: float = 0.0, work_width: int = 512) -> float:
    """中央帯のラプラシアン分散。ブレたフレームを避けるために使う。"""
    patch, _, _ = E.band(img, yaw, 120.0, 60.0, work_width)
    gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_32F).var())
