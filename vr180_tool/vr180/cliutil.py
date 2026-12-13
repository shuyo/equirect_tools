"""2 つの CLI で共通の引数処理と VR180 生成パイプライン."""

from __future__ import annotations

import argparse
import os
import re
import sys
from dataclasses import dataclass

import numpy as np

from . import align as A
from . import equirect as E
from . import meta as M
from . import stereo as S

__all__ = [
    "Offset",
    "offset_type",
    "add_geometry_args",
    "add_output_args",
    "build_vr180",
    "write_outputs",
]

SIZE_WARN_MB = 25.0

_OFFSET_RE = re.compile(r"^\s*([-+]?(?:\d+\.?\d*|\.\d+))\s*(deg|d|px|p|°)?\s*$", re.I)


@dataclass(frozen=True)
class Offset:
    """``1.5`` / ``1.5deg`` / ``20px`` のいずれかで指定されたオフセット."""

    value: float = 0.0
    unit: str = "deg"

    def deg(self, eye_size: int) -> float:
        """片眼サイズ ``eye_size`` px のときの角度 [deg]。

        片眼画像は 180 度を eye_size px で覆うので 1px = 180/eye_size deg。
        元の 360 度画像 (2N x N) と同じ角度分解能である。
        """
        if self.unit == "px":
            return self.value * 180.0 / float(eye_size)
        return self.value

    def __str__(self) -> str:
        return f"{self.value:+g}{self.unit}"


ZERO = Offset()


def offset_type(text: str) -> Offset:
    m = _OFFSET_RE.match(text)
    if not m:
        raise argparse.ArgumentTypeError(
            f"オフセットの書式が不正です: {text!r} (例: 1.5 / 1.5deg / -20px)"
        )
    unit = (m.group(2) or "deg").lower()
    unit = "px" if unit in ("px", "p") else "deg"
    return Offset(float(m.group(1)), unit)


def add_geometry_args(parser: argparse.ArgumentParser) -> None:
    g = parser.add_argument_group("切り出す向きとオフセット")
    g.add_argument("--yaw", type=float, default=0.0,
                   help="両眼共通の向き [deg] (0 = 元画像の中央, 正で東/右へ)")
    g.add_argument("--pitch", type=float, default=0.0, help="両眼共通の上下 [deg] (正で上)")
    g.add_argument("--roll", type=float, default=0.0, help="両眼共通の傾き [deg]")
    g.add_argument("--offset-left", type=offset_type, default=ZERO, metavar="VAL",
                   help="左目だけ水平にずらす。例: 1.5 / 1.5deg / --offset-left=-20px "
                        "(正で視線を東/右へ = 画の内容は左へ動く)")
    g.add_argument("--offset-right", type=offset_type, default=ZERO, metavar="VAL",
                   help="右目だけ水平にずらす (符号の向きは --offset-left と同じ)")
    g.add_argument("--offset-left-y", type=offset_type, default=ZERO, metavar="VAL",
                   help="左目だけ垂直にずらす (正で視線を上へ)")
    g.add_argument("--offset-right-y", type=offset_type, default=ZERO, metavar="VAL",
                   help="右目だけ垂直にずらす (正で視線を上へ)")
    g.add_argument("--size", type=int, default=None,
                   help="出力の片眼サイズ [px] (既定: 入力の高さ = 無劣化)")
    g.add_argument("--swap", action="store_true", help="左右を入れ替える")

    a = parser.add_argument_group("自動位置合わせ")
    a.add_argument("--auto", action="store_true",
                   help="特徴点マッチングで縦ずれ・傾き・輻輳を自動補正する")
    a.add_argument("--converge", default="far", metavar="far|median|near|DEG",
                   help="--auto のとき、どこを視差 0 にするか (既定: far = 遠景)")
    a.add_argument("--no-auto-swap", action="store_true",
                   help="--auto でも左右の自動入れ替えはしない")
    a.add_argument("--no-vstretch", action="store_true",
                   help="緯度比例の縦ずれ補正 (垂直スケール) をしない。"
                        "剛体回転だけで合わせたいとき")
    a.add_argument("--align-lon-span", type=float, default=120.0,
                   help="位置合わせに使う帯の水平範囲 [deg] (既定 120)")
    a.add_argument("--align-width", type=int, default=1024,
                   help="位置合わせの作業解像度 [px] (既定 1024)")


def add_output_args(parser: argparse.ArgumentParser) -> None:
    o = parser.add_argument_group("出力")
    o.add_argument("-o", "--output", default=None,
                   help=f"出力 JPEG (既定: 入力名 + {M.FILENAME_SUFFIX}.jpg)")
    o.add_argument("--quality", type=int, default=75,
                   help="JPEG 品質。高くするとファイルが肥大し、ヘッドセットの"
                        "ビューアが読めなくなることがある")
    o.add_argument("--xmp-mode", choices=("half", "full", "none"), default="half",
                   help="XMP(GPano) の書き方 (既定 half)")
    o.add_argument("--xmp-dump", action="store_true", help="注入する XMP を表示する")
    o.add_argument("--preview-anaglyph", default=None, metavar="PATH",
                   help="確認用の赤シアンアナグリフを書き出す")
    o.add_argument("--overview", default=None, metavar="PATH",
                   help="360 度全体の俯瞰図を書き出す。被写体がどの方向にあるかを見て "
                        "--yaw を決めるための下見用。方向ごとの立体の出やすさも出る")
    o.add_argument("--overview-step", type=float, default=15.0, metavar="DEG",
                   help="俯瞰図で立体の出やすさを測る方向の刻み")
    o.add_argument("--preview-scale", type=float, default=0.5,
                   help="アナグリフの縮小率 (既定 0.5)")
    o.add_argument("--dry-run", action="store_true",
                   help="書き出さずに解析結果だけ表示する")


def _parse_converge(text: str):
    if text in ("far", "median", "near"):
        return text
    try:
        return float(text)
    except ValueError:
        raise SystemExit(f"--converge の値が不正です: {text!r}")


def _compose(triples: list[tuple[float, float, float]]):
    """回転の列を合成する。yaw だけなら無劣化パスを使えるよう ypr で返す。"""
    if all(p == 0.0 and r == 0.0 for _y, p, r in triples):
        return ("ypr", sum(y for y, _p, _r in triples), 0.0, 0.0)
    mat = np.eye(3)
    for y, p, r in triples:
        mat = mat @ E.rotation_matrix(y, p, r)
    return ("rot", mat)


def _extract(img, chain, size, lat_scale: float = 1.0):
    kind, *rest = _compose(chain)
    if kind == "ypr":
        y, p, r = rest
        return E.hemisphere(img, yaw=y, pitch=p, roll=r, size=size, lat_scale=lat_scale)
    return E.hemisphere(img, size=size, rot=rest[0], lat_scale=lat_scale)


@dataclass
class Result:
    left: np.ndarray
    right: np.ndarray
    sbs: np.ndarray
    eye_size: int
    alignment: A.Alignment | None
    swapped: bool
    left_source: str
    right_source: str
    notes: list[str]
    # 俯瞰図を作るための元 360 度画像 (参照のみ)
    src_a: np.ndarray | None = None
    src_b: np.ndarray | None = None


def build_vr180(
    img_a: np.ndarray,
    img_b: np.ndarray,
    args: argparse.Namespace,
    label_a: str = "A",
    label_b: str = "B",
) -> Result:
    """A/B の 360 度画像から VR180 の SBS 画像を組み立てる。

    ``img_a`` を基準として ``img_b`` の相対姿勢を推定し (``--auto`` 時)、
    どちらを左目にするかを決めてから、眼ごとのオフセットを適用する。
    """
    E.check_equirect(img_a, label_a)
    E.check_equirect(img_b, label_b)
    eye = int(args.size) if args.size else img_a.shape[0]
    notes: list[str] = []

    alignment = None
    extra_b = (0.0, 0.0, 0.0)
    lat_scale_b = 1.0
    if args.auto:
        alignment = A.estimate_alignment(
            img_a, img_b, yaw=args.yaw,
            converge=_parse_converge(args.converge),
            lon_span=args.align_lon_span,
            lat_span=max(20.0, args.align_lon_span * 0.75),
            work_width=args.align_width,
            vertical_stretch=not args.no_vstretch,
        )
        extra_b = (alignment.yaw, alignment.pitch, alignment.roll)
        lat_scale_b = alignment.lat_scale
        notes.extend(S.disparity_advice(alignment.disparity_pct))
        notes.extend(S.vertical_advice(alignment.vertical_residual_pct))

    swap = bool(args.swap)
    if alignment is not None and alignment.swap and not args.no_auto_swap:
        swap = not swap

    base = (args.yaw, args.pitch, args.roll)
    if swap:
        left_img, left_extra, left_scale, left_src = img_b, extra_b, lat_scale_b, label_b
        right_img, right_extra, right_scale, right_src = img_a, (0.0, 0.0, 0.0), 1.0, label_a
    else:
        left_img, left_extra, left_scale, left_src = img_a, (0.0, 0.0, 0.0), 1.0, label_a
        right_img, right_extra, right_scale, right_src = img_b, extra_b, lat_scale_b, label_b

    left = _extract(
        left_img,
        [base, left_extra, (args.offset_left.deg(eye), args.offset_left_y.deg(eye), 0.0)],
        eye,
        left_scale,
    )
    right = _extract(
        right_img,
        [base, right_extra, (args.offset_right.deg(eye), args.offset_right_y.deg(eye), 0.0)],
        eye,
        right_scale,
    )
    return Result(
        left=left,
        right=right,
        sbs=S.make_sbs(left, right),
        eye_size=eye,
        alignment=alignment,
        swapped=swap,
        left_source=left_src,
        right_source=right_src,
        notes=notes,
        src_a=img_a,
        src_b=img_b,
    )


def _write_overview(res: Result, args: argparse.Namespace) -> None:
    """俯瞰図を書き出し、立体の出やすい方向を報告する。"""
    import cv2

    scores = None
    if res.src_a is not None and res.src_b is not None:
        scores = A.scan_directions(res.src_a, res.src_b, step=args.overview_step)
        print("方向ごとの視差 (被写体の位置は俯瞰図で確認してください):")
        for grade in ("good", "excess", "weak", "none"):
            hit = [s for s in scores if s.grade == grade]
            if hit:
                degs = ", ".join(f"{s.yaw:+.0f}" for s in hit)
                print(f"  {hit[0].label:14s}: {degs} deg")
        here = min(scores, key=lambda s: abs((s.yaw - args.yaw + 180) % 360 - 180))
        print(f"  いまの --yaw {args.yaw:+.0f} 付近 : {here.label} "
              f"(視差幅 {here.spread:.2f} deg)")
    src = res.src_a if res.src_a is not None else res.left
    if not cv2.imwrite(args.overview, S.overview(src, scores, args.yaw)):
        print(f"俯瞰図の書き出しに失敗しました: {args.overview}", file=sys.stderr)
    else:
        print(f"俯瞰図            : {args.overview}")


def write_outputs(res: Result, args: argparse.Namespace, out_path: str,
                  exif_source: str | None = None) -> None:
    """解析結果を表示し、JPEG とプレビューを書き出す。"""
    import cv2

    print(f"片眼サイズ        : {res.eye_size} x {res.eye_size} (出力 {res.sbs.shape[1]} x {res.sbs.shape[0]})")
    print(f"左目 / 右目       : {res.left_source} / {res.right_source}")
    if res.alignment is not None:
        print("自動位置合わせ:")
        print(res.alignment.report())
    for n in res.notes:
        print(f"  ! {n}")

    xmp = None if args.xmp_mode == "none" else M.build_gpano_xmp(res.eye_size, args.xmp_mode)
    if args.xmp_dump and xmp:
        print("--- XMP ---")
        print(xmp)
        print("-----------")

    if args.overview:
        _write_overview(res, args)

    if args.dry_run:
        print("(--dry-run: 出力画像は書き出していません)")
        return

    M.save_jpeg(out_path, res.sbs, quality=args.quality, xmp=xmp,
                exif=M.copy_exif(exif_source) if exif_source else None)
    size_mb = os.path.getsize(out_path) / 1e6
    print(f"書き出し          : {out_path} ({size_mb:.1f} MB)")
    if size_mb > SIZE_WARN_MB:
        print(f"  ! {SIZE_WARN_MB:.0f} MB を超えています。ヘッドセットのビューアが"
              f"読めないことがあるので --quality を下げてください (現在 {args.quality})。")
    if args.preview_anaglyph:
        prev = S.anaglyph(res.left, res.right, scale=args.preview_scale)
        if not cv2.imwrite(args.preview_anaglyph, prev):
            print(f"プレビューの書き出しに失敗しました: {args.preview_anaglyph}", file=sys.stderr)
        else:
            print(f"アナグリフ        : {args.preview_anaglyph}")
