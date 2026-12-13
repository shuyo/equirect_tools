"""JPEG の書き出しと XMP (GPano) の注入.

JPEG の XMP には「左右連結のステレオ」を表す標準キーが存在しない。
GPano は単眼パノラマ用で、StereoMode を持つのは球面 **動画** の仕様
(spherical-video-v2) 側である。そのため:

- ステレオであることの伝達は実質 **ファイル名規約** (``_180x180_3dh``) に頼る。
  DeoVR / Skybox / HereSphere / Virtual Desktop などはこれを見る。
- XMP は「どういう投影か」を伝えるために入れる。どう書くのが都合がよいかは
  ビューア依存なので ``mode`` を選べるようにしてある。

  * ``half`` : 片眼ぶんの幾何 (180 度クロップ) として記述する。素直な記述。
  * ``full`` : ファイル全体を 1 枚の 360x180 equirect として記述する。
               球面写真として開いてから左右分割するタイプのビューア向け。
  * ``none`` : 入れない。
"""

from __future__ import annotations

import io

import cv2
import numpy as np
from PIL import Image

# 360 度カメラの静止画は 1 億画素を超えることがある (例: 15520x7760 = 120MP)。
# Pillow の既定の上限 (約 89MP) に引っかかるので外す。扱うのは利用者自身のファイル。
Image.MAX_IMAGE_PIXELS = None

__all__ =["build_gpano_xmp", "save_jpeg", "copy_exif", "default_output_path", "FILENAME_SUFFIX"]

FILENAME_SUFFIX = "_180x180_3dh"

_XMP_NS = b"http://ns.adobe.com/xap/1.0/\x00"

_XMP_TEMPLATE = """<?xpacket begin="﻿" id="W5M0MpCehiHzreSzNTczkc9d"?>
<x:xmpmeta xmlns:x="adobe:ns:meta/" x:xmptk="vr180-tool">
 <rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">
  <rdf:Description rdf:about=""
    xmlns:GPano="http://ns.google.com/photos/1.0/panorama/"
    GPano:UsePanoramaViewer="True"
    GPano:ProjectionType="equirectangular"
    GPano:StitchingSoftware="vr180-tool"
    GPano:SourcePhotosCount="2"
    GPano:CroppedAreaImageWidthPixels="{crop_w}"
    GPano:CroppedAreaImageHeightPixels="{crop_h}"
    GPano:FullPanoWidthPixels="{full_w}"
    GPano:FullPanoHeightPixels="{full_h}"
    GPano:CroppedAreaLeftPixels="{left}"
    GPano:CroppedAreaTopPixels="{top}"
    GPano:InitialViewHeadingDegrees="0"
    GPano:InitialViewPitchDegrees="0"
    GPano:InitialViewRollDegrees="0"/>
 </rdf:RDF>
</x:xmpmeta>
<?xpacket end="w"?>"""


def build_gpano_xmp(eye_size: int, mode: str = "half") -> str:
    """片眼 ``eye_size`` x ``eye_size`` の SBS 画像に対する XMP パケットを作る。"""
    n = int(eye_size)
    if mode == "half":
        # 片眼は 360x180 相当のパノラマの中央 180 度ぶん
        fields = dict(crop_w=n, crop_h=n, full_w=2 * n, full_h=n, left=n // 2, top=0)
    elif mode == "full":
        # ファイル全体 (2N x N) を 1 枚の 360x180 equirect として宣言する
        fields = dict(crop_w=2 * n, crop_h=n, full_w=2 * n, full_h=n, left=0, top=0)
    else:
        raise ValueError(f"xmp mode が不正です: {mode!r}")
    return _XMP_TEMPLATE.format(**fields)


def copy_exif(path: str) -> bytes | None:
    """元画像の Exif を、出力に付け替えても害のない範囲でコピーする。

    サイズ・向きのタグは出力と矛盾するので落とす (Orientation が残ると
    ビューアが勝手に回してしまう)。
    """
    try:
        with Image.open(path) as im:
            exif = im.getexif()
        if not exif:
            return None
        for tag in (0x0112, 0x0100, 0x0101, 0x011A, 0x011B, 0x0128, 0x0201, 0x0202):
            exif.pop(tag, None)
        sub = exif.get_ifd(0x8769)
        for tag in (0xA002, 0xA003):
            sub.pop(tag, None)
        return exif.tobytes()
    except Exception:
        return None


def _insert_app1(jpeg: bytes, payload: bytes) -> bytes:
    """既存の APPn セグメント群の直後に APP1 セグメントを挿入する。"""
    if jpeg[:2] != b"\xff\xd8":
        raise ValueError("SOI がありません (JPEG ではない?)")
    pos = 2
    while pos + 4 <= len(jpeg) and jpeg[pos] == 0xFF and 0xE0 <= jpeg[pos + 1] <= 0xEF:
        pos += 2 + int.from_bytes(jpeg[pos + 2 : pos + 4], "big")
    body = _XMP_NS + payload
    if len(body) + 2 > 0xFFFF:
        raise ValueError("XMP が 1 セグメントに収まりません")
    seg = b"\xff\xe1" + (len(body) + 2).to_bytes(2, "big") + body
    return jpeg[:pos] + seg + jpeg[pos:]


def save_jpeg(
    path: str,
    bgr: np.ndarray,
    quality: int = 95,
    xmp: str | None = None,
    exif: bytes | None = None,
) -> None:
    """BGR 画像を JPEG として保存し、必要なら XMP / Exif を付ける。"""
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    buf = io.BytesIO()
    kwargs: dict = {"quality": int(quality), "subsampling": 0, "optimize": True}
    if exif:
        kwargs["exif"] = exif
    Image.fromarray(rgb).save(buf, format="JPEG", **kwargs)
    data = buf.getvalue()
    if xmp:
        data = _insert_app1(data, xmp.encode("utf-8"))
    with open(path, "wb") as fh:
        fh.write(data)


def default_output_path(src: str, suffix: str = FILENAME_SUFFIX) -> str:
    """``foo.jpg`` → ``foo_180x180_3dh.jpg``。"""
    import os

    stem, _ext = os.path.splitext(src)
    return f"{stem}{suffix}.jpg"
