#!/usr/bin/env python
"""2 枚の 360 度静止画から VR180 静止画 (左右連結) を作る.

少し横にずらして 2 回撮影した 360 度画像から、同じ方向の 180 度分を
それぞれ切り出して左右に連結する。

例::

    python vr180_stills.py a.jpg b.jpg --auto --preview-anaglyph check.jpg
    python vr180_stills.py a.jpg b.jpg --yaw 90 --offset-right -0.4deg
"""

from __future__ import annotations

import argparse
import sys

from vr180 import cliutil, equirect, meta


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        description="2 枚の 360 度静止画から VR180 静止画を生成する",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("image_a", help="1 枚目の 360 度画像 (既定では左目になる)")
    p.add_argument("image_b", help="2 枚目の 360 度画像 (既定では右目になる)")
    cliutil.add_geometry_args(p)
    cliutil.add_output_args(p)
    args = p.parse_args(argv)

    img_a = equirect.load_equirect(args.image_a)
    img_b = equirect.load_equirect(args.image_b)
    if img_a.shape != img_b.shape:
        print(
            f"警告: 2 枚のサイズが違います ({img_a.shape[1]}x{img_a.shape[0]} / "
            f"{img_b.shape[1]}x{img_b.shape[0]})。--size を明示してください。",
            file=sys.stderr,
        )

    res = cliutil.build_vr180(img_a, img_b, args, args.image_a, args.image_b)
    out = args.output or meta.default_output_path(args.image_a)
    cliutil.write_outputs(res, args, out, exif_source=args.image_a)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
