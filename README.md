# equirect_tools

360度（正距円筒図法 / equirectangular）動画・画像を扱うためのツール集です。

## ツール

| ディレクトリ | 内容 |
|---|---|
| [remove_people](remove_people/) | 360度動画から通行人を自動で検出・消去する（YOLO-seg + ProPainter）。撮影者は自動で残す。左右端のつなぎ目をまたぐ人物にも対応 |
| [vr180_tool](vr180_tool/) | 横にずらして撮った 360 度静止画 2 枚、またはパンした 360 度動画の 2 フレームから VR180 静止画（左右連結 SBS）を作る。縦ずれ・傾き・輻輳の自動補正、左右判定、切り出し方向の下見図つき |

## サンプル

どれも DJI Osmo 360 で撮った素材から作りました。ここに載せているのは縮小版で、フル解像度版は [Releases の samples-v1](https://github.com/shuyo/equirect_tools/releases/tag/samples-v1) にあります。
VR180 の画像はファイル名の末尾が `_180x180_3dh` なので、ダウンロードして DeoVR や Skybox などの VR ビューアで開くと立体で見られます。

### 上高地（remove_people → vr180_video.py）

人物を消す前の動画の 1 シーン（一部を切り出したもの）:

![上高地・人物除去前](samples/kamikochi_360_before.jpg)

remove_people で通行人を消してから、vr180_video.py で VR180 にしたもの:

![上高地・VR180](samples/kamikochi_vr180_180x180_3dh.jpg)

[フル解像度版（7680×3840, 3.1 MB）](https://github.com/shuyo/equirect_tools/releases/download/samples-v1/kamikochi_vr180_180x180_3dh.jpg)

### ミャクミャク（remove_people → vr180_video.py）

![ミャクミャク・VR180](samples/myakumyaku_vr180_180x180_3dh.jpg)

[フル解像度版（7680×3840, 2.5 MB）](https://github.com/shuyo/equirect_tools/releases/download/samples-v1/myakumyaku_vr180_180x180_3dh.jpg)

### 唐招提寺（vr180_stills.py）

少し横にずらして撮った 360 度の静止画 2 枚から、vr180_stills.py で VR180 にしたもの:

![唐招提寺・VR180](samples/toshodaiji_vr180_180x180_3dh.jpg)

[フル解像度版（15520×7760, 21.2 MB）](https://github.com/shuyo/equirect_tools/releases/download/samples-v1/toshodaiji_vr180_180x180_3dh.jpg)

### JR 茨木駅前（vr180_video.py）

横にパンしながら撮った 360 度動画の 2 フレームから、vr180_video.py で VR180 にしたもの:

![JR 茨木駅前・VR180](samples/jr_ibaraki_vr180_180x180_3dh.jpg)

[フル解像度版（7680×3840, 2.5 MB）](https://github.com/shuyo/equirect_tools/releases/download/samples-v1/jr_ibaraki_vr180_180x180_3dh.jpg)

### 松本城（vr180_video.py → LaMa）

remove_people ではうまく消えなかったので、vr180_video.py で VR180 にしたあと、手前の人物を [LaMa](https://github.com/advimman/lama) で手動で指定して消したもの:

![松本城・VR180](samples/matsumoto_castle_vr180_180x180_3dh.jpg)

[フル解像度版（7680×3840, 5.6 MB）](https://github.com/shuyo/equirect_tools/releases/download/samples-v1/matsumoto_castle_vr180_180x180_3dh.jpg)

### 大塚国際美術館（vr180_stills.py → LaMa）

静止画 2 枚から vr180_stills.py で VR180 にし、LaMa で人物を消したもの:

![大塚国際美術館・VR180](samples/otsuka_museum_vr180_180x180_3dh.jpg)

[フル解像度版（15520×7760, 11.0 MB）](https://github.com/shuyo/equirect_tools/releases/download/samples-v1/otsuka_museum_vr180_180x180_3dh.jpg)

LaMa はこのリポジトリには含まれていません（手作業での仕上げに使ったツールです）。

## 必要なもの

- Linux + NVIDIA GPU（CUDA）推奨
- Python 3.10 以降、ffmpeg

詳しいセットアップと使い方は各ツールの README を参照してください。

## ライセンス

このリポジトリのコードは [MIT License](LICENSE) です。

ただし、各ツールが実行時に使う外部のライブラリやモデルには、それぞれのライセンスが適用されます。
たとえば `remove_people` が使う ProPainter は NTU S-Lab License（非商用）、ultralytics（YOLO）は AGPL-3.0 です。
