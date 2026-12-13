# remove_people: 360度動画から通行人を消す（YOLO-seg + ProPainter）

DJI Osmo 360 などで撮影した正距円筒図法（equirectangular）の動画から、通行人を自動で検出して消去します。
撮影者自身は自動で判定して残します。

## セットアップ（Linux + NVIDIA GPU）

```bash
sudo apt install ffmpeg git
cd remove_people
python3 -m venv venv && . venv/bin/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
git clone https://github.com/sczhou/ProPainter.git   # 重みは初回実行時に自動ダウンロード
```

### Docker で使う場合

`nvidia/cuda` イメージは既定で `NVIDIA_DRIVER_CAPABILITIES=compute,utility` になっており、
NVENC（`hevc_nvenc` / `h264_nvenc`）に必要な `libnvidia-encode.so.1` がコンテナに入りません。
NVENC でエンコードするなら `video` を含めて起動してください。

```bash
docker run --gpus all -e NVIDIA_DRIVER_CAPABILITIES=compute,utility,video ...
```

docker compose なら `environment:` に `NVIDIA_DRIVER_CAPABILITIES=compute,utility,video` を書きます。
NVENC を使わない（`--enc-args` を省略して libx264 にする）なら不要です。

## 使い方

0. **DJI Studio** で .OSV を正距円筒図法（equirectangular）の MP4 に書き出す（解像度・ビットレートは最高）。

1. **検出**（まず10秒程度で試す）
   ```bash
   python remove_people.py detect input.mp4 --start 30 --duration 10
   ```
   `work/preview.mp4` を確認する。**赤 = 消す人物、緑 = 残す領域（撮影者）**。

2. **マスクの調整**（検出をやり直さずに条件だけ変える）
   ```bash
   # 撮影者が赤くなっている → 残す範囲を手で指定（yaw0:yaw1:pitch0:pitch1、度）
   python remove_people.py remask --keep -40:40:-90:-20
   # 立ち止まっている通行人まで緑になる → 自動判定を切る
   python remove_people.py remask --keep-persist 0
   # 輪郭や影が残る → マスクを太く
   python remove_people.py remask --dilate 30
   ```
   yaw は 0 が画面中央、-180/180 が左右端。pitch は 90 が真上、-90 が真下。

3. **消去**
   ```bash
   # 試し（4K 出力・RTX 3060）
   python remove_people.py inpaint -o out.mp4 --out-width 3840 --max-side 960
   # 本番（8K・A6000）
   python remove_people.py inpaint -o out.mp4 --max-side 1600 --enc-args "-c:v hevc_nvenc -cq 18 -preset p5"
   ```
   処理中に残り時間の目安を表示します。

4. YouTube などで 360 度として扱うには、出力に **Spatial Media Metadata Injector** で 360 度メタデータを付ける。

## 仕組み
- 検出: 正距円筒図法の左右を折り返してパディングし YOLO11-seg で人物を検出 → つなぎ目をまたぐ人物も拾う。
- 撮影者: 60% 以上のフレームで同じ場所に写る人物を撮影者とみなして残す。
- マスク: 前後 2 フレームを重ねて検出漏れを補い、膨張させて輪郭・影の取り残しを減らす。
- 消去: 60 フレームごと（前後 10 フレームの文脈付き）に、人物のいない経度がつなぎ目に来るよう
  映像を回し、人物のまとまりごとに周辺背景ごと切り出して `--max-side` に縮小 → ProPainter → 拡大して
  マスク部分だけ合成。8K 全体を GPU に載せずに済む。

## GPU の目安
| GPU | --max-side |
|---|---|
| RTX 3060 (12GB) | 768〜960（メモリ不足なら下げる） |
| RTX A6000 (48GB) | 1600〜1920 |

`ProPainter の実行に失敗しました` と出たら、`--max-side` か `--chunk` を下げてください。

## 既知の限界
- 消した部分は `--max-side` に縮小して処理するため、8K の他の部分より少し解像感が落ちる（A6000 で値を上げると改善）。
- チャンクの境目で消した部分がわずかに変化することがある（`--chunk` を大きくすると減る、ただしメモリ増）。
- 天頂・天底付近（カメラのすぐ下）の人物は歪みが大きく、きれいに消えにくい。
- 影は人物マスクに含まれないことがある（`--dilate` で緩和）。
- 撮影者の自動判定は、ずっと同じ場所に立っている通行人も「撮影者」として残してしまう。

## サンプル

実際の素材での作例は、リポジトリの [README](../README.md#サンプル) にあります。

## クレジット

このツールは次のプロジェクトを利用しています。

- **[ProPainter](https://github.com/sczhou/ProPainter)**（動画インペインティング）
  Shangchen Zhou, Chongyi Li, Kelvin C.K. Chan, Chen Change Loy.
  *ProPainter: Improving Propagation and Transformer for Video Inpainting.* ICCV 2023.
  ライセンス: [NTU S-Lab License 1.0](https://github.com/sczhou/ProPainter/blob/main/LICENSE)（非商用のみ。商用利用は作者への問い合わせが必要）

  ```bibtex
  @inproceedings{zhou2023propainter,
     title={{ProPainter}: Improving Propagation and Transformer for Video Inpainting},
     author={Zhou, Shangchen and Li, Chongyi and Chan, Kelvin C.K and Loy, Chen Change},
     booktitle={Proceedings of IEEE International Conference on Computer Vision (ICCV)},
     year={2023}
  }
  ```

- **[Ultralytics YOLO](https://github.com/ultralytics/ultralytics)**（人物検出・セグメンテーション、既定モデル YOLO11-seg）
  ライセンス: [AGPL-3.0](https://github.com/ultralytics/ultralytics/blob/main/LICENSE)（商用向けには Ultralytics の Enterprise License あり）

- **[FFmpeg](https://ffmpeg.org/)**（動画の読み書き）
