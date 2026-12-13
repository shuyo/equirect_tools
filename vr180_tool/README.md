# vr180-tool

360 度カメラの素材から **VR180 静止画**（左右連結の SBS、片眼 180°×180° の
half-equirectangular）を作る CLI 2 本。

| ツール | 入力 |
| --- | --- |
| `vr180_stills.py` | 少し横にずらして 2 回撮った 360 度静止画 2 枚 |
| `vr180_video.py`  | 左右にパンしながら撮った 360 度動画の 2 フレーム |

どちらも「同じ方向の 180 度分」を両眼ぶん切り出して横に連結する。
2N×N の 360 度画像からは N×N の片眼画像が 2 枚取れるので、**出力は入力と同じ 2N×N**
になる（既定では補間なし＝無劣化で切り出す）。

幾何やステレオの考え方、撮影のコツは [NOTES.md](NOTES.md) を参照。

## 必要なもの

- Python 3.10 以降 + numpy / OpenCV / Pillow（`requirements.txt`）
- ffmpeg・ffprobe（動画版のみ。PATH に通っていること）

```bash
pip install -r requirements.txt
python vr180_stills.py --help
```

## 使い方

### 1. 静止画 2 枚から

```bash
python vr180_stills.py a.jpg b.jpg --auto --preview-anaglyph check.jpg
```

必須は 2 枚のパスだけ。既定では 1 枚目が左目、2 枚目が右目で、それぞれ画像中央の
180 度分（2N×N の中央 N×N）を取り出す。

`--auto` を付けると特徴点マッチングで

- **縦ずれ (pitch)・傾き (roll)・緯度比例の縦ずれを除去**（両眼の縦視差は眼精疲労の主因）
- **輻輳**（どの距離を画面面に置くか）を決定
- **どちらが左目か**を判定して必要なら入れ替え

までやる。推定値はそのまま表示されるので、手動で再現・微調整できる。

手持ちで撮った 2 枚には、回転だけでは説明できない**緯度に比例した縦ずれ**がほぼ必ず
乗る（撮影位置の前後ドリフトなどによる）。`--auto` はこれも一緒に均す。

剛体回転だけだと、説明できない成分が pitch/roll の推定を歪めて**悪化することもある**。
純粋な回転だけで合わせたいときは `--no-vstretch`。

```bash
# 真後ろを向いた 180 度分、右目だけ 0.4 度戻す
python vr180_stills.py a.jpg b.jpg --yaw 180 --offset-right=-0.4deg
```

### 切り出す方向を決める（`--overview`）

360 度カメラは撮影者が意図した向きと画像の中央（`--yaw 0`）が一致しないことが多い。
`--overview` を付けると **360 度全体の俯瞰図**を書き出す。30 度ごとの目盛りと、
いま切り出される 180 度の範囲（明るい部分）が重ねてあるので、被写体がどの方向に
あるかを見て `--yaw` を決められる。下の帯は方向ごとの視差の出かた
（緑 = 良好、オレンジ = 視差が大きい、灰 = 立体感が乏しい）。

```bash
# まず下見 (--dry-run なら出力画像は書き出さない)
python vr180_stills.py a.jpg b.jpg --auto --overview look.jpg --dry-run
# 方向が決まったら本番
python vr180_stills.py a.jpg b.jpg --auto --yaw -100 -o out.jpg
```

被写体がどこにあるかは中身の問題なので自動では決められないが、
「その方向で立体として成立するか」は測れる、という切り分けにしてある。

### 2. パンした動画から

```bash
# 秒またはフレーム番号で指定
python vr180_video.py pan.mp4 --left 3.0 --right 3.4 --auto
python vr180_video.py pan.mp4 --left-frame 90 --right-frame 102 --auto

# フレーム対を自動で選ぶ (腕の長さ 0.6m で基線長 65mm を狙う)
python vr180_video.py pan.mp4 --auto-frames --arm-radius 0.6 --auto
```

`--auto-frames` は探索範囲を低解像度で走査し、先頭フレームを基準に位相相関で相対角を
求めて、**目標の基線長に相当する角度だけ離れた、ブレていないフレーム対**を選ぶ。
選んだフレーム番号を出すので、あとから手動指定で同じ結果を再現できる。

> パン撮影ではフレーム間に必ず相対 yaw が付く（カメラ自身が回っている）。
> `--auto` を付けないとそれが水平ずれとして残るので、基本は `--auto` 併用。

## 主なオプション（共通）

| オプション | 既定 | 意味 |
| --- | --- | --- |
| `--yaw / --pitch / --roll DEG` | 0 | 両眼共通の向き。`--yaw 0` が元画像の中央 |
| `--offset-left / --offset-right VAL` | 0 | 片眼だけ水平にずらす。`1.5` `1.5deg` `20px` |
| `--offset-left-y / --offset-right-y VAL` | 0 | 片眼だけ垂直にずらす |
| `--size N` | 入力の高さ | 出力の片眼サイズ |
| `--swap` | off | 左右を入れ替える |
| `--auto` | off | 自動位置合わせ |
| `--converge far\|median\|near\|DEG` | `far` | `--auto` 時、どこを視差 0 にするか |
| `--no-auto-swap` | off | `--auto` でも左右の自動入れ替えはしない |
| `--no-vstretch` | off | 緯度比例の縦ずれ補正を切り、剛体回転だけで合わせる |
| `--preview-anaglyph PATH` | – | 確認用の赤シアンアナグリフ |
| `--overview PATH` | – | 方向を決めるための 360 度俯瞰図 |
| `--quality N` | 75 | JPEG 品質。上げすぎるとビューアが読めなくなる（下記） |
| `--xmp-mode half\|full\|none` | `half` | XMP(GPano) の書き方 |
| `--dry-run` | off | 出力画像を書かずに解析結果とプレビューだけ |

オフセットの符号は「正でその眼の視線を東（右）へ回す」＝ **画の内容は左へ動く**。
負の値は `--offset-left=-20px` のように `=` でつなぐ（argparse がオプションと
誤認するため）。

手動オフセットは `--auto` の結果に **加算** される。まず `--auto` で合わせ、
アナグリフを見ながら `--offset-right` で輻輳を追い込むのが実用的。

## 出力とビューア

- **ファイルサイズに注意。** 120MP の素材を `--quality 95` で書くと 30MB を超え、
  **Meta Quest 3 の写真ビューアが誤動作することがある**。既定を
  `--quality 75` にしてあり、この素材なら 10〜14MB に収まる。25MB を超えると警告が出る。
- 既定の出力名は `<入力名>_180x180_3dh.jpg`。この接尾辞は DeoVR / Skybox /
  HereSphere / Virtual Desktop などが「180 度 SBS」と認識する慣習。
- JPEG の XMP には **SBS ステレオを表す標準キーが存在しない**
  （GPano は単眼パノラマ用、StereoMode を持つのは球面*動画*の仕様）。
  そのため投影の情報だけを GPano で入れており、ステレオであることの伝達は
  実質ファイル名規約に頼っている。ビューアが思ったように開かない場合は
  `--xmp-mode full`（ファイル全体を 1 枚の equirect として宣言）や
  `--xmp-mode none` を試す。`--xmp-dump` で実際に入れるパケットを確認できる。
- Exif は 1 枚目から引き継ぐ（Orientation とサイズ系タグは出力と矛盾するので落とす）。

## 品質の確かめ方

1. `--preview-anaglyph` を出し、**縦方向のずれ**が見えないか確認する。
   横ずれは立体の素だが、縦ずれは見た瞬間に疲れる。
2. `--auto` の「残る縦視差」が ±0.05 deg 程度に収まっていれば良好。
3. 「補正後の視差」が ±3 deg（目安）を超えていたら、近すぎる被写体が入っているか
   2 枚の間隔が広すぎる。警告も出る。

## 構成

```
vr180/equirect.py   投影・球面回転・片眼切り出し (yaw が整数画素なら無劣化)
vr180/align.py      特徴点マッチングによる相対姿勢推定・視差統計
vr180/stereo.py     SBS 連結・アナグリフ・視差の目安チェック
vr180/meta.py       JPEG 書き出しと XMP(GPano) 注入・Exif 引き継ぎ
vr180/videoio.py    ffmpeg/ffprobe によるフレーム取り出しと走査
vr180/cliutil.py    共通引数と生成パイプライン
vr180/mask.py       端の黒塗り・ぼかし・単眼化 (実験用)
```

## サンプル

実際の素材での作例は、リポジトリの [README](../README.md#サンプル) にあります。

## ライセンス

MIT License（リポジトリ直下の [LICENSE](../LICENSE)）。
