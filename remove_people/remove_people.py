#!/usr/bin/env python3
"""
360度（正距円筒図法）動画から通行人を消すパイプライン

  1) detect : YOLO-seg で人物を検出し、消すマスクを作成（撮影者は自動で除外）
              -> work/masks/*.png と、確認用の work/preview.mp4
  2) inpaint: マスクのまわりだけを切り出して ProPainter で消去し、元の 360 映像に合成

  - 左右端のつなぎ目: 検出時は左右を折り返してパディング、消去時は人物のいない経度で
    映像を「回して」から切り出すので、つなぎ目をまたぐ人物も処理できる
  - 8K 全体は GPU に載らないので、人物まわりの領域だけを --max-side 以下に縮小して処理
"""

import argparse
import glob
import json
import os
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
from collections import deque

import cv2
import numpy as np


# --------------------------------------------------------------------------
# 動画の読み書き（ffmpeg パイプ）
# --------------------------------------------------------------------------

def probe(path):
    out = subprocess.check_output([
        "ffprobe", "-v", "error", "-select_streams", "v:0",
        "-show_entries", "stream=width,height,r_frame_rate",
        "-of", "json", path])
    s = json.loads(out)["streams"][0]
    num, den = s["r_frame_rate"].split("/")
    return int(s["width"]), int(s["height"]), float(num) / float(den)


def even(x):
    x = int(round(x))
    return x - (x % 2)


class FrameReader:
    def __init__(self, path, w, h, start=None, duration=None):
        self.w, self.h = w, h
        cmd = ["ffmpeg", "-v", "error"]
        if start:
            cmd += ["-ss", str(start)]
        cmd += ["-i", path]
        if duration:
            cmd += ["-t", str(duration)]
        cmd += ["-vf", f"scale={w}:{h}:flags=area", "-an",
                "-f", "rawvideo", "-pix_fmt", "bgr24", "-"]
        self.p = subprocess.Popen(cmd, stdout=subprocess.PIPE, bufsize=w * h * 3)
        self.nbytes = w * h * 3

    def read(self):
        buf = self.p.stdout.read(self.nbytes)
        if len(buf) < self.nbytes:
            return None
        return np.frombuffer(buf, np.uint8).reshape(self.h, self.w, 3).copy()

    def close(self):
        self.p.stdout.close()
        self.p.wait()


class FrameWriter:
    def __init__(self, path, w, h, fps, enc_args):
        cmd = ["ffmpeg", "-v", "error", "-y",
               "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}",
               "-r", f"{fps:.6f}", "-i", "-"] + shlex.split(enc_args) + [path]
        self.p = subprocess.Popen(cmd, stdin=subprocess.PIPE)

    def write(self, frame):
        try:
            self.p.stdin.write(np.ascontiguousarray(frame).tobytes())
        except BrokenPipeError:
            raise RuntimeError("ffmpeg のエンコーダが途中で終了しました（上の ffmpeg のエラーを確認してください）") from None

    def close(self):
        self.p.stdin.close()
        if self.p.wait() != 0:
            raise RuntimeError("ffmpeg のエンコードに失敗しました")


def check_encoder(enc_args, w, h):
    """本処理の前に、指定したエンコード設定でこのサイズの映像を書き出せるか確かめる"""
    cmd = ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", f"color=c=black:s={w}x{h}:r=30",
           "-frames:v", "3"] + shlex.split(enc_args) + ["-f", "null", "-"]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode == 0:
        return
    msg = res.stderr.strip()[-2000:]
    hint = ""
    if "nvenc" in enc_args:
        hint = ("\nNVENC が使えません。Docker なら NVIDIA_DRIVER_CAPABILITIES に video を含めて"
                "コンテナを起動してください（例: -e NVIDIA_DRIVER_CAPABILITIES=compute,utility,video）。"
                "\nすぐに試すだけなら --enc-args を省略して CPU エンコード（libx264）を使えます。")
    sys.exit(f"エンコード設定 '{enc_args}' で {w}x{h} の映像を書き出せません:\n{msg}{hint}")


def mux_audio(video_only, src, out, start, duration):
    """元動画の音声を付け直す（音声がなければ映像だけをコピー）"""
    cmd = ["ffmpeg", "-v", "error", "-y", "-i", video_only]
    if start:
        cmd += ["-ss", str(start)]
    if duration:
        cmd += ["-t", str(duration)]
    cmd += ["-i", src, "-map", "0:v", "-map", "1:a?", "-c:v", "copy",
            "-c:a", "aac", "-b:a", "256k", "-shortest", out]
    subprocess.check_call(cmd)


# --------------------------------------------------------------------------
# 正距円筒図法のつなぎ目を考慮した処理
# --------------------------------------------------------------------------

def wrap_dilate(mask, ksize):
    """左右端がつながっているものとして膨張させる"""
    if ksize <= 1:
        return mask
    pad = ksize
    m = np.concatenate([mask[:, -pad:], mask, mask[:, :pad]], axis=1).astype(np.uint8)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))
    m = cv2.dilate(m, k)
    return m[:, pad:-pad] > 0


def yaw_pitch_box_to_mask(spec, w, h):
    """'yaw0:yaw1:pitch0:pitch1'（度）を矩形マスクに。yaw は -180..180（0 が画面中央）、
    pitch は -90（真下）..90（真上）。yaw0 > yaw1 なら 180 度をまたぐ範囲として扱う"""
    y0, y1, p0, p1 = [float(v) for v in spec.split(":")]
    m = np.zeros((h, w), bool)
    xa = int((y0 + 180) / 360 * w) % w
    xb = int((y1 + 180) / 360 * w) % w
    ra = int((90 - max(p0, p1)) / 180 * h)
    rb = int((90 - min(p0, p1)) / 180 * h)
    if xa <= xb:
        m[ra:rb, xa:xb] = True
    else:
        m[ra:rb, xa:] = True
        m[ra:rb, :xb] = True
    return m


# --------------------------------------------------------------------------
# 1) detect
# --------------------------------------------------------------------------

def cmd_detect(a):
    from ultralytics import YOLO

    W, H, fps = probe(a.input)
    dw = even(min(a.det_width, W))
    dh = even(H * dw / W)
    pad = dw // 8
    work = a.work
    lab_dir = os.path.join(work, "labels")
    os.makedirs(lab_dir, exist_ok=True)
    for f in glob.glob(os.path.join(lab_dir, "*.png")):
        os.remove(f)

    model = YOLO(a.yolo_model)
    rd = FrameReader(a.input, dw, dh, a.start, a.duration)
    idx = 0
    t0 = time.time()
    while True:
        f = rd.read()
        if f is None:
            break
        # 左右を折り返してパディング -> つなぎ目をまたぐ人物も検出できる
        padded = np.concatenate([f[:, -pad:], f, f[:, :pad]], axis=1)
        r = model.predict(padded, imgsz=a.imgsz, classes=[0], conf=a.conf,
                          retina_masks=True, verbose=False, device=a.device)[0]
        lab = np.zeros((dh, dw), np.uint8)
        if r.masks is not None:
            ms = r.masks.data.cpu().numpy()
            for i, m in enumerate(ms):
                if m.shape != padded.shape[:2]:
                    m = cv2.resize(m, (padded.shape[1], padded.shape[0]),
                                   interpolation=cv2.INTER_LINEAR)
                m = m > 0.5
                core = m[:, pad:pad + dw].copy()
                core[:, dw - pad:] |= m[:, :pad]
                core[:, :pad] |= m[:, pad + dw:]
                lab[core] = min(i + 1, 255)
        cv2.imwrite(os.path.join(lab_dir, f"{idx:06d}.png"), lab)
        idx += 1
        if idx % 30 == 0:
            print(f"  detect: {idx} frames ({idx / (time.time() - t0):.1f} fps)", flush=True)
    rd.close()
    if idx == 0:
        sys.exit("フレームを読めませんでした")

    meta = dict(input=os.path.abspath(a.input), width=W, height=H, fps=fps,
                det_w=dw, det_h=dh, frames=idx, start=a.start, duration=a.duration)
    with open(os.path.join(work, "meta.json"), "w") as fp:
        json.dump(meta, fp, indent=2)
    print(f"検出完了: {idx} frames")
    build_masks(a, meta)
    make_preview(a, meta)


def build_masks(a, meta):
    """ラベル画像から「消すマスク」を作る（撮影者や指定範囲の人物は残す）"""
    work = a.work
    dw, dh, n = meta["det_w"], meta["det_h"], meta["frames"]
    lab_files = sorted(glob.glob(os.path.join(work, "labels", "*.png")))[:n]

    # 撮影者の自動判定: ほぼ全フレームで同じ場所に写っている人物 = 撮影者
    keep_region = np.zeros((dh, dw), bool)
    if a.keep_persist > 0:
        acc = np.zeros((dh, dw), np.float32)
        for f in lab_files:
            acc += cv2.imread(f, cv2.IMREAD_GRAYSCALE) > 0
        persist = acc / len(lab_files) >= a.keep_persist
        keep_region |= wrap_dilate(persist, max(3, dw // 200))
        print(f"撮影者として除外する領域: 画面の {persist.mean() * 100:.2f}%")
    for spec in a.keep or []:
        keep_region |= yaw_pitch_box_to_mask(spec, dw, dh)
    np.save(os.path.join(work, "keep_region.npy"), keep_region)

    raw_dir = os.path.join(work, "remove_raw")
    out_dir = os.path.join(work, "masks")
    for d in (raw_dir, out_dir):
        os.makedirs(d, exist_ok=True)
        for f in glob.glob(os.path.join(d, "*.png")):
            os.remove(f)

    for i, f in enumerate(lab_files):
        lab = cv2.imread(f, cv2.IMREAD_GRAYSCALE)
        rm = np.zeros((dh, dw), bool)
        for l in np.unique(lab):
            if l == 0:
                continue
            inst = lab == l
            frac = (inst & keep_region).sum() / inst.sum()
            if frac < 0.5:
                rm |= inst
        cv2.imwrite(os.path.join(raw_dir, f"{i:06d}.png"), rm.astype(np.uint8) * 255)

    # 時間方向に膨張（検出漏れのフレームを前後で補う）＋空間方向に膨張（輪郭・影の取り残し対策）
    k = a.temporal_dilate
    ks = max(1, int(round(a.dilate * dw / 3840)))
    raw_files = sorted(glob.glob(os.path.join(raw_dir, "*.png")))
    cache = {}
    for i in range(n):
        lo, hi = max(0, i - k), min(n, i + k + 1)
        for j in range(lo, hi):
            if j not in cache:
                cache[j] = cv2.imread(raw_files[j], cv2.IMREAD_GRAYSCALE) > 0
        cache.pop(lo - 1, None)
        m = np.any(np.stack([cache[j] for j in range(lo, hi)]), axis=0)
        m = wrap_dilate(m, ks)
        cv2.imwrite(os.path.join(out_dir, f"{i:06d}.png"), m.astype(np.uint8) * 255)
    print(f"マスク作成完了: {out_dir}")


def make_preview(a, meta):
    """赤 = 消す人物、緑 = 残す領域（撮影者など）"""
    work = a.work
    pw = even(min(1920, meta["det_w"]))
    ph = even(meta["det_h"] * pw / meta["det_w"])
    keep = np.load(os.path.join(work, "keep_region.npy"))
    keep = cv2.resize(keep.astype(np.uint8), (pw, ph), interpolation=cv2.INTER_NEAREST) > 0
    masks = sorted(glob.glob(os.path.join(work, "masks", "*.png")))
    rd = FrameReader(meta["input"], pw, ph, meta["start"], meta["duration"])
    wr = FrameWriter(os.path.join(work, "preview.mp4"), pw, ph, meta["fps"],
                     "-c:v libx264 -preset veryfast -crf 23 -pix_fmt yuv420p")
    for mf in masks:
        f = rd.read()
        if f is None:
            break
        m = cv2.resize(cv2.imread(mf, cv2.IMREAD_GRAYSCALE), (pw, ph),
                       interpolation=cv2.INTER_NEAREST) > 0
        o = f.copy()
        o[m] = (0.4 * o[m] + 0.6 * np.array([0, 0, 255])).astype(np.uint8)
        o[keep] = (0.7 * o[keep] + 0.3 * np.array([0, 255, 0])).astype(np.uint8)
        wr.write(o)
    rd.close()
    wr.close()
    print(f"プレビュー: {os.path.join(work, 'preview.mp4')}  （赤=消す / 緑=残す）")


# --------------------------------------------------------------------------
# 2) inpaint
# --------------------------------------------------------------------------

def find_shift(union):
    """人物のいない最も広い経度の中央がつなぎ目（x=0）に来るような回転量を返す"""
    w = union.shape[1]
    occ = np.where(union.any(axis=0))[0]
    if len(occ) == 0 or len(occ) == w:
        return 0
    gaps = np.diff(np.r_[occ, occ[0] + w])
    k = int(np.argmax(gaps))
    center = (occ[k] + gaps[k] / 2) % w
    return -int(center)


def compute_boxes(union_rolled, a, W, H):
    """マスクのまとまりごとに、まわりの背景（文脈）を含めた切り出し範囲を決める"""
    merge = max(3, W // 64)
    m = cv2.dilate(union_rolled.astype(np.uint8),
                   cv2.getStructuringElement(cv2.MORPH_RECT, (merge, merge)))
    n, _, stats, _ = cv2.connectedComponentsWithStats(m)
    boxes = []
    for i in range(1, n):
        x, y, w, h, _ = stats[i]
        ctx = int(max(a.context_ratio * max(w, h), a.min_context * W / 7680))
        boxes.append([max(0, x - ctx), max(0, y - ctx),
                      min(W, x + w + ctx), min(H, y + h + ctx)])
    # 重なる範囲は一つにまとめる
    changed = True
    while changed:
        changed = False
        out = []
        while boxes:
            b = boxes.pop()
            for o in boxes:
                if b[0] < o[2] and o[0] < b[2] and b[1] < o[3] and o[1] < b[3]:
                    boxes.remove(o)
                    boxes.append([min(b[0], o[0]), min(b[1], o[1]),
                                  max(b[2], o[2]), max(b[3], o[3])])
                    changed = True
                    break
            else:
                out.append(b)
        boxes = out
    return boxes


def run_propainter(frames, masks, a, tmp):
    """frames: list of HxWx3 (BGR), masks: list of HxW bool -> 消去後のフレーム"""
    fdir = os.path.join(tmp, "clip")
    mdir = os.path.join(tmp, "clip_mask")
    odir = os.path.join(tmp, "out")
    for d in (fdir, mdir, odir):
        shutil.rmtree(d, ignore_errors=True)
        os.makedirs(d)
    for i, (f, m) in enumerate(zip(frames, masks)):
        cv2.imwrite(os.path.join(fdir, f"{i:05d}.png"), f)
        cv2.imwrite(os.path.join(mdir, f"{i:05d}.png"), m.astype(np.uint8) * 255)

    if a.inpainter == "opencv":  # 動作確認用（品質は低い）
        return [cv2.inpaint(f, m.astype(np.uint8) * 255, 5, cv2.INPAINT_TELEA)
                for f, m in zip(frames, masks)]

    cmd = [a.propainter_python, "inference_propainter.py",
           "-i", fdir, "-m", mdir, "-o", odir, "--save_frames",
           "--mask_dilation", str(a.pp_mask_dilation),
           "--subvideo_length", str(a.subvideo_length),
           "--neighbor_length", str(a.neighbor_length),
           "--ref_stride", str(a.ref_stride),
           "--raft_iter", str(a.raft_iter)]
    if not a.no_fp16:
        cmd.append("--fp16")
    res = subprocess.run(cmd, cwd=a.propainter_dir, capture_output=True, text=True)
    outs = sorted(glob.glob(os.path.join(odir, "*", "frames", "*.png")))
    if res.returncode != 0 or len(outs) != len(frames):
        print(res.stdout[-3000:], res.stderr[-3000:], file=sys.stderr)
        raise RuntimeError("ProPainter の実行に失敗しました（GPU メモリ不足なら --max-side を下げてください）")
    return [cv2.imread(p) for p in outs]


def process_chunk(frames, masks, core, a, tmp):
    """frames/masks: 前後の文脈フレームを含むリスト。core: 書き換えるフレームの範囲（slice）"""
    H, W = masks[0].shape
    union = np.any(np.stack(masks), axis=0)
    if not union.any():
        return 0
    shift = find_shift(union)
    boxes = compute_boxes(np.roll(union, shift, axis=1), a, W, H)
    for (x0, y0, x1, y1) in boxes:
        cols = (np.arange(x0, x1) - shift) % W  # 回転後の座標 -> 元の座標
        bw, bh = x1 - x0, y1 - y0
        s = min(1.0, a.max_side / max(bw, bh))
        tw, th = max(16, int(bw * s) // 8 * 8), max(16, int(bh * s) // 8 * 8)
        cf, cm = [], []
        for f, m in zip(frames, masks):
            cf.append(cv2.resize(f[y0:y1, cols], (tw, th), interpolation=cv2.INTER_AREA))
            mm = cv2.resize(m[y0:y1, cols].astype(np.float32), (tw, th), interpolation=cv2.INTER_AREA)
            cm.append(mm > 0.01)
        outs = run_propainter(cf, cm, a, tmp)

        # 元の解像度に戻し、マスクの周辺だけをぼかして合成
        d = int(np.ceil((a.pp_mask_dilation + 2) / s))
        kd = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * d + 1, 2 * d + 1))
        for i in range(core.start, core.stop):
            mcrop = masks[i][y0:y1, cols]
            if not mcrop.any():
                continue
            alpha = cv2.dilate(mcrop.astype(np.uint8), kd).astype(np.float32)
            alpha = cv2.GaussianBlur(alpha, (0, 0), max(1.0, d / 2))[..., None]
            up = cv2.resize(outs[i], (bw, bh), interpolation=cv2.INTER_CUBIC).astype(np.float32)
            orig = frames[i][y0:y1, cols].astype(np.float32)
            frames[i][y0:y1, cols] = np.clip(alpha * up + (1 - alpha) * orig, 0, 255).astype(np.uint8)
    return len(boxes)


def cmd_inpaint(a):
    work = a.work
    with open(os.path.join(work, "meta.json")) as fp:
        meta = json.load(fp)
    W, H = meta["width"], meta["height"]
    if a.out_width:
        W, H = even(min(a.out_width, W)), even(H * min(a.out_width, W) / W)
    mask_files = sorted(glob.glob(os.path.join(work, "masks", "*.png")))
    n = len(mask_files)
    N, C = a.chunk, a.context

    def load_mask(i):
        m = cv2.imread(mask_files[i], cv2.IMREAD_GRAYSCALE)
        return cv2.resize(m, (W, H), interpolation=cv2.INTER_NEAREST) > 0

    check_encoder(a.enc_args, W, H)
    rd = FrameReader(meta["input"], W, H, meta["start"], meta["duration"])
    tmp_video = os.path.join(work, "_video_only.mp4")
    wr = FrameWriter(tmp_video, W, H, meta["fps"], a.enc_args)
    tmp = tempfile.mkdtemp(prefix="pp_", dir=work)

    buf, buf_start = [], 0  # buf[k] = フレーム buf_start + k
    eof = False
    t0 = time.time()
    for s in range(0, n, N):
        e = min(n, s + N)
        while not eof and buf_start + len(buf) < min(n, e + C):
            f = rd.read()
            if f is None:
                eof = True
                break
            buf.append(f)
        lo = max(buf_start, s - C)
        hi = buf_start + len(buf)
        if hi <= s:
            break
        frames = buf[lo - buf_start:hi - buf_start]
        masks = [load_mask(i) for i in range(lo, hi)]
        nb = process_chunk(frames, masks, slice(s - lo, min(e, hi) - lo), a, tmp)
        for i in range(s, min(e, hi)):
            wr.write(buf[i - buf_start])
        drop = max(0, (e - C) - buf_start)  # 次のチャンクの文脈に使う分だけ残す
        buf = buf[drop:]
        buf_start += drop
        el = time.time() - t0
        print(f"  inpaint: {min(e, hi)}/{n} frames, 領域 {nb} 個, 経過 {el / 60:.1f} 分, "
              f"残り約 {el / min(e, hi) * (n - min(e, hi)) / 60:.1f} 分", flush=True)
    rd.close()
    wr.close()
    shutil.rmtree(tmp, ignore_errors=True)
    mux_audio(tmp_video, meta["input"], a.output, meta["start"], meta["duration"])
    os.remove(tmp_video)
    print(f"完了: {a.output}")
    print("※ 360度動画としてのメタデータは付いていません。YouTube などで360度として扱うには"
          " Spatial Media Metadata Injector で付与してください。")


# --------------------------------------------------------------------------

def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    def common(sp):
        sp.add_argument("--work", default="work", help="作業ディレクトリ")

    d = sub.add_parser("detect", help="人物検出とマスク作成、プレビュー出力")
    common(d)
    d.add_argument("input", help="正距円筒図法の MP4（DJI Studio で書き出したもの）")
    d.add_argument("--start", type=float, help="開始位置（秒）")
    d.add_argument("--duration", type=float, help="処理する長さ（秒）")
    d.add_argument("--yolo-model", default="yolo11x-seg.pt")
    d.add_argument("--det-width", type=int, default=3840, help="検出に使う横解像度")
    d.add_argument("--imgsz", type=int, default=1920, help="YOLO の入力サイズ（大きいほど遠くの人も拾える）")
    d.add_argument("--conf", type=float, default=0.25)
    d.add_argument("--device", default=None, help="例: 0, cpu")
    d.add_argument("--keep-persist", type=float, default=0.6,
                   help="この割合以上のフレームで同じ場所に写る人物を撮影者とみなして残す（0 で無効）")
    d.add_argument("--keep", action="append",
                   help="残す範囲 'yaw0:yaw1:pitch0:pitch1'（度）。複数指定可")
    d.add_argument("--dilate", type=int, default=15, help="マスクの膨張量（3840 幅換算の px）")
    d.add_argument("--temporal-dilate", type=int, default=2, help="前後何フレームのマスクを重ねるか")

    m = sub.add_parser("remask", help="検出をやり直さずにマスクの条件だけ変える")
    common(m)
    for args, kw in [(("--keep-persist",), dict(type=float, default=0.6)),
                     (("--keep",), dict(action="append")),
                     (("--dilate",), dict(type=int, default=15)),
                     (("--temporal-dilate",), dict(type=int, default=2))]:
        m.add_argument(*args, **kw)

    i = sub.add_parser("inpaint", help="ProPainter で消去して書き出し")
    common(i)
    i.add_argument("-o", "--output", default="output.mp4")
    i.add_argument("--propainter-dir", default="ProPainter", help="ProPainter を clone した場所")
    i.add_argument("--propainter-python", default=sys.executable)
    i.add_argument("--inpainter", choices=["propainter", "opencv"], default="propainter")
    i.add_argument("--out-width", type=int, help="出力の横解像度（試験用に 3840 などへ下げる）")
    i.add_argument("--max-side", type=int, default=960,
                   help="ProPainter に渡す領域の長辺（RTX3060: 960 程度、A6000: 1600〜1920）")
    i.add_argument("--chunk", type=int, default=60, help="一度に処理するフレーム数")
    i.add_argument("--context", type=int, default=10, help="チャンク前後に付ける文脈フレーム数")
    i.add_argument("--context-ratio", type=float, default=0.6, help="人物の大きさに対する周辺背景の割合")
    i.add_argument("--min-context", type=int, default=256, help="周辺背景の最小幅（8K 換算 px）")
    i.add_argument("--pp-mask-dilation", type=int, default=4)
    i.add_argument("--subvideo-length", type=int, default=80)
    i.add_argument("--neighbor-length", type=int, default=10)
    i.add_argument("--ref-stride", type=int, default=10)
    i.add_argument("--raft-iter", type=int, default=20)
    i.add_argument("--no-fp16", action="store_true")
    i.add_argument("--enc-args", default="-c:v libx264 -preset medium -crf 16 -pix_fmt yuv420p",
                   help="ffmpeg のエンコード設定（例: '-c:v hevc_nvenc -cq 18 -preset p5'）")

    a = p.parse_args()
    if a.cmd == "detect":
        cmd_detect(a)
    elif a.cmd == "remask":
        with open(os.path.join(a.work, "meta.json")) as fp:
            meta = json.load(fp)
        build_masks(a, meta)
        make_preview(a, meta)
    else:
        a.propainter_dir = os.path.abspath(a.propainter_dir)
        cmd_inpaint(a)


if __name__ == "__main__":
    main()
