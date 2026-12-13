"""ffmpeg / ffprobe による 360 度動画のフレーム取り出し."""

from __future__ import annotations

import json
import shutil
import subprocess
from dataclasses import dataclass

import cv2
import numpy as np

__all__ = ["VideoInfo", "probe", "extract_frame", "scan_frames", "require_ffmpeg"]


def require_ffmpeg() -> None:
    for exe in ("ffmpeg", "ffprobe"):
        if shutil.which(exe) is None:
            raise RuntimeError(f"{exe} が PATH にありません。ffmpeg をインストールしてください。")


@dataclass
class VideoInfo:
    width: int
    height: int
    fps: float
    duration: float
    n_frames: int

    def frame_to_time(self, frame: float) -> float:
        """フレーム番号 → そのフレームの中央の時刻 [s]。"""
        return (float(frame) + 0.5) / self.fps

    def time_to_frame(self, t: float) -> int:
        return int(round(float(t) * self.fps))


def probe(path: str) -> VideoInfo:
    require_ffmpeg()
    out = subprocess.run(
        [
            "ffprobe", "-v", "error", "-select_streams", "v:0",
            "-show_streams", "-show_format", "-print_format", "json", path,
        ],
        capture_output=True, check=True,
    ).stdout
    meta = json.loads(out)
    if not meta.get("streams"):
        raise RuntimeError(f"映像ストリームが見つかりません: {path}")
    st = meta["streams"][0]
    num, _, den = st.get("avg_frame_rate", "0/1").partition("/")
    fps = float(num) / float(den) if den and float(den) else 0.0
    if fps <= 0:
        num, _, den = st.get("r_frame_rate", "30/1").partition("/")
        fps = float(num) / float(den) if den and float(den) else 30.0
    duration = float(st.get("duration") or meta.get("format", {}).get("duration") or 0.0)
    n_frames = int(st.get("nb_frames") or round(duration * fps))
    return VideoInfo(int(st["width"]), int(st["height"]), fps, duration, n_frames)


def _run(cmd: list[str]) -> bytes:
    proc = subprocess.run(cmd, capture_output=True)
    if proc.returncode != 0:
        msg = proc.stderr.decode("utf-8", "replace").strip().splitlines()
        raise RuntimeError("ffmpeg が失敗しました: " + (msg[-1] if msg else "不明なエラー"))
    return proc.stdout


def extract_frame(
    path: str,
    time: float | None = None,
    frame: int | None = None,
    info: VideoInfo | None = None,
    exact: bool = False,
) -> np.ndarray:
    """1 フレームを BGR uint8 で取り出す。

    既定は時刻シーク (``-ss``)。``frame`` 指定時はフレーム中央の時刻に換算するので、
    通常は厳密に一致するが、可変フレームレートなどでは +-1 フレームずれ得る。
    ``exact=True`` にすると先頭から復号してフレーム番号で厳密に選ぶ (遅い)。
    """
    require_ffmpeg()
    if (time is None) == (frame is None):
        raise ValueError("time か frame のどちらか一方を指定してください")
    tail = ["-frames:v", "1", "-f", "image2pipe", "-c:v", "png", "-"]
    if exact:
        if frame is None:
            info = info or probe(path)
            frame = info.time_to_frame(time)
        cmd = ["ffmpeg", "-v", "error", "-i", path,
               "-vf", f"select=eq(n\\,{int(frame)})", "-fps_mode", "passthrough", *tail]
    else:
        if time is None:
            info = info or probe(path)
            time = info.frame_to_time(frame)
        cmd = ["ffmpeg", "-v", "error", "-ss", f"{time:.6f}", "-i", path, *tail]
    data = _run(cmd)
    img = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        where = f"frame={frame}" if frame is not None else f"t={time}"
        raise RuntimeError(f"フレームを取り出せませんでした ({where})。範囲外かもしれません。")
    return img


def scan_frames(
    path: str,
    start: float = 0.0,
    end: float | None = None,
    step: int = 2,
    work_width: int = 512,
    info: VideoInfo | None = None,
):
    """低解像度で間引きながら連続的に読み出す (自動フレーム選択用)。

    Yields
    ------
    (frame_index, time, img)
        ``frame_index`` / ``time`` は ``-ss`` の着地点を起点にした概算値。
    """
    require_ffmpeg()
    info = info or probe(path)
    w = int(work_width)
    h = int(round(w * info.height / info.width / 2)) * 2
    cmd = ["ffmpeg", "-v", "error", "-ss", f"{float(start):.6f}"]
    if end is not None:
        cmd += ["-t", f"{max(0.0, float(end) - float(start)):.6f}"]
    cmd += [
        "-i", path,
        "-vf", f"select=not(mod(n\\,{int(step)})),scale={w}:{h}",
        "-fps_mode", "passthrough", "-f", "rawvideo", "-pix_fmt", "bgr24", "-",
    ]
    frame_bytes = w * h * 3
    base = info.time_to_frame(start)
    with subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE) as proc:
        i = 0
        while True:
            buf = proc.stdout.read(frame_bytes)
            if len(buf) < frame_bytes:
                break
            idx = base + i * int(step)
            yield idx, idx / info.fps, np.frombuffer(buf, dtype=np.uint8).reshape(h, w, 3).copy()
            i += 1
        proc.stdout.close()
        proc.wait()
