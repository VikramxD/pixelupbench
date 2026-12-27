"""Reading and writing video through ffmpeg, always BT.709 and frame-exact."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Iterable, Iterator, Sequence

import numpy as np

COLOUR = ["-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-color_range", "tv"]
LOSSLESS = ["-c:v", "libx264", "-preset", "veryfast", "-qp", "0", "-bf", "0", "-g", "24", "-pix_fmt", "yuv444p", *COLOUR]
TO_RGB = "scale=in_color_matrix=bt709:in_range=tv:out_range=pc:flags=lanczos+accurate_rnd+full_chroma_int"
TO_YUV = "scale=out_color_matrix=bt709:out_range=tv:flags=lanczos+accurate_rnd+full_chroma_int"


def ffmpeg(args: Sequence[str], **options) -> subprocess.CompletedProcess:
    done = subprocess.run(
        ["ffmpeg", "-hide_banner", "-nostdin", "-loglevel", "error", "-y", *map(str, args)],
        capture_output=True, **options,
    )
    if done.returncode:
        raise RuntimeError(f"ffmpeg failed: {done.stderr.decode(errors='replace').strip()[-800:]}")
    return done


def probe(path: Path | str) -> dict:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_packets", "-show_entries",
         "stream=width,height,r_frame_rate,nb_read_packets,pix_fmt,codec_name", "-of", "json", str(path)],
        capture_output=True, check=True,
    ).stdout
    stream = json.loads(out)["streams"][0]
    stream["frames"] = int(stream.pop("nb_read_packets"))
    return stream


def fingerprint(path: Path) -> str:
    """Changes when a video is made again."""
    return f"{path.stat().st_size}-{path.stat().st_mtime_ns}"


def read(path: Path, brightness: bool = False) -> Iterator[np.ndarray]:
    """uint8 RGB frames, one at a time. With ``brightness``, only the stored luma, which is much faster."""
    info = probe(path)
    shape = (info["height"], info["width"]) + (() if brightness else (3,))
    size = int(np.prod(shape))
    process = subprocess.Popen(
        ["ffmpeg", "-loglevel", "error", "-nostdin", "-i", str(path), "-vf", "extractplanes=y" if brightness else TO_RGB,
         "-f", "rawvideo", "-pix_fmt", "gray" if brightness else "rgb24", "pipe:1"], stdout=subprocess.PIPE,
    )
    try:
        for index in range(info["frames"]):
            data = process.stdout.read(size)
            if len(data) != size:
                raise RuntimeError(f"{path} ended after {index} of {info['frames']} frames")
            yield np.frombuffer(data, np.uint8).reshape(shape)
    finally:
        process.stdout.close()
        process.kill()
        process.wait()


def write(path: Path, frames: Iterable[np.ndarray], fps: int, codec: Sequence[str] = LOSSLESS) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    process = None
    for frame in frames:
        if process is None:
            height, width = frame.shape[:2]
            process = subprocess.Popen(
                ["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{height}",
                 "-r", str(fps), "-i", "pipe:0", "-vf", TO_YUV, *codec, str(path)], stdin=subprocess.PIPE,
            )
        process.stdin.write(np.ascontiguousarray(frame).tobytes())
    process.stdin.close()
    if process.wait():
        raise RuntimeError(f"could not write {path}")
