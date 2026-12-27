"""Builds the test clips from their public sources.

For a clip with a known original:

    reference/<clip>.mp4          1920x1080, lossless: the truth that results are compared with
    input/<clip>.clean.mp4        480x270, a plain downscale of the reference
    input/<clip>.compressed.mp4   the same, after a low-quality H.264 encode
    input/<clip>.large.mp4        960x540, for the 4K runs, because no model here goes beyond 4x

For a clip that really is low quality there is only ``input/<clip>.source.mp4``.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import tempfile
import urllib.request
import zipfile
from pathlib import Path

import numpy as np

from . import texts, video
from .catalog import REFERENCE_SIZE, Catalog, Clip

SCALE = 4
WEB_ENCODE = ["-c:v", "libx264", "-preset", "medium", "-crf", "32", "-pix_fmt", "yuv420p", *video.COLOUR]
CROP_16_9 = "crop='min(iw,floor(ih*16/9/2)*2)':'min(ih,floor(iw*9/16/2)*2)'"


AGENT = {"User-Agent": "video-benchmark/1.0"}  # some hosts refuse clients without a name


def fetch_film(film: dict, folder: Path) -> str:
    """A path or URL that ffmpeg can read. Films are downloaded once, and unpacked if zipped. Only the huge raw files
    are read from where they are, because their clips start at the first frame."""
    url = film.get("url")
    if not url:  # an archive.org item: take its largest video
        item = film["archive"]
        with urllib.request.urlopen(urllib.request.Request(f"https://archive.org/metadata/{item}", headers=AGENT), timeout=60) as reply:
            files = json.load(reply)["files"]
        videos = [f for f in files if f["name"].lower().endswith((".mpeg", ".mpg", ".mp4", ".mov", ".avi"))]
        best = max(videos, key=lambda f: int(f.get("size", 0)))
        url = f"https://archive.org/download/{item}/{urllib.request.quote(best['name'])}"
    if url.endswith(".y4m"):
        return url
    folder.mkdir(parents=True, exist_ok=True)
    archive = folder / urllib.request.unquote(url.rsplit("/", 1)[1])
    if not archive.exists():
        partial = archive.with_suffix(".part")
        with urllib.request.urlopen(urllib.request.Request(url, headers=AGENT), timeout=60) as reply, open(partial, "wb") as target:
            shutil.copyfileobj(reply, target, 1 << 22)
        partial.replace(archive)
    if archive.suffix != ".zip":
        return str(archive)
    with zipfile.ZipFile(archive) as bundle:
        name = next(n for n in bundle.namelist() if n.endswith((".mp4", ".mov")) and "/." not in n)
        unpacked = folder / Path(name).name
        if not unpacked.exists():
            with bundle.open(name) as source, open(unpacked, "wb") as target:
                shutil.copyfileobj(source, target, 1 << 22)
    return str(unpacked)


def contact_sheet(
    source: str, target: Path, every: float, columns: int = 8, rows: int = 10, start: float = 0, count: int | None = None
) -> None:
    """Small stills with their times, for choosing where a clip starts. `count` stills from `start`, or the whole film."""
    if count is None:
        duration = float(subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", source],
            capture_output=True, check=True, text=True,
        ).stdout.strip() or 0)
        count = min(columns * rows, max(1, int(duration / every)))
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as scratch:
        for index in range(count):
            at = round(start + index * every, 2)
            video.ffmpeg([
                "-ss", at, "-i", source, "-frames:v", 1, "-vf",
                f"scale=240:-2,drawtext=text='{at:g}s':x=4:y=4:fontsize=20:fontcolor=white:box=1:boxcolor=black",
                f"{scratch}/{index:04d}.jpg",
            ])
        video.ffmpeg([
            "-i", f"{scratch}/%04d.jpg", "-vf", f"tile={columns}x{-(-count // columns)}", "-frames:v", 1, target,
        ])


def cut(source: str, clip: Clip, catalog: Catalog, target: Path) -> None:
    """Take the chosen seconds, crop to 16:9 and bring them to a fixed size and frame rate."""
    film = clip.film
    chain = [f"fps={catalog.fps}"]
    if step := film.get("retime"):  # every nth frame, played at our speed: slower than life, but without uneven steps
        chain = [f"framestep={step}", f"settb=1/{catalog.fps}", "setpts=N", *chain]
    if film.get("interlaced"):
        chain.insert(0, "bwdif=mode=send_frame:deint=all")
    if film.get("telecine"):  # 24 film frames spread over 30 video frames: put them together again
        chain = ["fieldmatch=order=tff", "yadif=deint=interlaced", "decimate", *chain]
    if edge := film.get("edge"):  # black or damaged columns at the sides
        chain.append(f"crop=iw-{2 * edge}:ih")
    if clip.truth:
        chain += [CROP_16_9, f"scale={REFERENCE_SIZE[0]}:{REFERENCE_SIZE[1]}:flags=lanczos"]
    else:  # keep the real pixels: only an even crop, and square pixels if the source has others
        chain += ["scale='if(gt(sar,0),round(iw*sar/2)*2,iw)':ih:flags=lanczos", "setsar=1", CROP_16_9]
    target.parent.mkdir(parents=True, exist_ok=True)
    video.ffmpeg([
        "-ss", clip.start, "-i", source, "-map", "0:v:0", "-an", "-frames:v", catalog.length(clip),
        "-vf", ",".join([*chain, video.TO_YUV, "setsar=1", "format=yuv444p"]), *video.LOSSLESS, target,
    ])


def shrink(reference: Path, folder: Path, key: str) -> None:
    width, height = REFERENCE_SIZE[0] // SCALE, REFERENCE_SIZE[1] // SCALE
    clean = folder / f"{key}.clean.mp4"
    folder.mkdir(parents=True, exist_ok=True)
    video.ffmpeg(["-i", reference, "-vf", f"scale={width}:{height}:flags=bicubic+accurate_rnd", *video.LOSSLESS, clean])
    video.ffmpeg([
        "-i", reference, "-vf", f"scale={width * 2}:{height * 2}:flags=bicubic+accurate_rnd", *video.LOSSLESS,
        folder / f"{key}.large.mp4",
    ])
    with tempfile.TemporaryDirectory() as scratch:
        web = Path(scratch) / "web.mp4"
        video.ffmpeg(["-i", clean, *WEB_ENCODE, web])
        video.ffmpeg(["-i", web, *video.LOSSLESS, folder / f"{key}.compressed.mp4"])


def render_text(target: Path, frames: int, fps: int) -> None:
    """A sheet of text in many sizes, moving slowly. Shows whether a model invents letters."""
    from PIL import Image, ImageDraw, ImageFont

    width, height = REFERENCE_SIZE
    over = 2  # drawn at twice the size, so that motion is in half-pixel steps
    sheet = Image.new("RGB", ((width + frames) * over, (height + frames // 2 + 1) * over), (236, 231, 219))
    draw = ImageDraw.Draw(sheet)
    lines = [
        (120, "PLATFORM 9 - Mind the gap"), (84, "Open daily 07:30-22:45, closed 25 December"),
        (60, "Quick brown foxes jump over 13 lazy dogs"), (44, "Invoice no. 4817-B · Total $1,296.50 · Due 08/03"),
        (34, "Serial: X7K2-QM94-81VR-0O1I  Batch 5S8B  Rev. C"),
        (26, "Shake well before use. Store below 25 °C. Keep out of reach of children."),
        (20, "The small print: terms apply, see section 4.2(b), page 118, for the full list of exceptions."),
        (15, "If you can read this line in the upscaled video, the model kept what was there and did not guess."),
    ]
    split = 660 * over  # dark ink on paper above, light on dark below
    draw.rectangle((0, split, sheet.width, sheet.height), fill=(28, 62, 110))
    y = 30 * over
    for size, text in [*lines, *lines[3:]]:
        if y < split < y + size * 1.3 * over:
            y = split + 20 * over
        font = ImageFont.load_default(size=size * over)
        for x in range(60 * over, sheet.width, int(draw.textlength(text, font=font)) + 80 * over):
            draw.text((x, y), text, font=font, fill=(24, 24, 28) if y < split else (250, 250, 250))
        y += int(size * 1.45) * over + 14 * over
    canvas = np.asarray(sheet)

    def moving():
        for index in range(frames):
            x, top = index, index // 2
            window = canvas[top: top + height * over, x: x + width * over].astype(np.uint16)
            yield ((window[::2, ::2] + window[1::2, ::2] + window[::2, 1::2] + window[1::2, 1::2] + 2) // 4).astype(np.uint8)

    video.write(target, moving(), fps)


def built(clip: Clip, data: Path) -> bool:
    """Whether the files of a clip are there. They stay as they are once a model has seen them."""
    needed = [data / "input" / f"{name}.mp4" for name in clip.inputs]
    if clip.truth:
        needed.append(data / "reference" / f"{clip.key}.mp4")
    return all(path.exists() for path in needed)


def build(clip: Clip, catalog: Catalog, data: Path, films: Path) -> None:
    """Make the files of one clip. AI clips must already have been generated."""
    if clip.truth:
        reference = data / "reference" / f"{clip.key}.mp4"
        if clip.generator == "text":
            render_text(reference, catalog.frames, catalog.fps)
        elif clip.generator in texts.DRAWN:
            video.write(reference, texts.DRAWN[clip.generator](catalog.frames), catalog.fps)
        else:
            cut(fetch_film(clip.film, films), clip, catalog, reference)
            if clip.generator:  # text on top of the film
                plain = reference.with_suffix(".film.mp4")
                reference.replace(plain)
                video.write(reference, texts.LAID_OVER[clip.generator](catalog.frames, video.read(plain)), catalog.fps)
                plain.unlink()
        shrink(reference, data / "input", clip.key)
        made = [reference]
    else:
        target = data / "input" / f"{clip.key}.source.mp4"
        if clip.generator:
            if not target.exists():
                raise RuntimeError(f"{clip.key} has to be generated first")
        else:
            cut(fetch_film(clip.film, films), clip, catalog, target)
        made = [target]
    for path in made:
        frames = video.probe(path)["frames"]
        if clip.kind != "AI video" and frames != catalog.length(clip):
            raise RuntimeError(f"{path.name} has {frames} frames, expected {catalog.length(clip)}")


def fingerprints(data: Path, clips) -> dict[str, str]:
    """SHA-256 of every clip file, published so that anyone can check they have the same clips."""
    files = sorted([*(data / "reference").glob("*.mp4"), *(data / "input").glob("*.mp4")])
    return {str(p.relative_to(data)): hashlib.sha256(p.read_bytes()).hexdigest() for p in files if p.name.split(".")[0] in clips}
