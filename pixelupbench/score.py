"""Scores finished videos. See METHOD.md for what each number means and which ones decide.

LPIPS and DISTS compare with the original. Flicker compares how much a moving point changes
from frame to frame with how much it changes in the original. Fidelity shrinks the result
back and compares it with what the model was given, so it needs no original.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Callable, Iterator

import numpy as np
import torch
import torch.nn.functional as F

from . import beat, truth, video
from .catalog import Catalog, Clip

IMAGE_EVERY = 2  # LPIPS, DISTS and MUSIQ on every second frame
PAIR_EVERY = 4  # flicker on every fourth pair of neighbouring frames
FLOW_WIDTH = 960
VERSION = 2  # raise it when a measurement changes, and everything is scored again


def tensor(frame: np.ndarray, device: str) -> torch.Tensor:
    return torch.from_numpy(frame.copy()).to(device).permute(2, 0, 1)[None].float().div_(255)


def luma(x: torch.Tensor) -> torch.Tensor:
    return (x * x.new_tensor([0.2126, 0.7152, 0.0722]).view(1, 3, 1, 1)).sum(1, keepdim=True)


def psnr(a: torch.Tensor, b: torch.Tensor) -> float:
    error = F.mse_loss(a, b).item()
    return 100.0 if error < 1e-10 else -10 * math.log10(error)


def ssim(a: torch.Tensor, b: torch.Tensor) -> float:
    """Standard SSIM: 11x11 Gaussian window, sigma 1.5, on luma in 0..1."""
    axis = torch.arange(11, device=a.device, dtype=a.dtype) - 5
    line = torch.exp(-axis**2 / (2 * 1.5**2))
    line = line / line.sum()

    def blur(x):
        return F.conv2d(F.conv2d(x, line.view(1, 1, 1, -1)), line.view(1, 1, -1, 1))

    mean_a, mean_b = blur(a), blur(b)
    var_a, var_b = blur(a * a) - mean_a**2, blur(b * b) - mean_b**2
    both = blur(a * b) - mean_a * mean_b
    c1, c2 = 0.01**2, 0.03**2
    return (((2 * mean_a * mean_b + c1) * (2 * both + c2)) / ((mean_a**2 + mean_b**2 + c1) * (var_a + var_b + c2))).mean().item()


def warp(image: torch.Tensor, flow: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample ``image`` where ``flow`` points. Also returns where that lands inside the picture."""
    _, _, height, width = image.shape
    y, x = torch.meshgrid(
        torch.arange(height, device=image.device), torch.arange(width, device=image.device), indexing="ij"
    )
    px, py = x + flow[:, 0], y + flow[:, 1]
    grid = torch.stack((2 * px / (width - 1) - 1, 2 * py / (height - 1) - 1), dim=-1)
    inside = ((px >= 0) & (px <= width - 1) & (py >= 0) & (py <= height - 1))[:, None]
    return F.grid_sample(image, grid, align_corners=True, padding_mode="border"), inside


class RaftFlow:
    """Optical flow from torchvision's RAFT, computed at reduced width and scaled up again."""

    def __init__(self, device: str):
        from torchvision.models.optical_flow import Raft_Large_Weights, raft_large

        self.net = raft_large(weights=Raft_Large_Weights.DEFAULT).eval().to(device)

    def __call__(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        height, width = a.shape[-2:]
        small = (round(height * FLOW_WIDTH / width / 8) * 8, FLOW_WIDTH)
        a, b = (F.interpolate(x, small, mode="bilinear", antialias=True) * 2 - 1 for x in (a, b))
        flow = F.interpolate(self.net(a, b)[-1], (height, width), mode="bilinear")
        return flow * flow.new_tensor([width / small[1], height / small[0]]).view(1, 2, 1, 1)


def motion(guide: Path, flow_of: Callable, device: str) -> dict[int, tuple[torch.Tensor, torch.Tensor]]:
    """Flow and a mask of trustworthy pixels for the measured frame pairs of a clip, kept on the CPU."""
    pairs, previous = {}, None
    for index, frame in enumerate(video.read(guide)):
        current = tensor(frame, device)
        if previous is not None and (index - 1) % PAIR_EVERY == 0:
            forward, backward = flow_of(previous, current), flow_of(current, previous)
            returned, inside = warp(backward, forward)
            gap = (forward + returned).square().sum(1, keepdim=True)
            size = forward.square().sum(1, keepdim=True) + returned.square().sum(1, keepdim=True)
            pairs[index - 1] = (forward.half().cpu(), (inside & (gap < 0.01 * size + 0.5)).cpu())
        previous = current
    return pairs


def flicker(path: Path, pairs: dict, device: str) -> float:
    """Mean change, in 8-bit steps, of a point followed along the motion of the guide clip."""
    changes, previous = [], None
    for index, frame in enumerate(video.read(path)):
        current = luma(tensor(frame, device))
        if previous is not None and index - 1 in pairs:
            flow, mask = pairs[index - 1]
            followed, _ = warp(current, flow.to(device).float())
            mask = mask.to(device)
            if mask.any():
                changes.append((followed - previous).abs()[mask].mean().item() * 255)
        previous = current
    return float(np.mean(changes)) if changes else float("nan")


def score_file(result: Path, given: Path, reference: Path | None, pairs: dict, metrics: dict[str, Callable],
               device: str) -> dict:
    values: dict[str, list[float]] = {}

    def note(name: str, value: float) -> None:
        values.setdefault(name, []).append(float(value))

    truth: Iterator = video.read(reference) if reference else iter(())
    with torch.inference_mode():
        for index, (frame, small) in enumerate(zip(video.read(result), video.read(given), strict=True)):
            original = next(truth, None)
            if index % IMAGE_EVERY:
                continue
            x, low = tensor(frame, device), tensor(small, device)
            back = F.interpolate(x, low.shape[-2:], mode="bicubic", antialias=True).clamp(0, 1)
            note("fidelity_psnr", psnr(back, low))
            if original is not None:
                y = tensor(original, device)
                note("psnr", psnr(luma(x), luma(y)))
                note("ssim", ssim(luma(x), luma(y)))
                for name in ("lpips", "dists"):
                    note(name, metrics[name](x, y).item())
            else:
                note("musiq", metrics["musiq"](x).item())
        scores = {name: round(float(np.mean(v)), 5) for name, v in values.items()}
        scores["flicker"] = round(flicker(result, pairs, device), 4)
    return scores


def check_truth(result: Path, reference: Path, clip: Clip, reader, faces, places: dict, scale: float, device: str) -> dict:
    """Text, faces and detail against the original. ``places`` keeps what was found in the original."""
    detail = truth.Detail(scale)
    right = total = 0
    alike = []
    with torch.inference_mode():
        for index, (frame, original) in enumerate(zip(video.read(result), video.read(reference), strict=True)):
            if index % truth.DETAIL_EVERY == 0:
                detail.add(luma(tensor(frame, device))[0, 0], luma(tensor(original, device))[0, 0])
            if reader and clip.kind == "text" and index % truth.TEXT_EVERY == 0:
                if ("text", index) not in places:
                    places["text", index] = reader.find(original)
                boxes = [box for box, _ in places["text", index]]
                kept, all_ = truth.text_kept([t for _, t in places["text", index]], reader.read(frame, boxes))
                right, total = right + kept, total + all_
            if faces and clip.kind == "people" and index % truth.FACE_EVERY == 0:
                if ("faces", index) not in places:
                    places["faces", index] = faces.find(original)
                alike += [faces.likeness(face, faces.describe(frame, at)) for at, face in places["faces", index]]
    found = detail.scores()
    if total:
        found.update(text_right=right, text_total=total)
    if alike:
        found.update(face_likeness=round(float(np.mean(alike)), 4), faces=len(alike),
                     faces_same=sum(value >= truth.SAME_PERSON for value in alike))
    return found


def drift(result: Path, given: Path, fps: int, device: str) -> dict:
    """Colour against the input, and the amount of fine detail, for every second of a long clip."""
    colours, details = [], []
    with torch.inference_mode():
        for frame, small in zip(video.read(result), video.read(given), strict=True):
            x, low = tensor(frame, device), tensor(small, device)
            colours.append(((x.mean((0, 2, 3)) - low.mean((0, 2, 3))) * 255).tolist())
            y = luma(x)
            blurred = F.avg_pool2d(F.pad(y, (2, 2, 2, 2), mode="reflect"), 5, 1)
            details.append((y - blurred).abs().mean().item() * 255)
    seconds = range(0, len(details) - len(details) % fps, fps)
    return {
        "colour_by_second": [[round(float(c), 3) for c in np.mean(colours[s: s + fps], 0)] for s in seconds],
        "detail_by_second": [round(float(np.mean(details[s: s + fps])), 4) for s in seconds],
    }


def load_metrics(device: str) -> dict[str, Callable]:
    import pyiqa

    return {name: pyiqa.create_metric(name, device=device) for name in ("lpips", "dists", "musiq")}


def score_track(track: str, catalog: Catalog, data: Path, metrics: dict[str, Callable], flow_of: Callable,
                device: str = "cuda", on_scores: Callable = lambda *_: None, previous: dict | None = None,
                reader=None, faces=None, on_clip: Callable = lambda _: None) -> dict:
    """``{model: {input: scores}}`` for every finished video of a track.

    Rows of a `previous` run are kept while their video and the measurements are the same. A kept row from before
    the beat was measured gets only that added, which needs no GPU. `on_clip` gets all
    scores after each clip, so that a run that is cut off can go on.
    """
    scores: dict = {}
    for clip in catalog.track_clips(track):
        for name in clip.inputs:
            made = {p.parent.name: p for p in sorted((data / "output" / track).glob(f"*/{name}.mp4"))}
            if not made:
                continue
            reference = data / "reference" / f"{clip.key}.mp4" if clip.truth else None
            stamps = {model: f"{VERSION}-{path.stat().st_size}-{path.stat().st_mtime_ns}" for model, path in made.items()}
            kept = {m: (previous or {}).get(m, {}).get(name, {}) for m in made}
            kept = {m: row for m, row in kept.items() if row.get("stamp") == stamps[m]}
            for model, row in kept.items():
                scores.setdefault(model, {})[name] = row
            baseline = made.get("lanczos")
            unmeasured = [m for m in made if "beat_share" not in kept.get(m, {})]
            beats = {}
            if baseline and unmeasured:
                plain = beat.sharpness(baseline)
                beats = {m: beat.beat(plain if m == "lanczos" else beat.sharpness(made[m]), plain) for m in unmeasured}
            for model in kept.keys() & beats.keys():
                scores[model][name] = {**kept[model], **beats[model]}
            if len(kept) == len(made):
                if beats:
                    on_clip(scores)
                continue
            guide = reference or baseline
            if guide is None:
                raise RuntimeError("run the lanczos baseline before scoring clips that have no original")
            if reference and video.probe(reference)["width"] != video.probe(next(iter(made.values())))["width"]:
                raise RuntimeError(f"{track} is not at the size of the originals, so it can't be scored")
            with torch.inference_mode():
                pairs = motion(guide, flow_of, device)
                original_flicker = flicker(guide, pairs, device)
            places: dict = {}
            given = data / "input" / f"{name}.mp4"
            for model, path in made.items():
                if model in kept:
                    continue
                row = score_file(path, given, reference, pairs, metrics, device)
                row["flicker_of_guide"] = round(original_flicker, 4)
                if reference:
                    scale = video.probe(reference)["width"] / video.probe(given)["width"]
                    row.update(check_truth(path, reference, clip, reader, faces, places, scale, device))
                row.update(beats.get(model, {}))
                if clip.frames:
                    row.update(drift(path, given, catalog.fps, device))
                row["stamp"] = stamps[model]
                scores.setdefault(model, {})[name] = row
                on_scores(model, name, row)
            on_clip(scores)
    return scores
