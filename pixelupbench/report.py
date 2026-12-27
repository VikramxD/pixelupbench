"""Turns raw results into the published tables. The rules are fixed in METHOD.md."""

from __future__ import annotations

import json
import math
from collections import Counter
from pathlib import Path
from typing import Optional

from .catalog import CONDITIONS, Catalog

CLOSE_CALL = 0.05  # differences below 5% are called a tie
FLICKER_WARNING = 1.25  # 25% more frame-to-frame change than the original
CLEAR_SHARE, CLEAR_JUMP = 0.5, 0.05  # a steady beat needs both to count

# USD per second on Modal, read on 2026-12-23 from https://modal.com/pricing.
GPU_PRICE = {None: 0.0, "L4": 0.000206, "L40S": 0.000553}
CORE_PRICE, GIB_PRICE = 0.0000131, 0.00000222
CORES, MEMORY_GIB = 6, 64


def hourly(gpu: str) -> float:
    return (GPU_PRICE[gpu] + CORES * CORE_PRICE + MEMORY_GIB * GIB_PRICE) * 3600


def geometric(values: list[float]) -> Optional[float]:
    return math.exp(sum(map(math.log, values)) / len(values)) if values else None


def quality(row: dict, base: dict) -> float:
    """Distance from the original as a share of what plain resizing leaves. Below 1 beats resizing."""
    return (row["lpips"] / base["lpips"] + row["dists"] / base["dists"]) / 2


def running(catalog: Catalog, clips: dict[str, dict], gpu: Optional[str]) -> dict:
    """Speed, memory and cost over clips of one size."""
    fps = sum(v["frames"] for v in clips.values()) / sum(v["seconds"] for v in clips.values())
    found = {
        "fps": round(fps, 2), "peak_memory_gib": max(v["peak_memory_gib"] for v in clips.values()),
        "low_memory_mode": any(v["low_memory_mode"] for v in clips.values()),
    }
    if gpu:
        found["cost_per_minute_usd"] = round(catalog.fps * 60 / fps / 3600 * hourly(gpu), 3)
    return found


def summarise(catalog: Catalog, track: str, raw: dict[str, dict], scores: dict[str, dict]) -> dict:
    """One row per model that was meant to run, whether it worked or not."""
    gpu = catalog.tracks[track].gpu
    rows = {}
    for model in catalog.runs(track):
        record = raw.get(model.key)
        row = {"title": model.title, "type": model.type, "variant_of": model.variant_of, "status": "not run"}
        rows[model.key] = row
        if record is None:
            continue
        if "failure" in record:
            row.update(status="failed", failure=record["failure"])
            continue
        done = {k: v for k, v in record["clips"].items() if "failure" not in v}
        failed = {k: v["failure"] for k, v in record["clips"].items() if "failure" in v}
        row["status"] = "ok" if not failed else "partly failed" if done else "failed"
        if failed:
            row["failed_clips"] = failed
        if not done:
            row["failure"] = next(iter(failed.values()))
            continue
        # Speed, memory and cost depend on the size, so clips with an output size of their own are counted apart.
        larger = {k: v for k, v in done.items() if catalog.clips[k.rsplit(".", 1)[0]].output}
        usual = {k: v for k, v in done.items() if k not in larger}
        row.update(running(catalog, usual or larger, None if model.key == "lanczos" else gpu))
        if usual and larger:
            row["larger"] = running(catalog, larger, None if model.key == "lanczos" else gpu)
        row["load_seconds"] = record.get("load_seconds")
        own, base = scores.get(model.key, {}), scores.get("lanczos", {})
        by_kind: dict[str, list[float]] = {}
        by_condition: dict[str, list[float]] = {c: [] for c in CONDITIONS}
        flickers, fidelity = [], []
        for clip in catalog.track_clips(track):
            for name in clip.inputs:
                if name not in own:
                    continue
                fidelity.append(own[name]["fidelity_psnr"])
                if not clip.truth or name not in base:
                    continue
                q = quality(own[name], base[name])
                by_kind.setdefault(clip.kind, []).append(q)
                by_condition[name.rsplit(".", 1)[1]].append(q)
                flickers.append((own[name]["flicker"], own[name]["flicker_of_guide"]))
        everything = [q for values in by_kind.values() for q in values]
        if everything:
            row["quality"] = round(geometric(everything), 4)
            row["quality_by_kind"] = {k: round(geometric(v), 4) for k, v in by_kind.items()}
            row["quality_by_condition"] = {k: round(geometric(v), 4) for k, v in by_condition.items() if v}
            # Totals, not a mean of ratios: a drawn scene that stands still would divide by almost nothing.
            ours, guides = (sum(pair[side] for pair in flickers) for side in (0, 1))
            row["flicker_ratio"] = round(ours / guides, 3)
            row["flicker_warning"] = row["flicker_ratio"] > FLICKER_WARNING
        row.update(honesty(own, base, catalog))
        if measured := [r for r in own.values() if "beat_share" in r]:
            row["beat"] = steady_beat(measured)
        if fidelity:
            row["fidelity_psnr"] = round(sum(fidelity) / len(fidelity), 2)
    return {"track": track, "gpu": gpu, "usd_per_hour": round(hourly(gpu), 3), "models": rows, "picks": picks(catalog, track, rows)}


def is_clear(row: dict) -> bool:
    return row["beat_share"] >= CLEAR_SHARE and row["beat_jump"] >= CLEAR_JUMP


def steady_beat(rows: list[dict]) -> dict:
    """The interval at which sharpness clearly jumps in the most clips, and how far it jumps there."""
    clear = Counter(r["beat_every"] for r in rows if is_clear(r))
    if not clear:
        return {"clips": 0, "of": len(rows)}
    every, clips = clear.most_common(1)[0]
    jumps = [r["beat_jump"] for r in rows if is_clear(r) and r["beat_every"] == every]
    return {"every": every, "clips": clips, "of": len(rows), "jump": round(sum(jumps) / clips, 4)}


def honesty(own: dict[str, dict], base: dict[str, dict], catalog: Catalog) -> dict:
    """What the model made up, from the clips that have an original, and drift on the long clip."""
    found = {}
    rows = list(own.values())
    if total := sum(r.get("text_total", 0) for r in rows):
        found["text_kept"] = round(sum(r.get("text_right", 0) for r in rows) / total, 4)
    if faces := sum(r.get("faces", 0) for r in rows):
        found["face_likeness"] = round(sum(r["face_likeness"] * r["faces"] for r in rows if "faces" in r) / faces, 4)
        found["faces_same"] = round(sum(r.get("faces_same", 0) for r in rows) / faces, 4)
    detail = [r for name, r in own.items() if "detail_real" in r and catalog.clips[name.rsplit(".", 1)[0]].kind != "text"]
    if detail:
        found["detail_amount"] = round(geometric([max(r["detail_amount"], 1e-6) for r in detail]), 4)
        found["detail_real"] = round(sum(r["detail_real"] for r in detail) / len(detail), 4)
    for name, r in own.items():
        if "colour_by_second" in r and name in base:
            first = r["colour_by_second"][0]
            found["colour_drift"] = round(max(abs(c - f) for s in r["colour_by_second"] for c, f in zip(s, first, strict=True)), 2)
            relative = [a / b for a, b in zip(r["detail_by_second"], base[name]["detail_by_second"], strict=True)]
            fifth = max(1, len(relative) // 6)
            found["detail_drift"] = round(sum(relative[-fifth:]) / sum(relative[:fifth]) - 1, 4)
    return found


def picks(catalog: Catalog, track: str, rows: dict[str, dict]) -> dict[str, dict]:
    """The best model for each kind of clip, with everything inside the close-call margin beside it.

    Only models that finished every clip of the track can be picked.
    """
    result = {}
    kinds = dict.fromkeys(clip.kind for clip in catalog.track_clips(track) if clip.truth)
    for kind in kinds:
        ranked = sorted(
            (row["quality_by_kind"][kind], key) for key, row in rows.items()
            if row["status"] == "ok" and kind in row.get("quality_by_kind", {})
        )
        if ranked:
            best = ranked[0][0]
            result[kind] = {"best": ranked[0][1], "close": [key for q, key in ranked[1:] if q <= best * (1 + CLOSE_CALL)]}
    return result


def markdown(summary: dict) -> str:
    """The table for the README."""
    lines = [
        "| Model | Type | Quality (lower is better) | Flicker | Frames per second | Peak memory | Cost per minute |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    order = sorted(summary["models"].values(), key=lambda r: (r.get("quality") is None, r.get("quality") or 0))
    for row in order:
        if "fps" not in row:
            why = row.get("failure", {}).get("message", "") or row["status"]
            lines.append(f"| {row['title']} | {row['type']} | {row['status']}: {why.splitlines()[0][:120]} | | | | |")
            continue
        q = f"{row['quality']:.2f}" if "quality" in row else "not scored"
        wobble = f"{row['flicker_ratio']:.2f}x" + (" (high)" if row["flicker_warning"] else "") if "flicker_ratio" in row else ""
        notes = "".join([", low-memory mode" * row["low_memory_mode"], f", {len(row.get('failed_clips', {}))} clips failed" * ("failed_clips" in row)])
        cost = f"${row['cost_per_minute_usd']:.2f}" if "cost_per_minute_usd" in row else "no GPU"
        memory = f"{row['peak_memory_gib']:.1f} GiB" if row["peak_memory_gib"] else "no GPU"
        lines.append(f"| {row['title']} | {row['type']} | {q} | {wobble} | {row['fps']:.2f}{notes} | {memory} | {cost} |")
    larger = [row for row in order if "larger" in row]
    if larger:
        lines += [
            "", "At the larger output size of the AI clips:", "",
            "| Model | Frames per second | Peak memory | Cost per minute |", "| --- | --- | --- | --- |",
        ]
        for row in larger:
            big = row["larger"]
            cost = f"${big['cost_per_minute_usd']:.2f}" if "cost_per_minute_usd" in big else "no GPU"
            lines.append(f"| {row['title']} | {big['fps']:.2f} | {big['peak_memory_gib']:.1f} GiB | {cost} |")
    if any("text_kept" in row or "detail_real" in row for row in order):
        share = lambda row, key: f"{row[key]:.0%}" if key in row else ""  # noqa: E731
        lines += [
            "", "What the models kept and what they made up, on clips with a known original:", "",
            "| Model | Text still right | Faces still the same person | Fine detail, against the original | Fine detail that is real |",
            "| --- | --- | --- | --- | --- |",
        ]
        lines += [
            f"| {row['title']} | {share(row, 'text_kept')} | {share(row, 'faces_same')} | {share(row, 'detail_amount')} "
            f"| {share(row, 'detail_real')} |" for row in order if "fps" in row
        ]
    if any("beat" in row for row in order):
        lines += ["", "Sharpness that jumps at a steady interval:", "", "| Model | Clips with a clear beat | Interval | Average jump |",
                  "| --- | --- | --- | --- |"]
        for row in order:
            if found := row.get("beat"):
                what = f"{found['every']} frames | {found['jump']:.0%}" if found["clips"] else "none | "
                lines.append(f"| {row['title']} | {found['clips']} of {found['of']} | {what} |")
    if any("colour_drift" in row for row in order):
        lines += ["", "Over 30 seconds:", "", "| Model | Largest colour shift, of 255 | Change in fine detail |", "| --- | --- | --- |"]
        lines += [f"| {row['title']} | {row['colour_drift']:.1f} | {row['detail_drift']:+.0%} |" for row in order if "colour_drift" in row]
    return "\n".join(lines)


def collect(catalog: Catalog, folder: Path) -> dict[str, dict]:
    """Read ``raw/<track>/<model>.json`` and ``scores/<track>.json``, write ``summary.json`` and tables."""
    summaries = {}
    for track in catalog.tracks:
        raw = {p.stem: json.loads(p.read_text()) for p in sorted((folder / "raw" / track).glob("*.json"))}
        if not raw:
            continue
        scored = folder / "scores" / f"{track}.json"
        summaries[track] = summarise(catalog, track, raw, json.loads(scored.read_text()) if scored.exists() else {})
        (folder / f"{track}.md").write_text(markdown(summaries[track]) + "\n")
    (folder / "summary.json").write_text(json.dumps(summaries, indent=2) + "\n")
    return summaries
