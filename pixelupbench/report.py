"""Turns raw results into the published tables. The rules are fixed in METHOD.md."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Optional

from .catalog import CONDITIONS, Catalog

CLOSE_CALL = 0.05  # differences below 5% are called a tie
FLICKER_WARNING = 1.25  # 25% more frame-to-frame change than the original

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
        if fidelity:
            row["fidelity_psnr"] = round(sum(fidelity) / len(fidelity), 2)
    return {"track": track, "gpu": gpu, "usd_per_hour": round(hourly(gpu), 3), "models": rows, "picks": picks(catalog, track, rows)}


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
