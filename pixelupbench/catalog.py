"""Reads clips.toml and models.toml, the two files that define the benchmark."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10, which one of the models needs
    import tomli as tomllib

ROOT = Path(__file__).resolve().parent.parent
SEED = 42
CONDITIONS = ("clean", "compressed")  # how the small version of a clip with a known original is made
REFERENCE_SIZE = (1920, 1080)


@dataclass(frozen=True)
class Clip:
    key: str
    kind: str
    truth: bool
    film: Optional[dict] = None
    start: float = 0.0
    generator: Optional[str] = None
    prompt: Optional[str] = None
    licence: str = ""
    credit: str = ""
    conditions: tuple[str, ...] = CONDITIONS
    output: Optional[tuple[int, int]] = None  # instead of the size of the track
    frames: Optional[int] = None  # instead of the usual number; such a clip is only in tracks that name it
    warm_up: Optional[str] = None  # a shorter clip of the same size to warm up with

    @property
    def inputs(self) -> list[str]:
        """Names of the low-resolution files that models are given."""
        return [f"{self.key}.{c}" for c in self.conditions] if self.truth else [f"{self.key}.source"]


@dataclass(frozen=True)
class Model:
    key: str
    title: str
    type: str
    image: str
    tracks: tuple[str, ...]
    weights: Optional[dict] = None
    licence: str = ""
    source: str = ""
    variant_of: Optional[str] = None


@dataclass(frozen=True)
class Track:
    key: str
    title: str
    gpu: str
    output: tuple[int, int]
    clips: tuple[str, ...]
    includes: Optional[str] = None  # a track whose results count here too, so that nothing runs twice


@dataclass(frozen=True)
class Catalog:
    clips: dict[str, Clip]
    models: dict[str, Model]
    tracks: dict[str, Track]
    suite: dict
    left_out: dict[str, str]
    frames: int
    fps: int
    frozen: bool
    films: dict[str, dict] = field(default_factory=dict)

    @property
    def seconds(self) -> float:
        """How long every clip is."""
        return self.frames / self.fps

    def length(self, clip: Clip) -> int:
        return clip.frames or self.frames

    def runs(self, track: str) -> list[Model]:
        return [m for m in self.models.values() if track in m.tracks]

    def track_clips(self, track: str) -> list[Clip]:
        return [self.clips[key] for key in self.tracks[track].clips]


def load(root: Path = ROOT) -> Catalog:
    clips_file = tomllib.loads((root / "clips.toml").read_text())
    models_file = tomllib.loads((root / "models.toml").read_text())
    films = clips_file["films"]
    clips = {}
    for entry in clips_file["clip"]:
        film = films[entry["film"]] if "film" in entry else None
        if film:
            entry = {**entry, "film": film, "licence": film["licence"], "credit": film["credit"]}
        for name in ("conditions", "output"):
            if name in entry:
                entry = {**entry, name: tuple(entry[name])}
        clips[entry["key"]] = Clip(**entry)
    models = {}
    for entry in models_file["model"]:
        models[entry["key"]] = Model(**{**entry, "tracks": tuple(entry["tracks"])})
    tracks = {}
    for key, entry in models_file["tracks"].items():
        chosen = tuple(k for k, c in clips.items() if not c.frames) if entry["clips"] == "all" else tuple(entry["clips"])
        tracks[key] = Track(key, entry["title"], entry["gpu"], tuple(entry["output"]), chosen, entry.get("includes"))
    for model in models.values():
        unknown = set(model.tracks) - set(tracks)
        if unknown:
            raise ValueError(f"{model.key} names unknown tracks {sorted(unknown)}")
        if model.variant_of and model.variant_of not in models:
            raise ValueError(f"{model.key} is a variant of unknown model {model.variant_of}")
    return Catalog(
        clips=clips, models=models, tracks=tracks, suite=models_file["suite"], left_out=models_file["left_out"],
        frames=clips_file["frames"], fps=clips_file["fps"], frozen=clips_file["frozen"], films=films,
    )
