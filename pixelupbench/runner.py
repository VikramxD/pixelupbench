"""Runs one model over the clips of one track and records what happened, failures included."""

from __future__ import annotations

import platform
import shutil
import subprocess
import tempfile
import threading
import time
import traceback
from fractions import Fraction
from pathlib import Path
from typing import Collection

from . import video
from .catalog import SEED, Catalog, Model


def input_names(catalog: Catalog, track: str) -> list[str]:
    clips = catalog.track_clips(track)
    if track == "4k":
        return [f"{clip.key}.large" for clip in clips]
    return [name for clip in clips for name in clip.inputs]


def fit(size: tuple[int, int], box: tuple[int, int]) -> tuple[int, int]:
    """The largest even size with the clip's shape that fits the track's output."""
    factor = min(box[0] / size[0], box[1] / size[1])
    return round(size[0] * factor / 2) * 2, round(size[1] * factor / 2) * 2


class MemoryWatch:
    """Highest memory use of the whole GPU, read from the driver every 50 ms."""

    def __enter__(self):
        import torch

        self.peak, self._stop = 0, threading.Event()
        self._torch = torch if torch.cuda.is_available() else None
        if self._torch:
            torch.cuda.empty_cache()  # or a clip would be charged for memory kept from a larger one before it
            torch.cuda.reset_peak_memory_stats()
        self._thread = threading.Thread(target=self._watch, daemon=True)
        self._thread.start()
        return self

    def _watch(self):
        while self._torch and not self._stop.wait(0.05):
            free, total = self._torch.cuda.mem_get_info()
            self.peak = max(self.peak, total - free)

    def __exit__(self, *_):
        self._stop.set()
        self._thread.join()
        self.allocated = self._torch.cuda.max_memory_allocated() if self._torch else 0


def register(model: Model, weights_only: bool = False) -> None:
    """Make a model of this repository known to the suite's registry, and to its engine."""
    if not model.weights:
        return
    import sys
    from types import ModuleType

    from videoserve import backends, registry

    w = model.weights
    registry.MODELS[model.key] = registry.ModelSpec(
        key=model.key, kind="upscale", title=model.title, good_for="", licence=model.licence, source=model.source,
        worker="frames", weights=(registry.Weight(w["repo"], w["file"], w["size"]),),
    )
    if weights_only:  # no torch needed
        return
    module = ModuleType("videoserve.backends.pixelupbench_frames")
    module.FrameModel = _frame_model()
    sys.modules[module.__name__] = module
    backends._CLASSES[model.key] = ("pixelupbench_frames", "FrameModel")


def _frame_model():
    from videoserve.backends.realesrgan import BATCH, RealESRGAN

    class FrameModel(RealESRGAN):
        """Same tiling as Real-ESRGAN. Uses half precision only where the network supports it."""

        def load(self):
            import torch
            from spandrel import ModelLoader

            self.check_weights()
            net = ModelLoader(device="cpu").load_from_file(self.weights / self.spec.weights[0].filename)
            half = net.supports_half and self.device.startswith("cuda")
            self._factor, self._dtype = net.scale, torch.float16 if half else torch.float32
            self._net = net.model.eval().to(self.device, self._dtype, memory_format=torch.channels_last)
            self._batch = BATCH

    return FrameModel


def run(model: Model, track: str, catalog: Catalog, data: Path, weights: Path, *, engine=None, on_result=None,
        previous: dict | None = None, redo: Collection[str] = ()) -> dict:
    """Every clip once with the clock running, after an untimed warm-up for each input size.

    Some models compile again for a new size, and that time would otherwise land on whichever clip comes first.
    Clips that already worked in a `previous` record of the same code are kept, so that a run that was cut off can go on.
    `redo` names clips to measure again anyway.
    """
    if not catalog.frozen and engine is None:
        raise RuntimeError("clips.toml is not frozen: check the clips first, then set frozen = true")
    register(model)
    if engine is None:
        from videoserve.engine import Engine

        engine = Engine(weights)
    names = input_names(catalog, track)
    record = {"model": model.key, "track": track, "seed": SEED, "machine": machine(), "suite": catalog.suite["commit"],
              "clips": {}}
    if previous and previous.get("suite") in (record["suite"], *catalog.suite.get("same_results", ())):
        record = {**previous, "suite": record["suite"], "clips": {
            k: {"suite": previous["suite"], **v} for k, v in previous["clips"].items()
            if k in names and k not in redo and "failure" not in v and not _badly_padded(model, v, previous["suite"], catalog)
        }}
        record.pop("failure", None)
        names = [name for name in names if name not in record["clips"]]
        if not names:
            return record
    out = data / "output" / track / model.key
    out.mkdir(parents=True, exist_ok=True)
    try:
        if model.key != "lanczos":
            started = time.perf_counter()
            engine.load(model.key)
            record["load_seconds"] = round(time.perf_counter() - started, 1)
    except Exception as error:
        record["failure"] = describe(error)
        return record
    warm: dict[tuple, dict | None] = {}  # input size -> what went wrong, if anything
    for name in names:
        info = video.probe(data / "input" / f"{name}.mp4")
        size = info["width"], info["height"]
        if size not in warm:
            shorter = catalog.clips[name.rsplit(".", 1)[0]].warm_up
            warm[size] = _warm_up(engine, model, track, catalog, data, shorter or name, record)
        try:
            record["clips"][name] = (
                {"failure": warm[size]} if warm[size] else _one(engine, model, track, catalog, data, name, out / f"{name}.mp4")
            )
        except Exception as error:
            record["clips"][name] = {"failure": describe(error)}
        if on_result:
            on_result(record)
    return record


def _badly_padded(model: Model, result: dict, suite: str, catalog: Catalog) -> bool:
    """Whether a result was made before a fix that matters for its size, see models.toml."""
    return (
        model.key in catalog.suite.get("padding_fixed", ()) and result.get("suite", suite) != catalog.suite["commit"]
        and any(side % 16 for side in result["output"])
    )


def _warm_up(engine, model: Model, track: str, catalog: Catalog, data: Path, name: str, record: dict) -> dict | None:
    """Returns the failure, if there is one, so that the other clips of this size don't have to run into it again."""
    started = time.perf_counter()
    try:
        _one(engine, model, track, catalog, data, name, None)
    except Exception as error:
        return describe(error)
    record.setdefault("warmup_seconds_by_clip", {})[name] = round(time.perf_counter() - started, 1)
    return None


def _one(engine, model: Model, track: str, catalog: Catalog, data: Path, name: str, target: Path | None) -> dict:
    source = data / "input" / f"{name}.mp4"
    info = video.probe(source)
    size, count = (info["width"], info["height"]), info["frames"]
    dst = fit(size, catalog.clips[name.rsplit(".", 1)[0]].output or catalog.tracks[track].output)
    limit = _pixel_limit(model.key)
    if limit and dst[0] * dst[1] > limit:
        raise ValueError(f"the suite does not offer {dst[0]}x{dst[1]} for this model (limit {limit / 1e6:.1f} megapixels)")
    with tempfile.TemporaryDirectory() as folder:
        task = {
            "model": model.key, "kind": "upscale", "source": str(source), "folder": folder, "fps": str(Fraction(info["r_frame_rate"])),
            "src": size, "dst": dst, "options": {"seed": SEED, "motion": "normal"},
            "segment": {"index": 0, "start": 0, "stop": count, "read_start": 0, "read_stop": count, "head": 0, "tail": 0},
        }
        with MemoryWatch() as memory:
            started = time.perf_counter()
            engine.run(task)
            seconds = time.perf_counter() - started
        made = next(Path(folder).glob("*.body.mp4"))
        if (frames := video.probe(made)["frames"]) != count:
            raise RuntimeError(f"returned {frames} frames for {count}")
        if target:
            shutil.copyfile(made, target)
    return {
        "input": list(size), "output": list(dst), "frames": count, "seconds": round(seconds, 3),
        "fps": round(count / seconds, 3), "peak_memory_gib": round(memory.peak / 2**30, 2),
        "peak_allocated_gib": round(memory.allocated / 2**30, 2),
        "low_memory_mode": bool(getattr(getattr(engine, "_backend", None), "low_memory", False)),
    }


def _pixel_limit(key: str) -> int:
    try:
        from videoserve.registry import MODELS
    except ImportError:
        return 0
    return MODELS[key].max_output_pixels if key in MODELS else 0


def machine() -> dict:
    import torch

    info = {"python": platform.python_version(), "torch": str(torch.__version__), "gpu": None}
    if torch.cuda.is_available():
        info["gpu"] = torch.cuda.get_device_name()
        info["gpu_memory_gib"] = round(torch.cuda.get_device_properties(0).total_memory / 2**30, 1)
        smi = subprocess.run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"], capture_output=True, text=True)
        info["driver"] = smi.stdout.strip()
    return info


def describe(error: Exception) -> dict:
    traceback.print_exception(error)  # the whole story goes to the log, one line of it into the record
    last = traceback.extract_tb(error.__traceback__)[-1]
    return {"type": type(error).__name__, "message": str(error)[:600], "where": f"{Path(last.filename).name}:{last.lineno}"}
