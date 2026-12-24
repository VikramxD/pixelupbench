"""Runs the whole benchmark on Modal, inside a spending limit.

    modal run modal_bench.py::sheets                 # stills of the source films, to choose the clips
    modal run modal_bench.py::prepare                # AI clips, test clips and model weights
    modal run modal_bench.py::bench --track pilot    # run the models, score them, fetch the results
    modal run modal_bench.py::voting                 # prepare the blind voting page
    modal run modal_bench.py::spent                  # estimated spending so far

The limit counts every container this file starts, GPU, CPU and memory, over all commands.
Before a container starts, its longest possible run has to fit in what is left.
"""

import json
import time
from pathlib import Path

import modal

from pixelupbench import catalog, report

HERE = Path(__file__).resolve().parent
DATA, WEIGHTS = Path("/data"), Path("/weights")
CU128 = "https://download.pytorch.org/whl/cu128"

app = modal.App("pixelupbench")
data = modal.Volume.from_name("pixelupbench-data", create_if_missing=True, version=2)
weights = modal.Volume.from_name("pixelupbench-weights", create_if_missing=True, version=2)
ledger = modal.Dict.from_name("pixelupbench-ledger", create_if_missing=True)

CATALOG = catalog.load(HERE)  # /root in a container, where the two .toml files are copied to
SUITE = CATALOG.suite

# --- images -------------------------------------------------------------------------------------
# Package versions are the ones in the suite's serving/modal_app.py at the commit in models.toml.

CORE = ["numpy>=1.26,<3", "pydantic>=2.7,<3", "httpx>=0.27,<1", "huggingface_hub>=0.34", "tomli>=2; python_version < '3.11'"]


def base(python: str = "3.12", *apt: str) -> modal.Image:
    return modal.Image.debian_slim(python_version=python).apt_install("ffmpeg", "git", "fonts-dejavu-core", *apt)


def checkout(image: modal.Image, repo: str, commit: str, path: str) -> modal.Image:
    return image.run_commands(
        f"git init -q {path} && cd {path} && git fetch -q --depth 1 {repo} {commit} && git checkout -q FETCH_HEAD"
    )


def finish(image: modal.Image) -> modal.Image:
    return (
        checkout(image, SUITE["repo"], SUITE["commit"], "/opt/suite")
        .env({"PYTHONPATH": "/opt/suite/serving:/root", "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
              "TORCHINDUCTOR_COMPILE_THREADS": "1"})
        .add_local_python_source("pixelupbench")
        .add_local_file(HERE / "clips.toml", "/root/clips.toml")
        .add_local_file(HERE / "models.toml", "/root/models.toml")
    )


IMAGES = {
    "frames": finish(
        base().pip_install("torch==2.10.0", "torchvision==0.25.0", index_url=CU128).pip_install(*CORE, "spandrel==0.4.2")
    ),
    "flashvsr": finish(
        checkout(
            base("3.10").pip_install("torch==2.7.1", index_url=CU128).pip_install(
                *CORE, "einops==0.8.2", "imageio>=2.37", "imageio-ffmpeg>=0.6", "opencv-python-headless>=4.10",
                "Pillow>=10", "safetensors>=0.5", "tqdm>=4.66",
            ),
            "https://github.com/OpenImagingLab/FlashVSR_Plus", "b515ffc6dba57fdc9ad84c66cadd87d05f27590a", "/opt/flashvsr_plus",
        ).run_commands("pip install --no-deps /opt/flashvsr_plus/operators/flashvsr_attn")
    ),
    "relayvsr": finish(
        checkout(
            base().pip_install("torch==2.10.0", index_url=CU128).pip_install(
                *CORE, "diffusers==0.37.1", "accelerate>=1.0,<2", "einops==0.8.2", "av>=17,<19", "safetensors>=0.6",
                "pillow>=10",
            ),
            "https://github.com/kopperx/RelayVSR", "a9c72a88f4c68c3df31f315ea8972feba640e3d0", "/opt/relayvsr",
        )
    ),
    "recavsr": finish(
        checkout(
            base("3.12", "build-essential").pip_install("torch==2.10.0", index_url=CU128).pip_install(
                *CORE, "triton>=3.6,<3.7", "diffusers==0.37.1", "einops==0.8.2", "av>=17,<19", "safetensors>=0.7",
                "opencv-python-headless>=4.13,<5", "comfy-kitchen==0.2.45",
            ),
            "https://github.com/kopperx/ReCaVSR", "304b01ea0a02e3510e93a0f136c2be76727f437c", "/opt/recavsr",
        )
    ),
    "kandinsky": finish(
        checkout(
            base("3.12", "build-essential").pip_install(
                "torch==2.11.0", "torchvision==0.26.0", index_url=CU128
            ).pip_install(
                *CORE, "diffusers==0.43.0", "accelerate>=1.0,<2", "transformers>=4.49,<6", "av>=18,<19", "einops==0.8.2",
                "gguf>=0.19,<1", "huggingface_hub>=1.0", "loguru>=0.7.3", "omegaconf==2.3.0", "pyyaml>=6",
                "safetensors>=0.8", "tqdm>=4.67",
            ),
            "https://github.com/kandinskylab/kandinsky-video-sr", "45594943c2929538392ca3bf6272621b6dc7740c",
            "/opt/kandinsky-sr",
        )
    ),
    "seedvr2": finish(
        checkout(
            base().pip_install("torch==2.10.0", "torchvision==0.25.0", index_url=CU128).pip_install(
                *CORE, "diffusers==0.37.1", "peft>=0.17,<1", "omegaconf==2.3.0", "rotary-embedding-torch>=0.5.3",
                "einops==0.8.2", "opencv-python-headless>=4.10", "safetensors>=0.6", "gguf", "matplotlib", "psutil",
                "tqdm",
            ),
            "https://github.com/numz/ComfyUI-SeedVR2_VideoUpscaler", "f7362118d67db1045f4374428a0f5c814c7d0b7a",
            "/opt/seedvr2",
        )
    ),
}
score_image = finish(
    base().pip_install("torch==2.10.0", "torchvision==0.25.0", index_url=CU128).pip_install(*CORE, "pyiqa==0.1.17")
)
cpu_image = finish(base().pip_install(*CORE, "pillow>=10.1"))
wan_image = finish(
    base().pip_install("torch==2.10.0", index_url=CU128).pip_install(
        *CORE, "diffusers==0.37.1", "transformers>=4.49,<6", "accelerate>=1.0,<2", "ftfy>=6", "safetensors>=0.6"
    )
)

# --- spending limit ---------------------------------------------------------------------------------

MARGIN = 1.1  # start-up and shut-down, which the timers below do not see


def rate(gpu, cores: float, gib: float) -> float:
    return (report.GPU_PRICE[gpu] + cores * report.CORE_PRICE + gib * report.GIB_PRICE) * MARGIN


def total() -> float:
    return sum(value for _, value in ledger.items())


def paid(function, label: str, limit: float, gpu, cores: float, gib: float, timeout: int, *args):
    """Run one container if its longest possible run still fits the limit. Books that first, then the real time."""
    worst = rate(gpu, cores, gib) * timeout
    already = total()
    if already + worst > limit:
        raise SystemExit(f"stopped before '{label}': ${already:.2f} spent, up to ${worst:.2f} needed, limit ${limit:.2f}")
    entry = f"{time.time():.0f} {label}"
    ledger[entry] = worst
    started = time.time()
    try:
        return function.remote(*args)
    finally:
        # Waiting for a free GPU is included, so this errs on the high side but never above the worst case.
        ledger[entry] = min(worst, rate(gpu, cores, gib) * (time.time() - started))
        print(f"{label}: about ${ledger[entry]:.2f}, total ${total():.2f} of ${limit:.2f}")


# --- work in containers -------------------------------------------------------------------------------

CORES, GIB = report.CORES, report.MEMORY_GIB
COMMON = {
    "volumes": {DATA: data, WEIGHTS: weights}, "max_containers": 1, "retries": 0,
    "scaledown_window": 2,  # idle time is billed, so there should be none
}
GPU_BOX = {**COMMON, "gpu": "L40S", "cpu": (CORES, CORES), "memory": (GIB * 1024, GIB * 1024), "timeout": 3600}
CPU_BOX = {**COMMON, "cpu": (4.0, 4.0), "memory": (16384, 16384), "timeout": 5400}


def _run(model: str, track: str, redo: list[str]) -> dict:
    from pixelupbench import runner

    data.reload()
    target = DATA / "raw" / track / f"{model}.json"
    target.parent.mkdir(parents=True, exist_ok=True)

    def save(record):
        target.write_text(json.dumps(record, indent=2))
        data.commit()  # a run that is cut off keeps the clips it finished

    previous = json.loads(target.read_text()) if target.exists() else None
    try:
        record = runner.run(
            CATALOG.models[model], track, CATALOG, DATA, WEIGHTS, on_result=save, previous=previous, redo=redo
        )
    except Exception as error:
        record = {"clips": {}, **(previous or {}), "model": model, "track": track, "failure": runner.describe(error)}
    save(record)
    return record


# One function per image, because each upstream project pins its own packages.
@app.function(image=IMAGES["frames"], **GPU_BOX)
def run_frames(model: str, track: str, redo: list[str]) -> dict:
    return _run(model, track, redo)


@app.function(image=IMAGES["flashvsr"], **GPU_BOX)
def run_flashvsr(model: str, track: str, redo: list[str]) -> dict:
    return _run(model, track, redo)


@app.function(image=IMAGES["relayvsr"], **GPU_BOX)
def run_relayvsr(model: str, track: str, redo: list[str]) -> dict:
    return _run(model, track, redo)


@app.function(image=IMAGES["recavsr"], **GPU_BOX)
def run_recavsr(model: str, track: str, redo: list[str]) -> dict:
    return _run(model, track, redo)


@app.function(image=IMAGES["kandinsky"], **GPU_BOX)
def run_kandinsky(model: str, track: str, redo: list[str]) -> dict:
    return _run(model, track, redo)


@app.function(image=IMAGES["seedvr2"], **GPU_BOX)
def run_seedvr2(model: str, track: str, redo: list[str]) -> dict:
    return _run(model, track, redo)


RUNNERS = {
    "frames": run_frames, "flashvsr": run_flashvsr, "relayvsr": run_relayvsr, "recavsr": run_recavsr,
    "kandinsky": run_kandinsky, "seedvr2": run_seedvr2,
}


@app.function(image=score_image, **{**GPU_BOX, "gpu": "L4", "timeout": 5400})
def score(track: str) -> dict:
    from pixelupbench import score as scoring

    data.reload()

    def show(model, name, row):
        print(model, name, row)

    scores = scoring.score_track(
        track, CATALOG, DATA, scoring.load_metrics("cuda"), scoring.RaftFlow("cuda"), on_scores=show
    )
    target = DATA / "scores" / f"{track}.json"
    target.parent.mkdir(exist_ok=True)
    target.write_text(json.dumps(scores, indent=2))
    data.commit()
    return scores


@app.function(image=cpu_image, **CPU_BOX)
def make_sheets(every: float, films: list[str], close_ups: dict[str, list[float]]) -> list[str]:
    from pixelupbench import clips

    made = []
    folder = DATA / "sheets"
    for key in dict.fromkeys([*films, *close_ups]):
        try:
            source = clips.fetch_film(CATALOG.films[key], DATA / "films")
            if key in films:
                clips.contact_sheet(source, folder / f"{key}.jpg", every)
                made.append(f"{key}.jpg")
            for start in close_ups.get(key, []):  # the seconds a clip would use, to see cuts and movement
                name = f"{key}-{start:g}.jpg"
                clips.contact_sheet(source, folder / name, CATALOG.seconds / 16, start=start, count=16)
                made.append(name)
        except Exception as error:  # one unreachable source should not hide the others
            print(f"{key}: {error}")
        data.commit()
    return made


@app.function(image=wan_image, **GPU_BOX)
def generate() -> None:
    """AI video clips, made with an open model so that they can be published."""
    import numpy as np
    import torch
    from diffusers import AutoencoderKLWan, WanPipeline

    from pixelupbench import clips, video

    name = "Wan-AI/Wan2.2-TI2V-5B-Diffusers"
    vae = AutoencoderKLWan.from_pretrained(name, subfolder="vae", torch_dtype=torch.float32, cache_dir=WEIGHTS / "hub")
    pipe = WanPipeline.from_pretrained(
        name, vae=vae, torch_dtype=torch.bfloat16, cache_dir=WEIGHTS / "hub"
    ).to("cuda")
    for clip in CATALOG.clips.values():
        target = DATA / "input" / f"{clip.key}.source.mp4"
        if clip.generator != "wan" or target.exists():
            continue
        frames = pipe(
            prompt=clip.prompt, height=704, width=1280, num_frames=CATALOG.frames, num_inference_steps=50, guidance_scale=5.0,
            generator=torch.Generator("cuda").manual_seed(catalog.SEED),
        ).frames[0]
        frames = (np.asarray(frames) * 255).round().clip(0, 255).astype("uint8")
        video.write(target, frames, CATALOG.fps)
        clips.contact_sheet(str(target), DATA / "sheets" / f"clip-{clip.key}.jpg", CATALOG.seconds / 16, count=16)
        data.commit()


@app.function(image=cpu_image, **CPU_BOX)
def make_clips() -> dict:
    from pixelupbench import clips

    data.reload()
    for clip in CATALOG.clips.values():
        clips.build(clip, CATALOG, DATA, DATA / "films")
        made = DATA / "reference" / f"{clip.key}.mp4" if clip.truth else DATA / "input" / f"{clip.key}.source.mp4"
        clips.contact_sheet(str(made), DATA / "sheets" / f"clip-{clip.key}.jpg", CATALOG.seconds / 16, count=16)
        data.commit()
    found = clips.fingerprints(DATA)
    (DATA / "clips.json").write_text(json.dumps(found, indent=2))
    data.commit()
    return found


@app.function(image=cpu_image, **CPU_BOX)
def make_voting(track: str) -> tuple[str, dict]:
    import secrets

    from pixelupbench import runner, vote

    data.reload()
    folder = DATA / "vote"
    folder.mkdir(exist_ok=True)
    if any(folder.glob("votes/*/*.json")):
        raise RuntimeError("there are votes already, and new files would change what they were about")
    # One input per clip, so that a clip counts once.
    clips = {name.rsplit(".", 1)[0]: name for name in reversed(runner.input_names(CATALOG, track))}
    manifest = vote.build(clips, [m.key for m in CATALOG.runs(track)], DATA, DATA / "output" / track, folder)
    key = folder / "key"
    if not key.exists():
        key.write_text(secrets.token_urlsafe(12))
    data.commit()
    return key.read_text(), manifest


@app.function(image=cpu_image, **CPU_BOX)
def fetch_weights(models: list[str]) -> None:
    from videoserve import registry

    from pixelupbench import runner

    for key in models:
        if key == "lanczos":
            continue
        runner.register(CATALOG.models[key], weights_only=True)
        print(key, registry.download_weights(WEIGHTS, key) or "already there")
        weights.commit()


# --- commands ------------------------------------------------------------------------------------------


def _paid(function, label, limit, box, minutes, *args):
    cores, gib = box["cpu"][0], box["memory"][0] / 1024
    options = {"timeout": minutes * 60, **({"gpu": box["gpu"]} if box.get("gpu") else {})}
    return paid(function.with_options(**options), label, limit, box.get("gpu"), cores, gib, minutes * 60, *args)


def _download(remote: str, folder: Path) -> None:
    for entry in data.iterdir(remote, recursive=True):
        if entry.type != modal.volume.FileEntryType.FILE:
            continue
        target = folder / Path(entry.path).relative_to(Path(remote).parent)
        target.parent.mkdir(parents=True, exist_ok=True)
        with open(target, "wb") as handle:
            for chunk in data.read_file(entry.path):
                handle.write(chunk)


@app.local_entrypoint()
def sheets(limit: float = 20.0, every: float = 10.0, films: str = "all", close_ups: str = ""):
    """--films: which films to go through ("none" for no film). --close-ups: seconds to look at, as film:370,film:40.5"""
    chosen = {"all": list(CATALOG.films), "none": []}.get(films, films.split(","))
    seconds: dict[str, list[float]] = {}
    for item in filter(None, close_ups.split(",")):
        film, start = item.split(":")
        seconds.setdefault(film, []).append(float(start))
    if unknown := {*chosen, *seconds} - set(CATALOG.films):
        raise SystemExit(f"not in clips.toml: {', '.join(sorted(unknown))}")
    print(_paid(make_sheets, "contact sheets", limit, CPU_BOX, 60, every, chosen, seconds))
    _download("sheets", HERE / "build")
    print("stills are in build/sheets")


@app.local_entrypoint()
def prepare(limit: float = 20.0, track: str = "pilot", parts: str = "ai,weights,clips"):
    """--parts: "ai" makes the AI videos, "weights" fetches the models, "clips" cuts the films and packs every clip."""
    todo = parts.split(",")
    if "ai" in todo:
        _paid(generate, "AI clips", limit, GPU_BOX, 75)
        _download("sheets", HERE / "build")
    if "weights" in todo:
        _paid(fetch_weights, "model weights", limit, CPU_BOX, 80, [model.key for model in CATALOG.runs(track)])
    if "clips" in todo:
        found = _paid(make_clips, "test clips", limit, CPU_BOX, 60)
        (HERE / "results").mkdir(exist_ok=True)
        (HERE / "results" / "clips.json").write_text(json.dumps(found, indent=2) + "\n")
        for folder in ("reference", "input", "sheets"):
            _download(folder, HERE / "build")


@app.local_entrypoint()
def bench(
    track: str = "pilot", limit: float = 20.0, models: str = "all", minutes: int = 45, scoring: bool = True, redo: str = ""
):
    """--redo: clips to measure again although they already worked, as face.compressed,fur.clean"""
    if not CATALOG.frozen:
        raise SystemExit("clips.toml is not frozen yet: look at the clips, then set frozen = true and commit it")
    chosen = CATALOG.runs(track)
    if models != "all":
        chosen = [m for m in chosen if m.key in models.split(",")]
    box = {**GPU_BOX, "gpu": CATALOG.tracks[track].gpu}
    for model in chosen:
        try:
            record = _paid(RUNNERS[model.image], f"{track} {model.key}", limit, box, minutes, model.key, track,
                           [name for name in redo.split(",") if name])
        except modal.exception.Error as error:  # a timeout or a lost container; its finished clips are saved
            print(f"{model.key}: {type(error).__name__}: {error}")
            continue
        failed = record.get("failure") or [k for k, v in record["clips"].items() if "failure" in v]
        print(f"{model.key}: {'problems: ' + str(failed) if failed else 'ok'}")
    if scoring and track != "4k":  # there is no 4K original to compare with
        _paid(score, f"scoring {track}", limit, {**GPU_BOX, "gpu": "L4"}, 60, track)
        _download("scores", HERE / "results")
    _download("raw", HERE / "results")
    report.collect(CATALOG, HERE / "results")
    print((HERE / "results" / f"{track}.md").read_text())


@app.local_entrypoint()
def voting(track: str = "pilot", limit: float = 20.0):
    """Prepare the voting page: here with `python -m pixelupbench.vote build/vote`, or on Modal with vote_app.py."""
    key, manifest = _paid(make_voting, "voting page", limit, CPU_BOX, 60, track)
    _download("vote", HERE / "build")
    for clip, entries in manifest.items():
        print(f"{clip}: {len(entries)} entries")
    print(f"key for the page on Modal: {key}")


@app.local_entrypoint()
def videos(track: str = "pilot"):
    """Fetch the upscaled videos, for looking at and for publishing."""
    _download(f"output/{track}", HERE / "build" / "output")


@app.local_entrypoint()
def spent():
    for entry, value in sorted(ledger.items()):
        print(f"${value:6.2f}  {entry}")
    print(f"${total():6.2f}  in total")
