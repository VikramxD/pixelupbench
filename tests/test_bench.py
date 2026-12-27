"""Everything that can be checked without a GPU, without downloads and without Modal."""

import dataclasses
import json
import sys
from pathlib import Path

import numpy as np
import pytest

from pixelupbench import beat, catalog, clips, report, runner, video

torch = pytest.importorskip("torch")
from pixelupbench import score  # noqa: E402

CATALOG = catalog.load()
TEXT = dataclasses.replace(CATALOG.clips["text"], conditions=catalog.CONDITIONS)


def test_catalog_is_consistent():
    assert CATALOG.models["lanczos"].tracks == ("pilot", "full", "long", "4k", "small")
    assert set(CATALOG.tracks) == {"pilot", "full", "long", "4k", "small"}
    for clip in CATALOG.clips.values():
        assert clip.licence and clip.credit, clip.key
        assert clip.film or clip.generator, clip.key
    for track in CATALOG.tracks:
        assert len({c.key for c in CATALOG.track_clips(track)}) == len(CATALOG.track_clips(track))


def test_sizes_fit_the_output():
    assert runner.fit((480, 270), (1920, 1080)) == (1920, 1080)
    assert runner.fit((960, 540), (3840, 2160)) == (3840, 2160)
    assert runner.fit((654, 366), (1920, 1080)) == (1920, 1074)


def test_pilot_is_what_the_design_says():
    clips_, runs = CATALOG.track_clips("pilot"), CATALOG.runs("pilot")
    assert len(clips_) == 10 and len(runs) == 7
    assert sum(c.kind == "AI video" for c in clips_) == 4
    assert len(runner.input_names(CATALOG, "pilot")) == 10
    assert runner.fit((1280, 704), CATALOG.clips["ai-face"].output) == (2560, 1408)


def test_the_full_edition_is_what_the_design_says():
    kinds = [c.kind for c in CATALOG.track_clips("full")]
    assert [kinds.count(k) for k in ("AI video", "people", "text", "animation")] == [16, 8, 6, 5]
    assert kinds.count("old film") + kinds.count("tape") == 5 and len(kinds) == 40
    assert {c.generator for c in CATALOG.track_clips("full") if c.kind == "AI video"} == {"wan", "motif"}
    pilot = CATALOG.track_clips("pilot")
    assert CATALOG.track_clips("full")[:10] == pilot and CATALOG.runs("full") == CATALOG.runs("pilot")
    assert CATALOG.length(CATALOG.clips["long-ride"]) == 721


def test_drawn_text_clips(tmp_path):
    from pixelupbench import texts

    film = [np.full((1080, 1920, 3), 90, np.uint8)] * 2
    for draw in [*texts.DRAWN.values(), *(lambda n, d=d: d(n, iter(film)) for d in texts.LAID_OVER.values())]:
        frames = list(draw(2))
        assert [f.shape for f in frames] == [(1080, 1920, 3)] * 2 and frames[0].std() > 5
        assert frames[0].dtype == np.uint8


def test_truth_measures():
    from pixelupbench import truth

    assert truth.edits("kitten", "sitting") == 3
    assert truth.text_kept(["Invoice 48", "due"], ["Invoice 43", "completely wrong"]) == (8, 12)
    rng = torch.Generator().manual_seed(0)
    original, other = torch.rand(2, 64, 96, generator=rng)
    for picture, real in ((original, 1), (other, 0), (original + other, 0.5)):
        detail = truth.Detail(4)
        detail.add(picture, original)
        assert detail.scores()["detail_real"] == pytest.approx(real, abs=0.05)


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    """The text clip, which needs no download, at full size but only a few frames long."""
    folder = tmp_path_factory.mktemp("data")
    reference = folder / "reference" / "text.mp4"
    clips.render_text(reference, 6, CATALOG.fps)
    clips.shrink(reference, folder / "input", "text")
    return folder


def test_clip_files(data):
    info = video.probe(data / "reference" / "text.mp4")
    assert (info["width"], info["height"], info["frames"]) == (1920, 1080, 6)
    for name, width in (("clean", 480), ("compressed", 480), ("large", 960)):
        info = video.probe(data / "input" / f"text.{name}.mp4")
        assert (info["width"], info["frames"], info["r_frame_rate"]) == (width, 6, "24/1")


def test_lossless_colour_round_trip(tmp_path):
    ramp = np.zeros((64, 256, 3), np.uint8)
    ramp[..., 0], ramp[..., 1], ramp[..., 2] = np.arange(256), 128, np.arange(256)[::-1]
    video.write(tmp_path / "a.mp4", [ramp] * 2, 24)
    back = np.stack(list(video.read(tmp_path / "a.mp4")))
    assert np.abs(back.astype(int) - ramp).max() <= 3


def no_motion(a, _b):
    return a.new_zeros(1, 2, *a.shape[-2:])


FAKE = {
    "lpips": lambda x, y: (x - y).abs().mean(), "dists": lambda x, y: (x - y).square().mean().sqrt(),
    "musiq": lambda x: x.mean() * 100,
}


def place(data: Path, track: str, model: str, name: str, frames) -> None:
    video.write(data / "output" / track / model / f"{name}.mp4", frames, 24)


def test_scores_order_known_results(data):
    """The original must beat a resize, and a resize must beat a noisy resize. Noise must show as flicker."""

    known = dataclasses.replace(CATALOG, clips={"text": TEXT}, tracks={
        "pilot": dataclasses.replace(CATALOG.tracks["pilot"], clips=("text",))})
    name = "text.clean"
    video.ffmpeg(["-i", data / "input" / f"{name}.mp4", "-vf", "scale=1920:1080:flags=lanczos", *video.LOSSLESS,
                  str(_folder(data, "lanczos") / f"{name}.mp4")])
    resized = list(video.read(data / "output/pilot/lanczos" / f"{name}.mp4"))
    rng = np.random.default_rng(0)
    place(data, "pilot", "noisy", name, [np.clip(f + rng.normal(0, 12, f.shape), 0, 255).astype(np.uint8) for f in resized])
    place(data, "pilot", "perfect", name, video.read(data / "reference" / "text.mp4"))
    rows = {m: r[name] for m, r in score.score_track("pilot", known, data, FAKE, no_motion, "cpu").items()}
    assert rows["perfect"]["lpips"] < rows["lanczos"]["lpips"] < rows["noisy"]["lpips"]
    assert rows["perfect"]["psnr"] > 45 > rows["lanczos"]["psnr"]
    assert rows["perfect"]["ssim"] > 0.99
    assert rows["noisy"]["flicker"] > 1.5 * rows["lanczos"]["flicker"]
    assert rows["perfect"]["flicker"] == pytest.approx(rows["perfect"]["flicker_of_guide"], rel=0.05)
    assert rows["lanczos"]["fidelity_psnr"] > rows["noisy"]["fidelity_psnr"]
    assert rows["perfect"]["detail_real"] > 0.99 > 3 * rows["noisy"]["detail_real"]
    # What is done stays, and only what is new is measured.
    done = {m: {name: {**r, "psnr": "kept"}} for m, r in rows.items() if m != "noisy"}
    saved = []
    again = score.score_track("pilot", known, data, FAKE, no_motion, "cpu", previous=done, on_clip=saved.append)
    assert again["perfect"][name]["psnr"] == "kept" != again["noisy"][name]["psnr"] and len(saved) == 1
    # Rows from before the beat was measured get it, and keep the rest.
    older = {m: {name: {k: v for k, v in r.items() if not k.startswith("beat")} | {"psnr": "kept"}} for m, r in rows.items()}
    newer = score.score_track("pilot", known, data, FAKE, no_motion, "cpu", previous=older)
    assert all(r[name]["psnr"] == "kept" and "beat_share" in r[name] for r in newer.values())


def test_a_steady_beat_is_found(tmp_path):
    rng = np.random.default_rng(1)
    texture = rng.integers(60, 190, (64, 96, 3)).astype(float)
    soft = 125 + (texture - 125) * 0.5

    def clip(name, strength):
        frames = [np.clip(soft + (texture - soft) * strength(i), 0, 255).astype(np.uint8) for i in range(121)]
        video.write(tmp_path / f"{name}.mp4", frames, 24)
        return beat.sharpness(tmp_path / f"{name}.mp4")

    plain = clip("plain", lambda i: 0.2)
    snaps = beat.beat(clip("snaps", lambda i: 0.2 + 0.4 * (i % 15 == 0)), plain)
    assert snaps["beat_every"] == 15 and report.is_clear(snaps) and snaps["beat_jump"] > 0.2
    assert not report.is_clear(beat.beat(clip("steady", lambda i: 0.5), plain))
    assert not report.is_clear(beat.beat(clip("focus pull", lambda i: i / 120), plain))
    # A beat that is in the film already is not the model's.
    film = clip("film", lambda i: 0.2 + 0.4 * (i % 12 == 0))
    assert not report.is_clear(beat.beat(film * 1.3, film))


def test_a_missing_beat_is_added_to_the_video_that_was_scored(tmp_path):
    frame = np.random.default_rng(3).integers(0, 255, (64, 96, 3), np.uint8)
    scores = {}
    for model in ("lanczos", "same", "remade"):
        path = tmp_path / model / "text.clean.mp4"
        video.write(path, [frame] * 30, 24)
        scores[model] = {"text.clean": {"psnr": 30.0, "stamp": f"2-{video.fingerprint(path)}"}}
    video.write(tmp_path / "remade" / "text.clean.mp4", [frame] * 29, 24)
    assert beat.add_missing(scores, tmp_path) == ["remade text.clean"]
    assert scores["same"]["text.clean"]["beat_share"] == 0 and scores["same"]["text.clean"]["psnr"] == 30
    assert "beat_share" not in scores["remade"]["text.clean"]


def test_chance_is_not_a_beat():
    rng = np.random.default_rng(2)
    found = [beat.beat(1 + rng.normal(0, 0.05, 121), np.ones(121)) for _ in range(200)]
    assert not any(map(report.is_clear, found))
    assert beat.beat(np.ones(6), np.ones(6))["beat_every"] is None


def _folder(data, model):
    folder = data / "output" / "pilot" / model
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def test_warp_follows_motion():
    image = torch.rand(1, 1, 32, 48)
    shifted = torch.roll(image, 3, dims=-1)
    flow = torch.zeros(1, 2, 32, 48)
    flow[:, 0] = 3
    followed, inside = score.warp(shifted, flow)
    assert torch.allclose(followed[..., :45], image[..., :45], atol=1e-4)
    assert not inside[..., 45:].any()


def test_ssim_and_psnr_match_scikit_image():
    metrics = pytest.importorskip("skimage.metrics")
    rng = np.random.default_rng(1)
    a = rng.random((80, 96)).astype(np.float64)
    b = np.clip(a + rng.normal(0, 0.1, a.shape), 0, 1)
    ta, tb = (torch.from_numpy(v)[None, None] for v in (a, b))
    assert score.psnr(ta, tb) == pytest.approx(metrics.peak_signal_noise_ratio(a, b, data_range=1), abs=1e-6)
    _, full = metrics.structural_similarity(a, b, data_range=1, gaussian_weights=True, sigma=1.5,
                                            use_sample_covariance=False, win_size=11, full=True)
    assert score.ssim(ta, tb) == pytest.approx(full[5:-5, 5:-5].mean(), abs=1e-3)


class FakeEngine:
    """Stands in for the suite's engine: resizes, or fails on request."""

    def __init__(self, fail_on=()):
        self.fail_on = fail_on

    def load(self, model):
        if model in self.fail_on:
            raise RuntimeError("weights are missing")

    def run(self, task):
        if any(word in task["source"] for word in self.fail_on):
            raise RuntimeError("CUDA out of memory")
        width, height = task["dst"]
        video.ffmpeg(["-i", task["source"], "-vf", f"scale={width}:{height}", *video.LOSSLESS,
                      Path(task["folder"]) / "00000.body.mp4"])


def small_catalog():
    return dataclasses.replace(CATALOG, clips={"text": TEXT}, tracks={
        "pilot": dataclasses.replace(CATALOG.tracks["pilot"], clips=("text",))})


def test_runner_records_results_and_failures(data, tmp_path):
    known, model = small_catalog(), CATALOG.models["relayvsr"]
    record = runner.run(model, "pilot", known, data, tmp_path, engine=FakeEngine())
    assert [r["output"] for r in record["clips"].values()] == [[1920, 1080]] * 2
    record = runner.run(model, "pilot", known, data, tmp_path, engine=FakeEngine(["relayvsr"]))
    assert record["failure"]["message"] == "weights are missing"
    record = runner.run(model, "pilot", known, data, tmp_path, engine=FakeEngine(["compressed"]))
    assert "failure" in record["clips"]["text.compressed"] and "fps" in record["clips"]["text.clean"]


def test_each_size_gets_a_warm_up(data, tmp_path):
    known, model, engine = small_catalog(), CATALOG.models["relayvsr"], FakeEngine()
    ran = []
    plain, engine.run = engine.run, lambda task: (ran.append(Path(task["source"]).stem), plain(task))
    record = runner.run(model, "pilot", known, data, tmp_path, engine=engine)
    assert ran == ["text.clean", "text.clean", "text.compressed"] and set(record["warmup_seconds_by_clip"]) == {"text.clean"}
    ran.clear()
    record = runner.run(model, "pilot", known, data, tmp_path, engine=FakeEngine(["mp4"]))
    assert all("failure" in clip for clip in record["clips"].values()) and "failure" not in record


def test_a_run_goes_on_where_it_was_cut_off(data, tmp_path):
    known, model = small_catalog(), CATALOG.models["relayvsr"]
    half = runner.run(model, "pilot", known, data, tmp_path, engine=FakeEngine(["compressed"]))
    half["clips"]["text.clean"]["seconds"] = "kept"  # a mark, because two runs can take equally long
    whole = runner.run(model, "pilot", known, data, tmp_path, engine=FakeEngine(["clean"]), previous=half)
    assert whole["clips"]["text.clean"]["seconds"] == "kept" and "fps" in whole["clips"]["text.compressed"]
    whole["clips"]["text.compressed"]["seconds"] = "kept"
    again = runner.run(model, "pilot", known, data, tmp_path, engine=FakeEngine(), previous=whole, redo=["text.clean"])
    assert again["clips"]["text.compressed"]["seconds"] == "kept" and again["clips"]["text.clean"]["seconds"] != "kept"
    older = {**half, "suite": CATALOG.suite["same_results"][0]}
    assert runner.run(model, "pilot", known, data, tmp_path, engine=FakeEngine(), previous=older)["clips"]["text.clean"][
        "suite"] == older["suite"]
    other = runner.run(model, "pilot", known, data, tmp_path, engine=FakeEngine(), previous={**half, "suite": "older"})
    assert other["clips"]["text.clean"]["seconds"] != "kept"


def test_old_film_gets_square_pixels(tmp_path):
    frames = (np.full((480, 720, 3), 90 + n % 8, np.uint8) for n in range(170))
    video.write(tmp_path / "film.mp4", frames, 30, ["-vf", "setsar=10/11", "-c:v", "libx264", "-qp", "0"])
    clip = dataclasses.replace(CATALOG.clips["old-film"], start=0.0)
    assert clip.film["interlaced"]
    clips.cut(str(tmp_path / "film.mp4"), clip, CATALOG, tmp_path / "cut.mp4")
    made = video.probe(tmp_path / "cut.mp4")
    assert (made["width"], made["frames"]) == (654, 121) and abs(made["width"] / made["height"] - 16 / 9) < 0.02


def test_unfrozen_clips_block_real_runs(data, tmp_path):
    with pytest.raises(RuntimeError, match="not frozen"):
        runner.run(CATALOG.models["lanczos"], "pilot", dataclasses.replace(CATALOG, frozen=False), data, tmp_path)


def row(lpips, dists, flicker=1.0):
    return {"lpips": lpips, "dists": dists, "flicker": flicker, "flicker_of_guide": 1.0, "fidelity_psnr": 40.0}


def result(seconds):
    return {"frames": 97, "seconds": seconds, "peak_memory_gib": 10.0, "low_memory_mode": False}


def test_summary_rules():
    known = small_catalog()
    both = lambda value: {"text.clean": value, "text.compressed": value}  # noqa: E731
    raw = {
        "lanczos": {"clips": both(result(1))}, "relayvsr": {"clips": both(result(10))},
        "recavsr": {"clips": both(result(5))}, "seedvr2-3b": {"clips": both(result(50))},
        "flashvsr-plus": {"clips": {}, "failure": {"message": "CUDA out of memory"}},
        "seedvr2-7b": {"clips": {"text.clean": result(9), "text.compressed": {"failure": {"message": "lost"}}}},
    }
    scores = {
        "lanczos": both(row(0.4, 0.2)), "relayvsr": both(row(0.2, 0.1)), "recavsr": both(row(0.206, 0.103, 1.5)),
        "seedvr2-3b": both(row(0.3, 0.15)), "seedvr2-7b": {"text.clean": row(0.01, 0.01)},
    }
    summary = report.summarise(known, "pilot", raw, scores)
    rows = summary["models"]
    assert rows["lanczos"]["quality"] == 1 and rows["relayvsr"]["quality"] == 0.5
    assert rows["recavsr"]["flicker_warning"] and not rows["relayvsr"]["flicker_warning"]
    assert rows["relayvsr"]["fps"] == 9.7
    assert rows["relayvsr"]["cost_per_minute_usd"] == pytest.approx(1440 / 9.7 / 3600 * report.hourly("L40S"), abs=1e-3)
    # A model that lost a clip has a row, but can't win.
    assert rows["seedvr2-7b"]["status"] == "partly failed"
    assert summary["picks"] == {"text": {"best": "relayvsr", "close": ["recavsr"]}}
    table = report.markdown(summary)
    assert "failed: CUDA out of memory" in table and "not run" in table and "1.50x (high)" in table


def test_the_beat_gets_a_table_of_its_own():
    known = small_catalog()
    raw = {m: {"clips": {"text.clean": result(1), "text.compressed": result(1)}} for m in ("lanczos", "relayvsr", "recavsr")}
    beats = lambda share: {"beat_every": 15, "beat_share": share, "beat_jump": 0.3}  # noqa: E731
    scores = {
        "lanczos": {"text.clean": row(0.4, 0.2)},
        "relayvsr": {"text.clean": row(0.2, 0.1) | beats(0.8), "text.compressed": row(0.2, 0.1) | beats(0.1)},
        "recavsr": {"text.clean": row(0.2, 0.1) | beats(0.1)},
    }
    table = report.markdown(report.summarise(known, "pilot", raw, scores))
    assert "| RelayVSR | 1 of 2 | 15 frames | 30% |" in table and "| ReCaVSR | 0 of 1 | none |  |" in table


def test_collect_writes_files(tmp_path):
    raw = tmp_path / "raw" / "pilot"
    raw.mkdir(parents=True)
    (raw / "lanczos.json").write_text(json.dumps({"clips": {"text.clean": result(1)}}))
    assert set(report.collect(CATALOG, tmp_path)) == {"pilot"}
    assert (tmp_path / "summary.json").exists() and (tmp_path / "pilot.md").exists()


def test_against_the_real_suite(data, tmp_path):
    """Lanczos through the suite's own engine. Runs when its serving folder is on the path."""
    pytest.importorskip("videoserve")
    from videoserve.engine import Engine
    from videoserve.registry import MODELS

    runner.register(CATALOG.models["compact"], weights_only=True)
    assert "compact" in MODELS
    assert all(m.key in MODELS or m.weights for m in CATALOG.models.values())
    record = runner.run(CATALOG.models["lanczos"], "pilot", small_catalog(), data, tmp_path, engine=Engine(tmp_path))
    assert "failure" not in record and all("failure" not in r for r in record["clips"].values()), record


def test_modal_file(monkeypatch):
    modal = pytest.importorskip("modal")
    sys.modules.pop("modal_bench", None)
    import modal_bench

    assert set(modal_bench.RUNNERS) == {m.image for m in CATALOG.models.values()} == set(modal_bench.IMAGES)
    book: dict = {}
    monkeypatch.setattr(modal_bench, "ledger", book)

    class Call:
        def remote(self, *args):
            return args

    assert modal_bench.paid(Call(), "a", 30, "L40S", 6, 64, 3600, 1) == (1,)
    assert 0 < modal_bench.total() < 0.1
    with pytest.raises(SystemExit, match="limit"):
        modal_bench.paid(Call(), "b", 1.0, "L40S", 6, 64, 3600)
    assert len(book) == 1 and modal

    # A queue goes through its steps in order and stops at the first problem.
    log: dict = {}
    done = []
    monkeypatch.setattr(modal_bench, "progress", log)
    monkeypatch.setattr(modal_bench, "_paid", lambda function, label, limit, box, minutes, *args: done.append((label, minutes)) or {})
    modal_bench.conduct.local(["ai", "clips@30", "score:full"], 30)
    assert done == [("AI clips", 75), ("test clips", 30), ("scoring full", 90)] and log["log"][-1].endswith("all done")
    assert "missing: ai-face.source" in str(log)
    with pytest.raises(RuntimeError, match="unknown"):
        modal_bench.conduct.local(["nonsense", "ai"], 30)
    assert len(done) == 3 and "stopped" in log["log"][-1]


def test_contact_sheet_of_some_seconds(tmp_path):
    video.write(tmp_path / "film.mp4", (np.full((90, 160, 3), n * 4, np.uint8) for n in range(48)), 24)
    clips.contact_sheet(str(tmp_path / "film.mp4"), tmp_path / "near.jpg", 0.25, start=0.5, count=6)
    clips.contact_sheet(str(tmp_path / "film.mp4"), tmp_path / "whole.jpg", 0.5)
    assert [video.probe(tmp_path / f"{n}.jpg")["height"] for n in ("near", "whole")] == [136, 136]
