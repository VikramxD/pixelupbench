import io
import json

import numpy as np
import pytest

from pixelupbench import video, vote

CLIPS = [f"clip{n}" for n in range(10)]
ENTRIES = ["flashvsr-plus", "kandinsky-vsr", "lanczos", "realesrgan", "recavsr", "relayvsr", "seedvr2-7b"]
MANIFEST = {clip: ENTRIES for clip in CLIPS}
VOTER = "0123456789abcdef"


def test_ballot_covers_every_pair_once_and_adds_checks():
    trials = vote.ballot(MANIFEST, VOTER)
    assert trials == vote.ballot(MANIFEST, VOTER) != vote.ballot(MANIFEST, "f" * 16)
    real = [t for t in trials if t["kind"] == "vote"]
    assert len({frozenset((t["left"], t["right"])) for t in real}) == len(real) == 21
    per_clip = [sum(t["clip"] == clip for t in real) for clip in CLIPS]
    assert max(per_clip) - min(per_clip) <= 1
    for number, trial in enumerate(trials):
        if trial["kind"] == "repeat":
            swapped = {"kind": "vote", "clip": trial["clip"], "left": trial["right"], "right": trial["left"]}
            assert swapped in trials[:number]
    assert [t["kind"] for t in trials].count("repeat") == 2 and [t["kind"] for t in trials].count("check") == 1


def test_sides_are_fair():
    trials = [t for n in range(300) for t in vote.ballot(MANIFEST, f"{n:016x}") if t["kind"] == "vote"]
    left = sum(t["left"] == "lanczos" for t in trials)
    both = sum("lanczos" in (t["left"], t["right"]) for t in trials)
    assert 0.45 < left / both < 0.55


def test_ballot_skips_results_that_failed():
    trials = vote.ballot({"a": ["lanczos", "recavsr"], "b": ["lanczos", "relayvsr"]}, VOTER)
    assert {frozenset((t["left"], t["right"])) for t in trials if t["kind"] == "vote"} == {
        frozenset(("lanczos", "recavsr")), frozenset(("lanczos", "relayvsr"))}


@pytest.fixture(scope="module")
def folder(tmp_path_factory):
    root = tmp_path_factory.mktemp("vote")
    rng = np.random.default_rng(1)
    frames = [rng.integers(0, 255, (72, 128, 3), np.uint8) for _ in range(6)]
    video.write(root / "input" / "a.source.mp4", [f[::2, ::2] for f in frames], 24)
    for entry in ("lanczos", "recavsr"):
        video.write(root / "output" / entry / "a.source.mp4", frames, 24)
    manifest = vote.build({"a": "a.source", "b": "b.source"}, ["lanczos", "recavsr", "relayvsr"], root, root / "output", root / "vote")
    made = {path: path.stat().st_mtime_ns for path in (root / "vote").rglob("*.mp4")}
    vote.build({"a": "a.source", "b": "b.source"}, ["lanczos", "recavsr", "relayvsr"], root, root / "output", root / "vote")
    assert made == {path: path.stat().st_mtime_ns for path in (root / "vote").rglob("*.mp4")}  # nothing is made twice
    assert manifest == {"a": ["lanczos", "recavsr"]}
    assert video.probe(root / "vote" / "media" / "a" / "check.mp4")["width"] == 128
    return root / "vote"


def request(app, method, path, query="", body=None):
    raw = json.dumps(body).encode() if body is not None else b""
    seen = {}
    environ = {"REQUEST_METHOD": method, "PATH_INFO": path, "QUERY_STRING": query, "CONTENT_LENGTH": str(len(raw)),
               "wsgi.input": io.BytesIO(raw)}
    out = b"".join(app(environ, lambda status, headers: seen.update(status=int(status[:3]), headers=dict(headers))))
    return seen["status"], out, seen["headers"]


def test_app_hides_names_and_keeps_the_first_vote(folder):
    calls = []
    app = vote.make_app(folder, key="k", saved=lambda: calls.append(1))
    assert request(app, "GET", "/")[0] == 403 and request(app, "GET", "/", "key=no")[0] == 403
    assert b"Which video looks better" in request(app, "GET", "/", "key=k")[1]
    total = json.loads(request(app, "GET", f"/ballot/{VOTER}", "key=k")[1])["total"]
    status, sent, headers = request(app, "GET", f"/media/{VOTER}/0/left", "key=k")
    assert status == 200 and int(headers["Content-Length"]) == len(sent)
    assert not any(entry in str(headers) for entry in ENTRIES)
    for path in (f"/media/{VOTER}/{total}/left", f"/media/{VOTER}/0/lanczos", "/media/../0/left", "/nothing"):
        assert request(app, "GET", path, "key=k")[0] in (400, 404)
    good = {"choice": "left", "seconds": 12.34, "zoomed": True, "saw_input": False}
    for bad in ({}, {**good, "choice": "lanczos"}, {**good, "seconds": -1}, {**good, "seconds": float("nan")}, [1]):
        assert request(app, "POST", f"/vote/{VOTER}/0", "key=k", bad)[0] == 400
    assert json.loads(request(app, "POST", f"/vote/{VOTER}/0", "key=k", good)[1]) == {"saved": True}
    assert json.loads(request(app, "POST", f"/vote/{VOTER}/0", "key=k", {**good, "choice": "tie"})[1]) == {"saved": False}
    assert calls == [1]
    [stored] = vote.read_votes(folder)
    assert stored["choice"] == "left" and stored["seconds"] == 12.3
    assert json.loads(request(app, "GET", f"/ballot/{VOTER}", "key=k")[1])["done"] == [0]


def test_summary_is_about_the_page_not_the_winner():
    base = {"voter": VOTER, "clip": "a", "seconds": 10}
    votes = [
        {**base, "kind": "vote", "left": "lanczos", "right": "recavsr", "choice": "right"},
        {**base, "kind": "repeat", "left": "recavsr", "right": "lanczos", "choice": "left", "seconds": 20},
        {**base, "kind": "check", "left": "check", "right": "lanczos", "choice": "tie", "seconds": 30},
    ]
    assert vote.summary(votes) == {
        "voters": 1, "votes": 3, "median_seconds": 20, "ties": 0, "repeats_same_answer": [1, 1], "checks_passed": [0, 1]}
    assert vote.summary([])["median_seconds"] is None
