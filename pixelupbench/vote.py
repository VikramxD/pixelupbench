"""The private voting page: which comparisons a voter gets, a small web app, and what the votes say about the page.

    python -m pixelupbench.vote build/vote    # on this computer, http://localhost:8000

vote_app.py serves the same app on Modal. A voting folder holds
    manifest.json                    clip -> entries that can be compared on it
    media/<clip>/<entry>.mp4         copies that browsers can play, plus input.mp4 and check.mp4
    votes/<voter>/<number>.json      one file per vote
"""

from __future__ import annotations

import json
import random
import re
import secrets
import statistics
import time
from itertools import combinations
from pathlib import Path
from typing import Callable

from . import video

INPUT, CHECK = "input", "check"
REPEATS, CHECKS = 2, 1
CHOICES = ("left", "right", "tie")
PAGE = Path(__file__).with_name("vote.html")
WEB = ["-c:v", "libx264", "-preset", "slow", "-crf", "12", "-pix_fmt", "yuv420p", "-movflags", "+faststart", *video.COLOUR]


# --- the comparisons ------------------------------------------------------------------------------


def ballot(manifest: dict[str, list[str]], voter: str) -> list[dict]:
    """Every pair of entries once, spread over the clips, plus repeats with swapped sides and an obvious one.

    It depends only on the manifest and the voter, so nothing has to be stored and a reload changes nothing.
    """
    rng = random.Random(voter)
    entries = sorted({entry for found in manifest.values() for entry in found})
    pairs = list(combinations(entries, 2))
    rng.shuffle(pairs)
    used = dict.fromkeys(sorted(manifest), 0)
    trials = []
    for pair in pairs:
        clips = [clip for clip in used if set(pair) <= set(manifest[clip])]
        if not clips:
            continue
        clip = min(clips, key=lambda c: (used[c], rng.random()))
        used[clip] += 1
        left, right = rng.sample(pair, 2)
        trials.append({"kind": "vote", "clip": clip, "left": left, "right": right})
    first = trials[: len(trials) // 2]
    for trial in rng.sample(first, min(REPEATS, len(first))):
        again = {"kind": "repeat", "clip": trial["clip"], "left": trial["right"], "right": trial["left"]}
        trials.insert(rng.randint(len(trials) * 3 // 4, len(trials)), again)
    usable = [clip for clip in used if manifest[clip]]
    for _ in range(CHECKS if usable else 0):
        clip = rng.choice(usable)
        good = "lanczos" if "lanczos" in manifest[clip] else rng.choice(manifest[clip])
        left, right = rng.sample((good, CHECK), 2)
        trials.insert(rng.randint(0, len(trials)), {"kind": "check", "clip": clip, "left": left, "right": right})
    return trials


def folder_name(track: str) -> str:
    """Each track has a page of its own, so that votes are never mixed."""
    return "vote" if track == "pilot" else f"vote-{track}"


# --- files ----------------------------------------------------------------------------------------


def _copy(source: Path, target: Path, *change) -> None:
    """Made once, and again only if the source is newer. A copy that was cut off never looks finished."""
    if target.exists() and target.stat().st_mtime >= source.stat().st_mtime:
        return
    partial = target.with_suffix(".part.mp4")
    video.ffmpeg(["-i", source, *change, *WEB, partial])
    partial.replace(target)


def build(clips: dict[str, str], entries: list[str], data: Path, outputs: Path, folder: Path,
          on_clip: Callable[[], None] = lambda: None) -> dict[str, list[str]]:
    """Copies for browsers. `clips` maps each clip to the name of its input. Results that failed are left out."""
    manifest = {}
    for clip, name in clips.items():
        media = folder / "media" / clip
        media.mkdir(parents=True, exist_ok=True)
        found = [entry for entry in entries if (outputs / entry / f"{name}.mp4").exists()]
        for entry in found:
            _copy(outputs / entry / f"{name}.mp4", media / f"{entry}.mp4")
        if found:
            size = video.probe(media / f"{found[0]}.mp4")
            blur = f"scale=iw/30:-2:flags=area,scale={size['width']}:{size['height']}:flags=bicubic"
            _copy(media / f"{found[0]}.mp4", media / f"{CHECK}.mp4", "-vf", blur)
            _copy(data / "input" / f"{name}.mp4", media / f"{INPUT}.mp4")
            manifest[clip] = found
        on_clip()
    (folder / "manifest.json").write_text(json.dumps(manifest, indent=2))
    return manifest


def read_votes(folder: Path) -> list[dict]:
    return [json.loads(path.read_text()) for path in sorted((folder / "votes").glob("*/*.json"))]


def summary(votes: list[dict]) -> dict:
    """How well the page works. It deliberately says nothing about which entry wins."""
    real = [vote for vote in votes if vote["kind"] != "check"]
    first = {(v["voter"], v["clip"], frozenset((v["left"], v["right"]))): v for v in votes if v["kind"] == "vote"}
    again = [(first.get((v["voter"], v["clip"], frozenset((v["left"], v["right"])))), v) for v in votes if v["kind"] == "repeat"]
    again = [(a, b) for a, b in again if a]
    checks = [vote for vote in votes if vote["kind"] == "check"]
    return {
        "voters": len({vote["voter"] for vote in votes}),
        "votes": len(votes),
        "median_seconds": round(statistics.median(v["seconds"] for v in votes), 1) if votes else None,
        "ties": sum(vote["choice"] == "tie" for vote in real),
        "repeats_same_answer": [sum(_picked(a) == _picked(b) for a, b in again), len(again)],
        "checks_passed": [sum(_picked(vote) not in (CHECK, "tie") for vote in checks), len(checks)],
    }


def _picked(vote: dict) -> str:
    return "tie" if vote["choice"] == "tie" else vote[vote["choice"]]


# --- the web app ----------------------------------------------------------------------------------


class Refused(Exception):
    def __init__(self, status: str):
        self.status = status


def make_app(folder: Path, key: str | None = None, saved: Callable[[], None] = lambda: None):
    """A WSGI app. With `key`, only links that end in ?key=<key> work. `saved` runs after each stored vote."""
    manifest = json.loads((folder / "manifest.json").read_text())

    def trials_of(voter: str) -> list[dict]:
        if not re.fullmatch(r"[0-9a-f]{16}", voter):
            raise Refused("400 Bad Request")
        return ballot(manifest, voter)

    def pick(trials: list[dict], number: str) -> dict:
        if not number.isdigit() or int(number) >= len(trials):
            raise Refused("404 Not Found")
        return trials[int(number)]

    def answer(environ) -> tuple[str, list, object]:
        from urllib.parse import parse_qs

        path, method = environ.get("PATH_INFO", "/"), environ["REQUEST_METHOD"]
        given = parse_qs(environ.get("QUERY_STRING", "")).get("key", [""])[0]
        if key and not secrets.compare_digest(given.encode(), key.encode()):
            raise Refused("403 Forbidden")
        parts = path.strip("/").split("/")
        if method == "GET" and path == "/":
            return "200 OK", [("Content-Type", "text/html; charset=utf-8")], [PAGE.read_bytes()]
        if method == "POST" and parts == ["voter"]:
            return _json({"voter": secrets.token_hex(8)})
        if method == "GET" and parts[0] == "ballot" and len(parts) == 2:
            total = len(trials_of(parts[1]))
            done = [n for n in range(total) if (folder / "votes" / parts[1] / f"{n}.json").exists()]
            return _json({"total": total, "done": done})
        if method == "GET" and parts[0] == "media" and len(parts) == 4:
            trial = pick(trials_of(parts[1]), parts[2])
            if parts[3] not in ("left", "right", INPUT):
                raise Refused("404 Not Found")
            # The address says left or right, never which entry it is.
            name = INPUT if parts[3] == INPUT else trial[parts[3]]
            return _file(folder / "media" / trial["clip"] / f"{name}.mp4")
        if method == "POST" and parts[0] == "vote" and len(parts) == 3:
            trial = pick(trials_of(parts[1]), parts[2])
            body = _body(environ)
            vote = {
                "voter": parts[1], "number": int(parts[2]), **trial, "choice": body["choice"], "seconds": body["seconds"],
                "zoomed": body["zoomed"], "saw_input": body["saw_input"], "at": round(time.time()),
            }
            target = folder / "votes" / parts[1] / f"{int(parts[2])}.json"
            target.parent.mkdir(parents=True, exist_ok=True)
            try:
                with open(target, "x") as handle:  # the first answer counts
                    json.dump(vote, handle)
            except FileExistsError:
                return _json({"saved": False})
            saved()
            return _json({"saved": True})
        raise Refused("404 Not Found")

    def app(environ, start_response):
        try:
            status, headers, body = answer(environ)
        except Refused as error:
            status, headers, body = error.status, [("Content-Type", "text/plain")], [error.status.encode()]
        start_response(status, [*headers, ("Cache-Control", "no-store"), ("Referrer-Policy", "no-referrer")])
        return body

    return app


def _json(value) -> tuple[str, list, list]:
    return "200 OK", [("Content-Type", "application/json")], [json.dumps(value).encode()]


def _file(path: Path) -> tuple[str, list, object]:
    # The page loads whole files before it plays them, so there is no need for range requests.
    return "200 OK", [("Content-Type", "video/mp4"), ("Content-Length", str(path.stat().st_size))], _chunks(path)


def _chunks(path: Path):
    with open(path, "rb") as handle:
        while chunk := handle.read(1 << 18):
            yield chunk


def _body(environ) -> dict:
    try:
        size = int(environ.get("CONTENT_LENGTH") or 0)
        body = json.loads(environ["wsgi.input"].read(size)) if 0 < size < 2000 else None
        seconds = round(float(body["seconds"]), 1)
        if body["choice"] not in CHOICES or not 0 <= seconds < 86400:
            raise ValueError
        return {"choice": body["choice"], "seconds": seconds, "zoomed": bool(body.get("zoomed")),
                "saw_input": bool(body.get("saw_input"))}
    except (ValueError, TypeError, KeyError):
        raise Refused("400 Bad Request") from None


def main() -> None:
    import argparse
    from socketserver import ThreadingMixIn
    from wsgiref.simple_server import WSGIServer, make_server

    parser = argparse.ArgumentParser(description="Serve the voting page on this computer.")
    parser.add_argument("folder", type=Path)
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--summary", action="store_true", help="print how the voting went, and stop")
    args = parser.parse_args()
    if args.summary:
        print(json.dumps(summary(read_votes(args.folder)), indent=2))
        return

    class Server(ThreadingMixIn, WSGIServer):
        daemon_threads = True

    print(f"voting page: http://localhost:{args.port}")
    make_server("127.0.0.1", args.port, make_app(args.folder), server_class=Server).serve_forever()


if __name__ == "__main__":
    main()
