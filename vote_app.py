"""The voting page on Modal, for people who can't use the computer that holds the results.

    modal run modal_bench.py::voting --track full    # makes the copies for browsers and prints the key
    modal deploy vote_app.py            # prints the address; add ?key=<key> to it
    modal app stop pixelupbench-vote    # when the voting is over

One small container runs while somebody is on the page and stops soon after. The spending limit
in modal_bench.py does not cover it.
"""

from pathlib import Path

import modal

DATA = Path("/data")
TRACK = "full"
app = modal.App("pixelupbench-vote")
data = modal.Volume.from_name("pixelupbench-data", create_if_missing=True, version=2)
image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("numpy>=1.26,<3")
    .add_local_python_source("pixelupbench")
    .add_local_file(Path(__file__).resolve().parent / "pixelupbench" / "vote.html", "/root/pixelupbench/vote.html")
)


@app.function(image=image, volumes={DATA: data}, cpu=(0.5, 0.5), memory=(1024, 1024), max_containers=1, scaledown_window=60)
@modal.concurrent(max_inputs=20)
@modal.wsgi_app()
def page():
    from pixelupbench import vote

    folder = DATA / vote.folder_name(TRACK)
    return vote.make_app(folder, key=(folder / "key").read_text().strip(), saved=data.commit)
