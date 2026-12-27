# PixelUpBench

A blind test of open video upscalers. **Which one do people prefer, does it stay true to the original, and will it run on your GPU?**

> **Status, December 2026:** the pilot has run, and the full edition with 40 clips is being prepared. Its vote hasn't started. **If you plan to vote, don't open `results/` first**: the automatic scores there could influence you. [METHOD.md](METHOD.md) says how the test works.

The pilot compares six open upscalers with plain resizing on 10 clips, four of them AI video:

- **Video diffusion:** SeedVR2 7B, FlashVSR+ Turbo, ReCaVSR, RelayVSR and Kandinsky VSR 2.0
- **Frame by frame:** Real-ESRGAN
- **Baseline:** Lanczos resizing

All clips may be republished. [Sources and licences](clips.toml)

## Run it yourself

The models run on your [Modal](https://modal.com) account, which bills you. You need Python 3.11 or newer and Git.

```bash
git clone https://github.com/VikramxD/pixelupbench && cd pixelupbench
pip install modal && modal setup

modal run modal_bench.py::sheets                 # stills of the films, for choosing the clips
modal run modal_bench.py::prepare                # clips and model weights; clips that exist are kept
modal run modal_bench.py::bench --track pilot    # run the seven entries and score them; `full` for all 40 clips
modal run modal_bench.py::spent                  # estimated spending so far
```

These commands stop when your computer sleeps. The top of [modal_bench.py](modal_bench.py) shows how to queue the steps on Modal instead.

**Spending limit:** `$20` over all commands together, unless you pass another `--limit`. A container starts only if its longest possible run fits in what is left. Building the images, storage and the deployed voting page are not counted.

**Voting page:** `modal run modal_bench.py::voting` prepares it, and `python -m pixelupbench.vote build/vote` opens it on your computer. To let others vote, deploy [vote_app.py](vote_app.py).

Results land in `results/`: raw numbers per model, scores per clip, and the tables. To test some models only, add `--models recavsr,relayvsr`.

## Check the code without a GPU

```bash
pip install -e ".[dev]" && pytest
```

## The 2024 edition

The first edition compared frame-by-frame models on an A40 GPU. Its code and numbers are in [legacy/2024](legacy/2024), with [notes on why they should not be compared](legacy/2024/NOTES.md) with each other or with this edition.

## Licence

The code is [MIT](LICENSE). Clips and models keep their own licences.
