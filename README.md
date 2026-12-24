# PixelUpBench

Which open video upscaler should you use for your clip? PixelUpBench runs them on the same clips, under the same rules, and shows quality, flicker, speed, memory and cost side by side. Failures are listed too.

> **Status, December 2026:** the clips, models, measures and rules are set out in [METHOD.md](METHOD.md), and the code is tested without a GPU. **No model of this edition has been run yet**, so there are no results here. The start times of the clips still have to be chosen.

## What is compared

- **Video diffusion:** FlashVSR+ Turbo, ReCaVSR, RelayVSR, SeedVR2 (3B and 7B) and Kandinsky VSR 2.0
- **Frame by frame:** Real-ESRGAN, 4xLSDIRCompactR3 and 4xNomosWebPhoto RealPLKSR
- **Smaller weights for 24 GB cards:** int8, Q8 and Q4 versions of four of them
- **Baseline:** plain Lanczos resizing

The clips cover people, nature, fast motion, 3D and 2D animation, text, old film and AI video. All of them may be republished. [Sources and licences](clips.toml)

## Run it yourself

The models run on your [Modal](https://modal.com) account, which bills you. You need Python 3.11 or newer and Git.

```bash
git clone https://github.com/VikramxD/pixelupbench && cd pixelupbench
pip install modal && modal setup

modal run modal_bench.py::sheets                 # stills of the films, for choosing the clips
modal run modal_bench.py::prepare                # clips and model weights
modal run modal_bench.py::bench --track 1080p    # then: --track 4k and --track small
modal run modal_bench.py::spent                  # estimated spending so far
```

**Spending limit:** `$30` over all commands together, unless you pass another `--limit`. A container starts only if its longest possible run fits in what is left. Building the images is not counted.

Results land in `results/`: raw numbers per model, scores per clip, and the tables. To test some models only, add `--models recavsr,seedvr2-3b`.

## Check the code without a GPU

```bash
pip install -e ".[dev]" && pytest
```

## The 2024 edition

The first edition compared frame-by-frame models on an A40 GPU. Its code and numbers are in [legacy/2024](legacy/2024), with [notes on why they should not be compared](legacy/2024/NOTES.md) with each other or with this edition.

## Licence

The code is [MIT](LICENSE). Clips and models keep their own licences.
