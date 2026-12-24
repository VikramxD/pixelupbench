# Method

This is the plan for the 2026 edition. The pilot comes first. Its clips and settings are locked before any model runs, by setting `frozen = true` in [clips.toml](clips.toml), and the runner refuses to start before that. The full edition's plan will be registered publicly before its first vote.

**Who makes this:** the author of PixelUpBench also makes the [Video Upscaling Suite](https://github.com/VikramxD/VEnhancer-ComfyUI-Wrapper), a free ComfyUI node pack built on these models, and may train an upscaler of their own. The suite's code runs the models here. No model's authors are involved.

## Votes decide the ranking

Voters watch two results of the same clip side by side, in sync and without names, and can switch both to the input. They pick the one they would keep, or call a tie. Automatic scores support the ranking but don't decide it: [a 2026 study](https://arxiv.org/abs/2605.25940) of diffusion upscalers found that none of them can replace viewers.

Each voter gets every pair of entries once, on clips and sides chosen at random. Two comparisons come back with the sides swapped, and in one the worse video is obvious. These checks show who was guessing. A vote is possible only after the clip has played to the end.

The pilot's votes test the voting page and measure how long a vote takes. They are too few for a ranking, and none will be published from them.

## The pilot

Ten clips of 121 frames at 24 frames per second:

| Clips | Input | Output |
| --- | --- | --- |
| Four AI videos, made with Wan2.2-TI2V-5B | 1280x704 | 2560x1408 |
| Two of people, two animated, one of text, each with a known original | 480x270 | 1920x1080 |
| One film from 1906, deinterlaced and with square pixels | 652x366 | 1080p |

The small versions are plain downscales of a 1080p original. All but one are then encoded with low-quality H.264 (x264, CRF 32), as clips from the web often are.

Every model gets the same files, seed 42, an L40S GPU, and the settings that the suite ships with. Nothing is tuned per clip. A model that fails gets a row that says why.

## What is measured

- **Speed:** output frames per second, including decoding and encoding, after an untimed warm-up at the same size. Each clip is timed once. Loading the model is reported separately.
- **Memory:** the highest use of the whole GPU, read from the driver every 50 ms. Speed, memory and cost are given apart for the 1080p clips and the larger AI clips.
- **Cost per minute:** for one minute of 24 fps video at Modal's list price for the GPU, 6 CPU cores and 64 GB of memory, without start-up.
- **Closeness to the original:** LPIPS and DISTS on every second frame. Each is divided by the value that Lanczos gets on the same clip, and the two are averaged. 1.00 is as far from the original as plain resizing, and lower is better.
- **Flicker:** how much a point followed along the motion changes from frame to frame, added up over the clips and divided by the same sum for the originals. (Changed after the first scoring: a mean of the ratios per clip was dominated by the cartoon, whose background stands still.) Above 1.25 gets a warning. Less than 1 can mean blur.

PSNR, SSIM and MUSIQ are in the raw data only.

Planned for the full edition, not built yet: whether text still reads correctly, whether faces are still the same person, how much fine detail is invented, and drift over 30 seconds.

## Changes after the clips were locked

- **SeedVR2 7B** ran out of memory at 1080p because of a setting in the suite. That was fixed and those clips were run again.
- **Kandinsky VSR 2.0** had dark frame corners, caused by a rounding limit in its own code. The suite now avoids it, and all its clips were run again. Upstream's own code still has the defect.
- **The cartoon clip** cuts to a new scene on its very last frame. All entries got the same input, so it stays.

## What this can't tell you

- **The pilot is small.** Ten clips show what works and what breaks, not which model is best.
- **Automatic scores are not neutral.** The ReCaVSR paper, for example, lists LPIPS as a training loss, which can flatter it.
- **The films are well known.** Models may have seen them in training, and nobody outside can check that.
- **The settings are the suite's.** A model's authors may get more out of it.

## Adding a model

Add an entry to models.toml. A model that loads with [spandrel](https://github.com/chaiNNer-org/spandrel) and upscales 4x needs nothing else. Any other needs an adapter in the suite. Models trained on any film in clips.toml, or by the author of this benchmark, are marked as such.
