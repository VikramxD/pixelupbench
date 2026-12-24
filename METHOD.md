# Method

Written before any model was run. Once the first result exists, the clips, settings, measures and rules below do not change for that edition. The commit history shows it.

**Who made this:** the author of PixelUpBench also makes the [Video Upscaling Suite](https://github.com/VikramxD/VEnhancer-ComfyUI-Wrapper), a free ComfyUI node pack built on these models. The suite's own code runs the models here. No model's authors were involved, and none paid.

## Clips

Each clip is 97 frames at 24 frames per second, except the two AI clips, which are 81 frames at 16. The list, with sources and licences, is in [clips.toml](clips.toml).

- **Seven clips with a known original.** The original is brought to 1920x1080. Models get two small versions of it, both 480x270: `clean`, a plain downscale, and `compressed`, the same after a low-quality H.264 encode (x264, CRF 32).
- **Three clips that really are low quality:** a film from 1906 and two clips from an AI video model. There is no original, so no winner is named for them. The videos are there to be looked at.

Start times are chosen from stills of the source films, before any model runs. `frozen = true` in clips.toml marks that point, and the runner refuses to start before it. SHA-256 sums of every clip are published with the results.

## Models

[models.toml](models.toml) lists them, and what was left out and why. Every model:

- gets the same files, the same output size, and seed 42;
- runs with the settings the suite ships with, never tuned per clip;
- runs on the same type of GPU as the others in its table;
- has a row in the results, also when it fails. The row then says why.

Plain Lanczos resizing is the baseline.

## Runs

| Table | GPU | Output | Clips |
| --- | --- | --- | --- |
| 1080p | L40S, 48 GB | 1920x1080 | all |
| 4K | L40S, 48 GB | 3840x2160 from 960x540 | two, for speed and memory only |
| Small GPU | L4, 24 GB | 1920x1080 | three |

There is no 4K quality score: the sources are not sharp enough at 4K to serve as the truth.

## What is measured

**Quality** compares a result with the original, using LPIPS (AlexNet) and DISTS on every second frame. Each is divided by the value that Lanczos gets on the same clip, and the two are averaged. 1.00 is as far from the original as plain resizing, and lower is better. Clips are combined with the geometric mean.

These two were chosen because of [a 2026 study with 32 viewers](https://arxiv.org/abs/2605.25940) of diffusion-based video upscalers. Scores of this kind followed the viewers best when versions of the same clip were compared. PSNR and SSIM, and every tested score that needs no original, followed them less well.

**Flicker** follows points along the motion of the original (RAFT optical flow) and measures how much they change from one frame to the next, divided by the same change in the original. 1.00 is as steady as the original, more is flicker, and less can mean blur. Above 1.25 gets a warning.

**Speed** is output frames per second for a whole clip, including decoding and encoding, after one untimed warm-up clip. Loading the model is reported separately. Each clip is timed once.

**Memory** is the highest use of the whole GPU, read from the driver every 50 ms. Some models keep more in memory when there is more, so the small-GPU table says what they can live with. If the suite had to fall back to its low-memory mode, the row says so.

**Cost per minute** is for one minute of 24 fps video at Modal's list price for the GPU, 6 CPU cores and 64 GB of memory, without start-up.

**Also published, but not used for ranking:** PSNR, SSIM, MUSIQ for the clips without an original, and fidelity, which shrinks the result back and compares it with the input.

## Naming a winner

- Winners are named per kind of clip, not overall.
- Only a model that finished every clip can win.
- Everything within 5% of the best is a tie, and is listed as one.

## What this can't tell you

- **Scores are not viewers.** The same study concluded that no score can replace people looking at the video. Watch the clips before you choose.
- **The scores are not neutral.** Several models were trained to do well on LPIPS or DISTS. The ReCaVSR paper, for example, lists LPIPS as a training loss. That can flatter them.
- **There are few clips**, one or two for each kind. A win here is a hint, not a law.
- **The films are well known.** Models may have seen them in training, and nobody outside can check that.
- **The settings are the suite's.** A model's authors may get more out of it with their own.
- **Clips are four seconds long,** so slow drift in long videos does not show.

## Adding a model

Add an entry to models.toml. A model that loads with [spandrel](https://github.com/chaiNNer-org/spandrel) and upscales 4x needs nothing else. Any other needs an adapter in the suite. Models trained on any film in clips.toml, or by the author of this benchmark, are marked as such.
