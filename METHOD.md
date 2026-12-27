# Method

This is the plan for the 2026 edition. The pilot came first. Clips and settings are locked before any model runs, by setting `frozen = true` in [clips.toml](clips.toml), and the runner refuses to start before that. The full edition's plan will be registered publicly before its first vote.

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

## The full edition

Forty clips: the ten of the pilot and 30 new ones, of the same length and made the same way.

| Kind | Clips | Where they come from |
| --- | --- | --- |
| AI video | 16 | 14 made with Wan2.2-TI2V-5B, two with Motif-Video-2B |
| People | 8 | Netflix Open Content and Tears of Steel |
| Text | 6 | Drawn for this benchmark, two of them over film, so every letter is known |
| Animation | 5 | Big Buck Bunny, Sita Sings the Blues, Morevna and Glass Half |
| Old film and tape | 5 | Public domain, 1906 to 1997 |

AI video gets a ranking of its own, because these clips have no original to compare with. Six clips were planned from Motif-Video-2B, but each took an hour to make, so there are only two. The AI ranking therefore says most about Wan. Motif-Video-2B makes 1280x736, and 16 rows are cut from the top and the bottom. It uses the video decoder of an older Wan model, so the two generators are not fully independent.

Results of the pilot count for its ten clips. They are not run again, because the files, the code and the GPU are the same.

Clips have 24 frames per second. The Netflix films (60), Morevna (25) and the two tapes (30) are slowed down a little instead of dropping frames unevenly: from Netflix every second frame is used. The films from the 1950s are put back into their original frames, and the tapes are deinterlaced.

One more clip is 30 seconds long and shows drift. It is not part of the vote.

## What is measured

- **Speed:** output frames per second, including decoding and encoding, after an untimed warm-up at the same size. Each clip is timed once. Loading the model is reported separately.
- **Memory:** the highest use of the whole GPU, read from the driver every 50 ms. Speed, memory and cost are given apart for the 1080p clips and the larger AI clips.
- **Cost per minute:** for one minute of 24 fps video at Modal's list price for the GPU, 6 CPU cores and 64 GB of memory, without start-up.
- **Closeness to the original:** LPIPS and DISTS on every second frame. Each is divided by the value that Lanczos gets on the same clip, and the two are averaged. 1.00 is as far from the original as plain resizing, and lower is better.
- **Flicker:** how much a point followed along the motion changes from frame to frame, added up over the clips and divided by the same sum for the originals. (Changed after the first scoring: a mean of the ratios per clip was dominated by the cartoon, whose background stands still.) Above 1.25 gets a warning. Less than 1 can mean blur.
- **Steady beat:** whether sharpness jumps at a fixed interval, which the flicker score adds up and loses. Sharpness is the mean difference of a pixel's brightness from its four neighbours, divided by the same number for Lanczos on that clip, so a rhythm in the film itself doesn't count. Every interval from 2 to 24 frames is tried. A beat is called clear when one interval explains at least half of the change and the sharpest frame is at least 5% sharper than the softest. A beat slower than one second can't be found.

PSNR, SSIM and MUSIQ are in the raw data only.

The full edition also checks what a model kept and what it made up. These tests need an original, so they don't cover the AI clips or old film:

- **Text:** [EasyOCR](https://github.com/JaidedAI/EasyOCR) reads the original once a second. Only text that it reads there with confidence counts. The same places are then read in the result, and the score is the share of characters that still match.
- **Faces:** OpenCV's YuNet finds the faces in the original, at least 48 pixels wide and high. SFace then compares each with the same place in the result. The score is the share it takes for the same person, at its authors' threshold of 0.363.
- **Invented detail:** both pictures are cut down to what is finer than the input could hold. One number is how much of that the result has, compared with the original. The other is how much of it matches the original: 100% for the original itself, about 0% for texture that has nothing to do with it. Detail that is slightly out of place counts as wrong too, so this test is strict. The text clips are left out.
- **Drift:** on the 30-second clip, the largest colour shift against the first second, and how the amount of fine detail changes between the first and last five seconds. Both are measured against the input or Lanczos, so changes in the film itself don't count.

## Changes after the clips were locked

- **SeedVR2 7B** ran out of memory at 1080p because of a setting in the suite. That was fixed and those clips were run again.
- **Kandinsky VSR 2.0** had dark frame corners, caused by a rounding limit in its own code. The suite now avoids it, and all its clips were run again. Upstream's own code still has the defect.
- **The steady beat** was added after the pilot, because RelayVSR showed one that the flicker score missed. Its limits were set with the pilot's results in view. The 30 clips that came after are the fair test: RelayVSR has a clear beat every 15 frames in 16 of them, and in 24 of all 40. That is how often its large model redraws a frame. No other model has a clear beat at one interval in more than four of the 40. SeedVR2 has a weaker one, every 10 frames in most AI clips and every 18 in many 1080p clips, which matches how often the suite starts a new batch of frames for it.
- **The cartoon clip** cuts to a new scene on its very last frame. All entries got the same input, so it stays.

## What this can't tell you

- **The pilot is small.** Ten clips show what works and what breaks, not which model is best.
- **Automatic scores are not neutral.** The ReCaVSR paper, for example, lists LPIPS as a training loss, which can flatter it.
- **The films are well known.** Models may have seen them in training, and nobody outside can check that.
- **The settings are the suite's.** A model's authors may get more out of it.

## Adding a model

Add an entry to models.toml. A model that loads with [spandrel](https://github.com/chaiNNer-org/spandrel) and upscales 4x needs nothing else. Any other needs an adapter in the suite. Models trained on any film in clips.toml, or by the author of this benchmark, are marked as such.
