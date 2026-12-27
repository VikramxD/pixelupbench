| Model | Type | Quality (lower is better) | Flicker | Frames per second | Peak memory | Cost per minute |
| --- | --- | --- | --- | --- | --- | --- |
| SeedVR2 7B | video diffusion | 0.54 | 1.39x (high) | 0.55 | 37.9 GiB | $2.01 |
| RelayVSR | video diffusion | 0.58 | 1.24x | 22.75 | 16.8 GiB | $0.05 |
| ReCaVSR | video diffusion | 0.60 | 1.66x (high) | 12.32 | 15.5 GiB | $0.09 |
| Kandinsky VSR 2.0 | video diffusion | 0.68 | 1.15x | 1.02 | 24.0 GiB | $1.10 |
| FlashVSR+ Turbo | video diffusion | 0.69 | 1.86x (high) | 4.62 | 13.9 GiB | $0.24 |
| Real-ESRGAN x4plus | frame by frame | 0.74 | 1.39x (high) | 3.86 | 3.1 GiB | $0.29 |
| Lanczos resize | no AI | 1.00 | 0.96x | 151.61 | 0.4 GiB | no GPU |

At the larger output size of the AI clips:

| Model | Frames per second | Peak memory | Cost per minute |
| --- | --- | --- | --- |
| SeedVR2 7B | 0.29 | 37.6 GiB | $3.81 |
| RelayVSR | 5.89 | 24.6 GiB | $0.19 |
| ReCaVSR | 6.66 | 18.7 GiB | $0.17 |
| Kandinsky VSR 2.0 | 0.68 | 38.5 GiB | $1.63 |
| FlashVSR+ Turbo | 2.68 | 20.0 GiB | $0.42 |
| Real-ESRGAN x4plus | 0.90 | 6.8 GiB | $1.24 |
| Lanczos resize | 51.84 | 0.4 GiB | no GPU |

What the models kept and what they made up, on clips with a known original:

| Model | Text still right | Faces still the same person | Fine detail, against the original | Fine detail that is real |
| --- | --- | --- | --- | --- |
| SeedVR2 7B | 86% | 85% | 99% | 19% |
| RelayVSR | 56% | 69% | 83% | 20% |
| ReCaVSR | 42% | 59% | 86% | 16% |
| Kandinsky VSR 2.0 | 39% | 63% | 76% | 12% |
| FlashVSR+ Turbo | 63% | 62% | 119% | 14% |
| Real-ESRGAN x4plus | 49% | 49% | 86% | 16% |
| Lanczos resize | 47% | 55% | 12% | 15% |

Sharpness that jumps at a steady interval:

| Model | Clips with a clear beat | Interval | Average jump |
| --- | --- | --- | --- |
| SeedVR2 7B | 4 of 40 | 10 frames | 20% |
| RelayVSR | 24 of 40 | 15 frames | 24% |
| ReCaVSR | 3 of 40 | 24 frames | 12% |
| Kandinsky VSR 2.0 | 3 of 40 | 24 frames | 14% |
| FlashVSR+ Turbo | 3 of 40 | 24 frames | 23% |
| Real-ESRGAN x4plus | 1 of 40 | 24 frames | 6% |
| Lanczos resize | 0 of 40 | none |  |
