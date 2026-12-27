| Model | Type | Quality (lower is better) | Flicker | Frames per second | Peak memory | Cost per minute |
| --- | --- | --- | --- | --- | --- | --- |
| SeedVR2 3B (Q8) | video diffusion | 0.47 | 1.69x (high) | 0.16 | 20.5 GiB | $3.80 |
| SeedVR2 3B | video diffusion | 0.47 | 1.69x (high) | 0.16 | 20.5 GiB | $3.86 |
| SeedVR2 7B (Q4) | video diffusion | 0.49 | 1.61x (high) | 0.14 | 20.5 GiB | $4.28 |
| RelayVSR | video diffusion | 0.54 | 1.17x | 8.20 | 13.5 GiB | $0.07 |
| ReCaVSR (int8) | video diffusion | 0.55 | 1.73x (high) | 3.94 | 11.2 GiB | $0.16 |
| ReCaVSR | video diffusion | 0.55 | 1.74x (high) | 3.66 | 15.0 GiB | $0.17 |
| FlashVSR+ Turbo | video diffusion | 0.57 | 1.95x (high) | 1.47 | 10.9 GiB | $0.42 |
| Kandinsky VSR 2.0 (Q8) | video diffusion | 0.67 | 1.35x (high) | 0.33 | 14.9 GiB | $1.87 |
| 4xNomosWebPhoto RealPLKSR | frame by frame | 0.68 | 1.74x (high) | 1.55 | 0.9 GiB | $0.40 |
| Real-ESRGAN x4plus | frame by frame | 0.70 | 1.61x (high) | 1.16 | 1.9 GiB | $0.53 |
| Lanczos resize | no AI | 1.00 | 1.02x | 82.46 | 0.2 GiB | no GPU |
| 4xLSDIRCompactR3 | frame by frame | 1.12 | 1.83x (high) | 32.29 | 0.3 GiB | $0.02 |

What the models kept and what they made up, on clips with a known original:

| Model | Text still right | Faces still the same person | Fine detail, against the original | Fine detail that is real |
| --- | --- | --- | --- | --- |
| SeedVR2 3B (Q8) | 61% | 100% | 86% | 15% |
| SeedVR2 3B | 61% | 100% | 86% | 15% |
| SeedVR2 7B (Q4) | 60% | 100% | 102% | 11% |
| RelayVSR | 50% | 100% | 93% | 20% |
| ReCaVSR (int8) | 45% | 100% | 126% | 14% |
| ReCaVSR | 45% | 100% | 128% | 14% |
| FlashVSR+ Turbo | 53% | 100% | 155% | 13% |
| Kandinsky VSR 2.0 (Q8) | 45% | 100% | 155% | 8% |
| 4xNomosWebPhoto RealPLKSR | 47% | 100% | 156% | 14% |
| Real-ESRGAN x4plus | 43% | 100% | 123% | 15% |
| Lanczos resize | 40% | 100% | 24% | 22% |
| 4xLSDIRCompactR3 | 35% | 100% | 299% | 6% |
