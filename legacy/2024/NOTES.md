# About the 2024 numbers

These files are kept as they were. The numbers in this folder's README should not be used to choose a model, for four reasons found when the benchmark was rebuilt in December 2026:

1. **SSIM measured the wrong thing.** Results were compared with the input after a plain resize (`cv2.resize`), not with a sharp original. The best possible score went to a model that did nothing more than resize, and real added detail lowered it.
2. **Models saw different clips.** Averages come from different sets of videos, and some models are missing clips that others have.
3. **Memory use can't be traced.** Neither the scripts nor the saved result files record it.
4. **There was no baseline and no measure of flicker.** Every model worked frame by frame, where flicker is the main weakness.

The timings are real, but include different clips and lengths. Some clips were excerpts of commercial anime. They are no longer in the current files, but are still in the repository's Git history.
