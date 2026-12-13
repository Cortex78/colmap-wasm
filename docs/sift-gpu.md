# SIFT on WebGPU (SiftGPU)

`extractFeatures(images, { sift: "gpu" })` runs SiftGPU, the extractor behind `colmap feature_extractor --FeatureExtraction.use_gpu 1` and so PERF-GS's default on a CUDA machine, as WGSL compute shaders (`src/sift-gpu.ts`, in a worker: `src/sift-gpu-worker.ts`). It is a port of SiftGPU's CUDA path (`ProgramCU.cu`, `PyramidCU.cpp`, as COLMAP 4.2.1 ships SiftGPU) with the arguments COLMAP passes: `-fo -1 -d 3 -t 0.00667 -e 10 -tc2 8192 -mo 2 -maxd 6400`.

## Steps

| Stage | SiftGPU (CUDA) | Here |
|---|---|---|
| Input | COLMAP's grey image (`Bitmap::CloneAsGrey`: .2126 R + .7152 G + .0722 B + .5, truncated), bytes / 255, the width truncated to a multiple of 4 (`TruncateWidthCU`) | the same, on the photo decoded and reduced as for the CPU path (`src/feature-image.ts`) |
| Octave -1 | `UpsampleKernel<1>`: columns and rows linearly interpolated; fetches past the data read 0 | the same, flat indices |
| Later octaves | `DownsampleKernel`: every second pixel of the previous octave's level 3, columns clamped | the same |
| Storage | each octave at its width rounded up to 4 | the same |
| Gaussian levels | six per octave, separable filters (`CreateFilterKernel`: half width ceil(4σ − 0.5), 5 to 33 taps, normalised), clamped at the row ends and the first and last rows | the same, one output pixel per thread |
| Differences, gradients | five differences; gradients of levels 1 to 3 (half the central-difference norm, `atan2`) | the same |
| Extrema | differences 2 to 4: \|v\| > 0.8 t, the same-row test, the edge test with (e + 1)² / e, one Newton step in x, y and scale (pivoted elimination), offsets below 1 and the interpolated value above t | the same tests in the same order (ties included), appended to a list |
| Feature list | per level by a histogram pyramid, in row order | per level sorted by row, then column |
| Feature cap | `-tc2`: octaves from the coarsest, levels from the highest, until the count passes 8,192 | the same |
| Orientation | 36 bins over a 3σ window weighted by a 1.5σ Gaussian, six [1 1 1] / 3 smoothings, peaks above 0.8 of the highest, two at most, each kept as a 16-bit fraction of a turn | the same |
| Several orientations | one feature each (`ReshapeFeatureListCPU`), a second only if it differs from the first | the same |
| Descriptor | 4 × 4 cells of 3σ, 8 bins, bilinear in position and orientation, Gaussian of two cells; L2 normalised, clipped at 0.2, normalised | the same, one thread per cell |
| Output | `DownloadKeypoints`: x' = 2^o (x − 0.5) + 0.5, scale 2^o σ, orientation mirrored; COLMAP: L1-root normalised, × 512, rounded, at most 255 | the same |

The features come in SiftGPU's order: octaves from the finest, levels ascending, keypoints in row order, the two orientations of a keypoint adjacent. Keypoint rows are COLMAP's `FeatureKeypoint(x, y, scale, orientation)` affine form, so the rest of the pipeline (matching on the GPU, verification, mappers) takes them as it takes the CPU path's.

## Gate: Truck, 251 photos, against the native GPU runs

Native features from `database_after_features.db` of the two GPU runs of the PERF-GS reference job on the workstation (COLMAP 4.2.1 with CUDA, NVIDIA Ada Lovelace), `tests/sift_gpu.js` on the port mirror. A native keypoint counts as found here when one of ours lies within 1 px, with its scale within 10 % and its orientation within 10°.

| | Features | At the image origin | Native keypoints found here | Descriptor distance of those (uint8, median per image) |
|---|---|---|---|---|
| Here (Chrome, WebGPU) | 1,152,277 | 0 | | |
| Native GPU run 1 | 1,100,941 | 155,015 | 929,065 of 945,926 (98.2 %) | 0 in all 251 images |
| Native GPU run 2 | 1,129,995 | 112,244 | 1,008,873 of 1,017,751 (99.1 %) | 0 in all 251 images |
| Run 1 found in run 2 | | | 837,016 of 945,926 (88.5 %) | 0 |

Where native SiftGPU writes a feature, this port finds it, with the same descriptor to the byte. Native SiftGPU on that machine also leaves 10 to 14 % of its features at the image origin (x = y = 0.5 or 0.74, the same values repeated: list entries that were never written), a different set in each run; image 136 of run 1 has 7,447 of its 7,642 features there. Those features are missing from the native runs and present here, which is why the two native GPU runs agree with this port better than with each other. The CPU path (`sift: "cpu"`) remains identical to native's CPU run.

## Timing

Truck, 251 photos of 979 × 546, Chrome on the workstation, two workers: 10.5 s for SIFT alone (42 ms a photo; one photo 88 ms when the GPU is warm), 8.7 s inside the full reconstruction, against 20.9 s for COLMAP's CPU SIFT in its wasm workers. With GLOMAP after it: 251 posed, rotation 0.087° median and 0.17° max, centres 0.11 % and 0.45 %, 56,248 points, 25.76 dB held out (25.77 dB from CPU SIFT).
