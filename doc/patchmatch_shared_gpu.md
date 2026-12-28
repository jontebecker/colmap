# Faster PatchMatch on one GPU: what this branch contains

This branch of the fork makes `patch_match_stereo` faster on a single NVIDIA GPU. It was made for one purpose, depth maps of house roofs from drone photos on a laptop, and is **not** an official COLMAP version. It starts from COLMAP `64ab1902` and stacks these changes:

| Change | Commits | Written by |
| --- | --- | --- |
| Source costs in parallel, repeated draws only once | `10852c72`, `126b6490`, `9398fcd3` | [fringehush-gif](https://github.com/fringehush-gif), from the open pull requests [5147](https://github.com/colmap/colmap/pull/5147) and [5221](https://github.com/colmap/colmap/pull/5221) |
| Flat work list for these costs, also for `window_step 2` | `be1f3ca2` | Google Antigravity (agy), measured and checked by Claude Code |
| Several workers share one GPU | `ad1439f0`, `cbd7b92c` | Claude Code |
| Review of the memory pool, blocks kept between images, tiled rotation, faster reading and first cost | `b82c8253`, `98491f7b`, `f5d87e5c`, `3b9fd524` | Google Antigravity (agy) |
| Fixes: idle memory counted, raw bytes in shared memory, cached images kept alive while copied | `bb90b598`, `061feda9`, `ffece484` | Claude Code |

The owner of the fork directed the work and looked at the point clouds. The code, except for the first row, was written by the two AI agents named above. No COLMAP maintainer has reviewed it.

**What holds:** with the same settings and the same compiler, all depth and normal maps were byte-identical to COLMAP `64ab1902` in every comparison listed below. **What was not tested** is listed under "What was tested, and what was not".

The rest of this page is about the workers that share a GPU.

# Several PatchMatch workers on one GPU

`patch_match_stereo` can run several workers on one GPU (`--PatchMatchStereo.gpu_index 0,0,0,0`). So far this gave correct results but no speedup, because the workers took turns. This page explains why, what the change does, and what was measured on which hardware.

**In short:** with the change, the workers really run at the same time. The depth and normal maps stay byte-identical.

| GPU, 23 images at 1000 px, full window | COLMAP `main`, 1 worker | `main` with the change, 8 workers | with the cooperative kernel of this branch, 8 workers |
| --- | --- | --- | --- |
| NVIDIA L4 | 391.9 s | 112.3 s (3.5×) | 24.9 and 26.5 s (15×) |
| NVIDIA A100 80 GB | 369.1 s | 89.0 s (4.1×) | 19.0 s (19×) |

## Why the workers took turns

A sweep with four workers took four times as long as with one, on every GPU we tried. These were the suspects, tested with four workers on an L4 (23 images at 300 px, both passes):

| Change | Total | One sweep |
| --- | --- | --- |
| one worker, for comparison | 9.8 s | 8.7 ms |
| four workers, nothing changed | 10.8 s | 35.8 ms |
| timer and synchronization on the worker's own stream | 9.7 s | 33.0 ms |
| the same, and 32 hardware queues | 10.2 s | 33.0 ms |
| the same, and local memory of the kernels kept | 9.9 s | 33.3 ms |
| the same, and a fixed stack size | 9.9 s | 33.6 ms |
| device memory kept, timer unchanged | 9.6 s | 25.5 ms |
| **device memory kept, and timer on the worker's own stream** | **3.5 s** | **10.4 ms** |

The GPU itself was not the limit: in a small test program, four kernels on four streams of one process ran at the same time on the L4 and on the RTX 4060, also with textures, shared memory and local memory.

So there are two brakes, and either one alone is enough to serialize the workers:

1. **Freeing memory after every sweep.** `PatchMatchCuda::Rotate()` allocates about ten new arrays and a texture and frees the old ones. `cudaFree` waits for the work of all threads that use the device.
2. **A shared stream.** The kernels are compiled with one default stream per host thread, but `util/cudacc.cc` is not. Its timer and its synchronization use the default stream that all threads share, which waits for the other streams.

## What the change does

- **Each worker keeps its device memory** until its image is done and reuses it (`mvs/gpu_memory.h`). One block serves both orientations of a map, so a worker needs hardly more memory than before.
- The reference image has one texture per rotation instead of a new one after every sweep.
- `util/cudacc.cc` uses the default stream of the calling thread.

Memory is shared out according to what is free, so that more workers do not end in an error:

- Before an image starts, the worker works out how much memory it needs, and **waits until it fits** next to the images of the other workers.
- **Between two images no worker owns memory.** The blocks of a finished image stay allocated as one set that belongs to the device, and the next image takes the set over, whichever worker computes it. Idle sets count as used memory. If an image only fits without them, the oldest are freed first.
- An image that is alone on the device always starts. If it does not fit together with the kept memory, nothing is kept, and it needs no more than before.
- If the device is out of memory anyway, the unused blocks of the worker and the idle sets are returned and the allocation is tried once more.

Why this matters: an early version without these rules ran out of memory on the L4 (four workers, 2000 px). On the laptop under WSL the driver moved the overflow into main memory instead, and four workers took 950 s. With the rules the same run takes 289 s.

## Measurements

Seconds for both passes (photometric and geometric), including reading and writing. "Before" is one worker of the previous commit. Every run was compared byte for byte with "before" on the same GPU, and all maps were identical. Most runs were made once; repeated runs differed by up to 8 %.

With `ad1439f0`:

| GPU, images | Size, `window_step` | Before | 1 worker | 2 | 3 | 4 | 8 | 16 | 32 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| RTX 4060 Laptop, 53 own images | 300 px, 1 | 34.5 | 28.8 | 18.5 | - | **14.7** | - | - | - |
| RTX 4060 Laptop, 53 own images | 2000 px, 2 | 426.1 | - | **297.7** | 298.8 | 288.7 | - | - | - |
| A100 40 GB, facade, 76 images | 1000 px, 1 | 205.1 | 201.1 | - | - | **97.1** | 93.0 | 92.8 | 83.1 |
| A100 40 GB, facade, 76 images | 2000 px, 1 | 535.9 | - | - | - | **328.0** | 314.9 | 318.2 | - |

With an earlier version (same idea, but separate memory for the two orientations and no waiting):

| GPU, images | Size, `window_step` | Before | 1 worker | 2 | 4 | 8 | 16 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| L4, terrace | 300 px, 1 | 9.8 | 9.0 | 5.4 | **3.5** | - | - |
| L4, terrace | 1000 px, 1 | 44.5 | 41.7 | 29.7 | **25.6, 27.6** | 24.9, 26.5 | - |
| L4, terrace | 2000 px, 1 | 152.0 | - | 110.9 | **101.8** | 102.4 | - |
| L4, terrace | 2000 px, 2 | 104.2 | - | - | **60.8** | - | - |
| A100 80 GB, terrace | 300 px, 1 | 13.7 | - | - | 4.8 | **3.4** | 3.1 |
| A100 80 GB, terrace | 1000 px, 1 | 50.6 | 49.2 | 31.6 | 23.0 | **19.0** | 18.3 |
| A100 80 GB, terrace | 2000 px, 1 | 128.8 | - | 90.0 | **69.5** | 66.8 | - |
| A100 80 GB, terrace | 2000 px, 2 | 91.9 | - | - | **40.9** | 38.8 | - |

### Later versions

The rows above are from earlier versions. These are from the whole branch, with idle memory that belongs to the device, pre-rotated reference images, a tiled rotation and a parallel initial cost. RTX 4060 Laptop, the 53 own images, `window_step 2`, seconds and highest GPU memory in use:

| System, size | COLMAP `main`, 1 worker | 1 worker | 2 | 4 |
| --- | --- | --- | --- | --- |
| Windows 11, 1000 px | 404.8 | 85.6 | - | **65.9 and 65.6** (2354 MB) |
| Windows 11, 2000 px | 943.1 | - | 270.6 (4057 MB) | **259.5** (6361 MB) |
| WSL2, 2000 px | - | - | - | **264.1 and 262.4** (6395 MB) |

On Windows all 212 maps are byte-identical to those of `main` (`64ab1902`), built with the same tools (MSVC 14.44, CUDA 13.5). Builds with different CUDA versions do not give identical bytes: between CUDA 13.5 on Windows and 12.0 under WSL2, the final depths at 300 px differ by 0.03 % in the median, and 97.8 % of them by less than 1 %.

### Conclusions

- **How many workers?** Two to four on the laptop and the L4, four to eight on the A100. More gain little: with the 76 images on the A100, 32 workers were 14 % faster than four at 1000 px, but used 14.3 instead of 2.2 GB of GPU memory. At 2000 px, 16 workers were no faster than eight and used 25.6 GB. The smaller the images, the less of the GPU one image fills and the more the change helps.
- **Energy:** on the A100 80 GB at 1000 px, one image took 1483 J with `main`, 270 J with one worker of this branch, 154 J with eight and 173 J with sixteen. On the A100 40 GB at 2000 px it was 1073 J before and 841 J with four workers (mean power reported by `nvidia-smi` times run time).
- **Tried without gain:** at least six instead of four blocks per processor (`__launch_bounds__` of the cooperative kernel). On the A100 40 GB this took 271 instead of 201 s with one worker and 103 instead of 93 s with sixteen, on the laptop 15.9 instead of 15.0 s with four workers at 300 px.

## Alternative: several processes with MPS

Starting COLMAP several times under NVIDIA's Multi-Process Service also works, if the images are split between the processes. On the L4, four processes took 4.5 instead of 10.3 s at 300 px and 26.4 instead of 44.2 s at 1000 px. Keeping the memory was faster at 300 px and about the same at 1000 px, needs no extra service, and also works where MPS is not available.
MPS does not help several workers within one process.

## What was tested, and what was not

| | RTX 4060 Laptop | RTX 4060 Laptop | L4 | A100 40 GB | A100 80 GB |
| --- | --- | --- | --- | --- | --- |
| Architecture | Ada, `sm_89` | Ada, `sm_89` | Ada, `sm_89` | Ampere, `sm_80` | Ampere, `sm_80` |
| Memory | 8 GB | 8 GB | 24 GB | 40 GB | 80 GB |
| System | Windows 11 | Ubuntu 24.04 under WSL2 | Ubuntu 24.04, Google Colab | Ubuntu 24.04, Google Colab | Ubuntu 24.04, Google Colab |
| CUDA, driver | 13.5, 610.91 | 12.0, 610.91 | 13.0, 580.82.07 | 13.0, 580.82.07 | 13.0, 580.82.07 |
| CPU cores | 16 threads | 16 threads | 12 | 12 | 12 |
| Version of the change | whole branch | whole branch, and `ad1439f0` | before `ad1439f0` | `ad1439f0` | before `ad1439f0` |

The commits after `ad1439f0` have **not** run on the L4 or the A100.

Data:

- Unit tests `gpu_memory_test`, `gpu_mat_test`, `workspace_test` and `endian_test` pass on Windows. The first two need a GPU.
- A crash was found and fixed on the way: with an image cache of 1 MB, four workers crashed in 4 of 4 runs of `3b9fd524`, and in none of 3 runs since `ffece484`. COLMAP `main` does not have this bug.
- **terrace** (23 images) and **facade** (76 images) from the [ETH3D benchmark](https://www.eth3d.net/datasets), the undistorted DSLR images, public, scaled down with `image_undistorter --max_image_size`.
- **Own images:** 53 drone photos of a house, 4:3. They show private property and are not published, so the laptop rows cannot be reproduced exactly.
- All runs used `__auto__, 20` source images and the default options apart from the size, `window_step`, `cache_size` and `gpu_index`.

Not tested:

- AMD GPUs (HIP): not even compiled. One known compile error was fixed without a HIP compiler at hand.
- Blackwell, Hopper, Turing and older NVIDIA GPUs with this change.
- Several GPUs in one computer.
- Accuracy and completeness against the ETH3D laser scans. Only equality with `main` was checked.
- `window_radius` other than 5 and 10. Radius 10 was only run, not compared with `main`.
- Other programs that take a lot of GPU memory while COLMAP is running.

Three numbers are fixed and were not tuned: 90 % of the free memory is shared out, a block is only reused for a request of exactly its size, and rows start at multiples of 512 bytes.

## Reproduce

```
colmap patch_match_stereo --workspace_path dense \
    --PatchMatchStereo.gpu_index 0,0,0,0 \
    --PatchMatchStereo.geom_consistency true
```

Compare `dense/stereo/depth_maps` and `dense/stereo/normal_maps` with a run that uses `--PatchMatchStereo.gpu_index 0`.

## Earlier reports

- [Issue 379](https://github.com/colmap/colmap/issues/379) (2018): several workers per GPU.
- [Issue 2536](https://github.com/colmap/colmap/issues/2536): an A100 used only 25 to 30 % of its power.
- [Pull request 5201](https://github.com/colmap/colmap/pull/5201): workers on the same GPU no longer overwrite each other's camera. Without it, several workers give wrong results.

The code and the measurements were made with Claude Code and Google Antigravity (agy), see the table at the top.
