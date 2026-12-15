<div align="center">

# No-Crop Stabilizer

**Stabilise handheld and on-bike footage without cropping the frame.**

Gyro stabilisation removes the shake and rolling-shutter wobble. The borders it exposes
are rebuilt from real pixels in neighbouring frames, so you keep the full frame you shot.

![Python](https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white)
![Gyroflow](https://img.shields.io/badge/Gyroflow-1.6%2B-1f6feb)
![Output](https://img.shields.io/badge/output-4K%20ProRes%20422%20HQ%2010--bit-444)
![License](https://img.shields.io/badge/license-MIT-green)

<img src="docs/demo_bike.gif" width="100%" alt="On-bike shot: original vs stabilised, full frame">

</div>

---

## Why

Most stabilisers zoom in to hide the moving edges, usually by 10–40 %. That throws away
resolution and framing. Image-only stabilisers also can't fix rolling-shutter wobble,
because the wobble happens *inside* each frame.

This pipeline:

- uses the **gyro data recorded by the camera** to remove rotation shake and rolling-shutter wobble;
- uses a **constant 3 % zoom** at most, instead of a large crop;
- **fills the exposed borders with real pixels** borrowed from neighbouring frames;
- leaves only the small gaps that no frame ever saw to video inpainting.

| | Before | After |
|---|---|---|
| Pylons, handheld (frame-to-frame jitter score) | 15.8 | **1.8** |
| On-bike, helmet (frame-to-frame jitter score) | 21.2 | **10.7** |
| Frame size kept | 100 % | **97 %** (fixed 3 % zoom) |

*The scores come from `tools/shake_rank.py` on the clips shown here. The bike shot keeps
its intended forward motion and only loses the shake.*

<table>
<tr>
<td><img src="docs/demo_pylons.gif" alt="Handheld pylon shot, original vs stabilised"></td>
</tr>
<tr>
<td><img src="docs/demo_walk.gif" alt="Walking follow shot, original vs stabilised"></td>
</tr>
</table>

---

## How it works

```
camera original (gyro) ──┐
                         ├─► 1. Gyroflow ─► 2. analysis ─► 3. real-pixel fill ─► 4. inpaint leftovers ─► 5. preview / 4K final
graded clip (your edit) ─┘
```

1. **Gyro stabilisation (Gyroflow CLI).**
   - The project is built from the camera original. That gives it the gyro data, the lens
     profile and the rolling-shutter readout time.
   - The project is then pointed at your graded clip and trimmed to the range you use.
   - It renders at fov 1.0 (no zoom). Exposed borders are painted with a magenta key so
     later stages know exactly which pixels are missing.
   - The offset between the graded clip and the original is found automatically.
     `match_offset.py` uses structural matching that ignores the colour grade.
2. **Analysis.**
   - `prep.py` makes 960×540 proxies and per-frame border masks from the key.
   - `seg.py` makes person masks with the MediaPipe selfie segmenter.
   - `motion2.py` tracks background and subject motion separately.
   - `path.py` computes a residual L1-optimal camera path (Grundmann et al., 2011).
3. **Real-pixel border fill** (`render.py`). Every exposed border pixel is taken from a
   neighbouring frame (up to ±15 frames). On top of that:
   - Each edge gets its own homography, so near-ground parallax lines up.
   - A greedy source choice keeps seams to a minimum.
   - Exposure is matched for luma and chroma.
   - A brightness-aware consistency check rejects misaligned patches.
   - Low-frequency tone harmonisation stops borrowed sky or walls from showing as blocks.
   - People are never filled with borrowed background.
4. **Inpaint what is left** (`pp_strips.py`).
   - [ProPainter](https://github.com/sczhou/ProPainter) runs only on the edge strips that
     still have holes, in overlapping time chunks. That keeps 1080p detail and needs much
     less GPU memory than full frames.
   - The result is pasted back only inside the holes, then tone-, sharpness- and
     grain-matched to the real pixels around it.
   - `magclean.py` removes thin key-colour lines that can survive at hole edges.
5. **Output.**
   - A 1080p preview and an original-vs-stabilised side-by-side.
   - After you approve the preview, the **4K ProRes 422 HQ 10-bit** final is rendered
     straight from the gyro render. It stays in native `yuv422p10le` with a single
     Lanczos resample, and includes the original audio for the same span.

Every stage is skipped when its output already exists, so a crashed or interrupted shot
resumes where it stopped.

---

## Requirements

| What | Notes |
|---|---|
| Python 3.10+ | `pip install -r requirements.txt` |
| [FFmpeg](https://ffmpeg.org/) | `ffmpeg` and `ffprobe` on `PATH` |
| [Gyroflow](https://gyroflow.xyz/) 1.6+ | the CLI executable; set `GYROFLOW` if it is not on `PATH` |
| [ProPainter](https://github.com/sczhou/ProPainter) | only for leftover holes; NVIDIA GPU recommended (tested on an RTX 3090, 24 GB) |
| MediaPipe selfie segmenter | `selfie_segmenter.tflite`, see setup below |
| Camera originals **with gyro data** | tested with Sony A7 IV; any camera Gyroflow supports should work |

## Setup

```bash
git clone https://github.com/abdullahanxie/nocrop-stabilizer.git
cd nocrop-stabilizer
pip install -r requirements.txt

# person segmentation model
mkdir models
curl -L -o models/selfie_segmenter.tflite https://storage.googleapis.com/mediapipe-models/image_segmenter/selfie_segmenter/float16/latest/selfie_segmenter.tflite

# ProPainter (its own environment with PyTorch + CUDA is recommended)
git clone https://github.com/sczhou/ProPainter third_party/ProPainter
# follow ProPainter's install guide, then point PROPAINTER_PYTHON at that environment's python
```

### Configuration

All paths have defaults inside the repo. Override them with environment variables:

| Variable | Default | What |
|---|---|---|
| `GYROFLOW` | `gyroflow` | Gyroflow CLI executable |
| `PROPAINTER_DIR` | `third_party/ProPainter` | ProPainter checkout |
| `PROPAINTER_PYTHON` | current python | Python of the ProPainter environment |
| `STAB_WORK` | `work/` | per-shot working data (fast disk; the 4K ProRes gyro render alone is ~5 GB per minute) |
| `STAB_PREV` | `output/previews/` | 1080p previews and comparisons |
| `STAB_FINAL` | `output/final/` | 4K ProRes finals |
| `STAB_SEG_MODEL` | `models/selfie_segmenter.tflite` | segmentation model |
| `STAB_FONT` | system Arial / DejaVu | label font for the comparison video |
| `STAB_NP` | `4` | parallel 4K render processes (~4.3 GB RAM each) |

---

## Usage

### One shot

```bash
python tools/stab_shot.py NAME SOURCE.mov ORIGINAL.MP4 IN-OUT[,IN-OUT...] [--wb 1.0] [--final]
```

| Argument | Meaning |
|---|---|
| `NAME` | short name, used for the working folder and output files |
| `SOURCE.mov` | the clip to stabilise, e.g. your graded full-frame export |
| `ORIGINAL.MP4` | the camera original that contains the gyro data |
| `IN-OUT` | seconds of `SOURCE` you actually use, e.g. `2.7-9.4,12-36`; only that range (+1 s handles) is processed |
| `--wb` | background weight. `1.0` locks the background (bike, landscape, follow shots); `0.85` also calms face bob in selfie shots |
| `--final` | render the 4K finals of the used cuts after you have checked the preview |
| `--upto-prep`, `--upto-fill` | stop after analysis / after the real-pixel fill |

Example:

```bash
python tools/stab_shot.py bike_road footage/graded/bike_road.mov footage/camera/C0416.MP4 0-3.36
# check output/previews/bike_road_compare_original_vs_stabilized.mp4, then:
python tools/stab_shot.py bike_road footage/graded/bike_road.mov footage/camera/C0416.MP4 0-3.36 --final
```

### Many shots

Copy `shots.example.json`, list your shots, and run the CPU and GPU workers side by side.
The GPU worker picks up each shot as soon as its fill is done.

```bash
python tools/batch.py shots.json cpu        # terminal 1: gyro + analysis + real-pixel fill
python tools/batch.py shots.json gpu        # terminal 2: inpainting + previews
python tools/batch.py shots.json gpu --final            # 4K finals after review
python tools/batch.py shots.json cpu --only=bike_road   # just one shot
```

### Helper tools

| Tool | What it does |
|---|---|
| `tools/shake_rank.py VIDEO[@START-END] ...` | ranks clips by shake; use it to pick shots or compare before/after |
| `tools/geom_check.py CLIP ORIGINAL FRAME` | measures scale, rotation and shift between an export and its camera original, to spot pre-cropped exports |
| `tools/match_offset.py CLIP ORIGINAL` | finds where a graded clip starts inside the camera original |
| `tools/magclean.py SHOT ...` | cleans thin key-colour lines from filled 1080p frames (backs up changed frames) |

---

## Tips and limits

- **Use a full-frame export as `SOURCE`.** If the clip was already stabilised or cropped
  in the editor, the gyro no longer matches. `geom_check.py` shows the scale against the
  original.
- **Motion blur stays.** Blur recorded during hard jolts can't be removed by any stabiliser.
- **Areas no frame ever saw** (the very start of a shot, fast whip pans) come from
  inpainting and are softer than real detail.
- **ProPainter runs at 1080p.** Its fill is upscaled for 4K and used only inside the
  remaining holes, usually a few percent of the frame at the edges.
- **Smoothness.** The preset uses Gyroflow smoothness 0.7. Higher values remove more
  sway but expose larger borders to fill.

## Tuning

| Knob | Where | Default |
|---|---|---|
| Output zoom | `ZOOM` in `tools/stab_shot.py` | `1.03` (3 %) |
| Background / subject weight | `--wb` | `1.0` (`0.85` for selfies) |
| Residual correction bound | `path.py` argument 2 | `0.03` |
| Neighbour search range | `render.py --K` | `15` frames |
| Consistency threshold | `ERR_THR` and `thr` in `render.py` | `30` / ~`6` in shadows (10-bit code values) |
| Gyro smoothness | `smoothing_params` in `presets/nocrop_magenta.gyroflow` | `0.7` |

---

## Credits

- [Gyroflow](https://github.com/gyroflow/gyroflow): gyro stabilisation, lens profiles, rolling-shutter correction (GPL-3.0)
- [ProPainter](https://github.com/sczhou/ProPainter) (Zhou et al., ICCV 2023): video inpainting (NTU S-Lab License 1.0, **non-commercial**)
- [MediaPipe](https://github.com/google/mediapipe): selfie segmenter (Apache-2.0)
- M. Grundmann, V. Kwatra, I. Essa. *Auto-Directed Video Stabilization with Robust L1 Optimal Camera Paths.* CVPR 2011.

These tools are called as separate programs and are not bundled here. Their own licences
apply. ProPainter's licence does not allow commercial use, so check it before using
this pipeline for paid work.

## License

The code in this repository is released under the [MIT License](LICENSE).
The demo footage in `docs/` is © abdullahanxie. Please don't reuse it.
