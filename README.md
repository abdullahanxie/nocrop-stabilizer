# No-crop video stabilisation pipeline

Stabilises handheld / on-bike shots from the Skardu edit (Premiere project
`C:\Users\raresense\Downloads\edit.prproj`) while keeping the full frame. It
removes shake and rolling-shutter wobble and fills the exposed borders instead of
zooming in.

Everything runs locally on this PC: Gyroflow, ProPainter on the RTX 3090,
MediaPipe and OpenCV. Nothing is uploaded.

## Folders

| Path | What |
|---|---|
| `D:\stab_work\tools\` | All pipeline code (described below). |
| `D:\stab_work\presets\nocrop_magenta.gyroflow` | Gyroflow preset: no zoom (fov 1.0), magenta key background. |
| `D:\stab_work\<SHOT>\` | Per-shot working folder: `seg.mov`, analysis `.npy`, `fill1080\`, `pipeline.log`. |
| `D:\stabilized\previews\` | 1080p previews and original-vs-stabilised side-by-sides. |
| `D:\stabilized\final\` | Final 4K ProRes 422 HQ 10-bit files (`<source name>_STAB.mov`), made after approval. |
| `C:\Users\raresense\stab_tools\` | ProPainter repo and its Python venv (PyTorch + CUDA). |
| `C:\Users\raresense\Desktop\stabilize_C0435\rigid_v2\tools\Gyroflow\Gyroflow.exe` | Gyroflow 1.6.3, CLI used by the pipeline. |
| Camera originals with gyro data | `F:\abdullah data\skardu\SKARDU\CLIP\Cxxxx.MP4` and `F:\abdullah data\skardu\data\CLIP\` (C0491–C0496). |

F: is read-only for the tools, so camera originals are copied to the shot folder
while Gyroflow reads them, then deleted.

## How one shot is processed (`tools/stab_shot.py`)

```
stab_shot.py NAME SOURCE.mov ORIGINAL.MP4 IN-OUT[,IN-OUT...] [--final] [--upto-prep] [--upto-fill]
```

Each stage is skipped if its output already exists, so a shot can be re-run after
a crash or after deleting one stage's output.

1. **Range.** Only the part the timeline uses, plus 1 s of handle on each side, is
   processed. Cut times come from the Premiere project.
2. **Offset check** (`match_offset.py`). Finds where the graded ProRes clip starts
   inside the camera original, using structural Laplacian matching that ignores
   the colour grade. If the offset isn't 0, both gyro-offset signs are test-rendered
   and the steadier one is kept.
3. **Gyro stabilisation** (Gyroflow CLI).
   - Gyroflow first builds a project from the Sony original, so it gets the gyro
     data, the official Sony lens profile (per-clip focal length) and the
     rolling-shutter readout time (about 26.7 ms on the A7 IV).
   - The project is then pointed at the graded ProRes clip, trimmed to the range,
     with fov 1.0 (no zoom). Exposed borders are filled with a magenta key
     (Y 942 / U 962 / V 962 in 10-bit).
   - This step removes camera rotation shake **and rolling-shutter wobble**.
   - Output: `seg.mov`, 4K ProRes HQ.
4. **Analysis.**
   - `prep.py`: 960x540 proxies plus per-frame border validity, from the key.
   - `seg.py`: person masks, using the MediaPipe selfie segmenter.
   - `motion2.py`: background and subject motion tracked separately (borders excluded).
   - `path.py`: residual L1-optimal camera path (Grundmann et al. 2011, the YouTube
     stabiliser). The correction is limited to 3%. Weighting is 100% background
     (the locked gimbal look) for bike, landscape and follow shots, and 70%
     background / 30% subject for selfie shots (`SELFIE` in `batch.py`, `--wb`),
     which calms face bob. A constant **3% zoom** hides most gyro borders.
5. **Real-pixel border fill, 1080p** (`render.py --bgonly --keyed --holes_out`, 6
   processes).
   - Exposed border pixels are copied from neighbouring frames (up to ±15).
   - Each edge is aligned with a homography fitted to features near that edge, so
     near-ground parallax is handled.
   - Greedy source choice: the neighbour that covers the most of the gap is used
     first, so there are few seams.
   - Exposure is matched (luma gain, chroma offset).
   - **Consistency check:** borrowed pixels must match the real image next to the
     gap. The threshold is brightness-aware (strict in shadows), so misaligned
     dark patches are rejected.
   - **Smooth tone harmonisation:** the low-frequency difference between each borrowed
     piece and what's next to it (real image, or pieces filled earlier) is carried into
     the piece, so borrowed sky and walls don't show as lighter or darker blocks.
   - Seams between pieces from different frames are softened.
   - The person zone (extrapolated past the edge) never gets borrowed background.
   - Whatever is still missing is written as hole masks.
6. **AI border fill** (`pp_strips.py`, ProPainter, ICCV 2023).
   - Runs only on the edge strips that contain holes, sized per ~3 s chunk. That
     uses much less GPU memory than full frames and keeps 1080p detail.
   - Chunks cross-fade, and results are pasted back only inside the hole masks.
   - The AI fill is tone-matched to the real pixels around each hole (it compares the
     low-passed real pixels just outside with the AI pixels just inside).
7. **Preview.** `D:\stabilized\previews\<SHOT>_stabilized_preview_1080p.mp4` and
   `<SHOT>_compare_original_vs_stabilized.mp4`.
8. **Final** (`--final`, after approval).
   - `render.py --w 3840` redoes the warp and the real-pixel fill at full 4K
     directly from `seg.mov`, in native yuv422p10le with no colour conversion,
     using a single Lanczos resample.
   - Remaining holes take the ProPainter 1080p result, upscaled and converted to
     BT.709 10-bit.
   - The deliverable is **full source length**: original frames outside the
     processed range and stabilised frames inside it, with the original audio
     copied. In Premiere: right-click the clip → **Replace Footage**, and the
     cuts stay in place.

## Batch run (`tools/batch.py`)

```
python -I D:\stab_work\tools\batch.py cpu    # gyro + analysis + real-pixel fill, shot after shot
python -I D:\stab_work\tools\batch.py gpu    # ProPainter + preview, as each shot's fill finishes
```

The shot list (source file, camera original, timeline cuts) is in `SHOTS` inside
`batch.py`. `tools/refill.py` redoes real-pixel fills ahead of the GPU queue
after a fill-code change. `tools/rerun.py` waits for both workers to finish, then redoes a list
of shots from their fill stage onward (`REDO`). Use it after changing the fill
code. Logs: `D:\stab_work\batch_cpu.log`, `batch_gpu.log`, and each shot's
`pipeline.log`.

## Source-file notes (important)

- The timeline copies of **C0416, C0415 and C0471** (`D:\RE\...`) were already
  stabilised with a crop zoom (1.17x / 1.37x / 1.27x). The pipeline uses the
  uncropped `F:\New folder\` versions instead. Their grade can differ slightly
  from the D:\RE exports.
- C0422, C0423 and C0445 use the `D:\RE` copies, which are verified full frame
  (scale 1.000 against the camera original).
- `tools/geom_check.py CLIP ORIGINAL FRAME` measures scale, rotation and shift
  between a clip and its camera original. Use it to spot pre-cropped exports.

## Known limits

- Motion blur already recorded during jolts stays.
- Areas no frame ever saw (start or end of a shot, fast whips) are invented by
  ProPainter and are softer than real detail.
- ProPainter can't run at 4K on 24 GB, so its fill is made at 1080p and upscaled.
  It's used only inside the remaining holes.

## Tuning knobs

| Knob | Where | Default |
|---|---|---|
| Output zoom | `ZOOM` in `stab_shot.py` | 1.03 (3%) |
| Background / subject weight | `stab_shot.py --wb` | 1.0, or 0.7 for selfie shots |
| Residual correction bound | `path.py` arg 2 | 0.03 |
| Neighbour search range | `render.py --K` | 15 frames |
| Consistency threshold | `ERR_THR` and the brightness-aware `thr` in `render.py` | 30 / shadows ~6 (10-bit code values) |
| Gyro smoothness | `smoothing_params` in the preset | 0.5 |
