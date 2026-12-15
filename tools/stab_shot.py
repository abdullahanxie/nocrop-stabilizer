"""No-crop stabilisation of one shot.

Stages (each skipped when its output exists):
  gyro    Gyroflow with the Sony original's gyro + lens + rolling-shutter data, fov 1.0, magenta key borders
  seg     cut the used range (+1 s handles) out of the gyro render, stream copy
  prep    proxies + border validity, person masks, motion, residual L1 path
  fill    1080p: real pixels from neighbouring frames, remaining holes -> ProPainter
  preview 1080p stabilised preview + side-by-side vs original
  final   (only with --final) 4K ProRes HQ 10-bit, exact used cuts

usage: stab_shot.py NAME SOURCE.mov ORIGINAL.MP4 IN-OUT[,IN-OUT...] [--wb 1.0] [--final] [--upto-prep] [--upto-fill]

  NAME          short name for the shot (working folder name)
  SOURCE.mov    the clip to stabilise (e.g. your graded ProRes export, full frame)
  ORIGINAL.MP4  the camera original with embedded gyro data (Sony, GoPro, DJI, Insta360 ...)
  IN-OUT        the seconds of SOURCE you actually use, e.g. 2.7-9.4,12-36
"""
import json, math, os, shutil, subprocess, sys, time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config

if len(sys.argv) < 5 or sys.argv[1] in ("-h", "--help"):
    print(__doc__); sys.exit(0)

NAME, SRC, MP4, RANGES = sys.argv[1:5]
FINAL = "--final" in sys.argv
ZOOM = 1.03          # constant 3% zoom: hides most gyro borders, leaves little to fill
WB = float(sys.argv[sys.argv.index("--wb") + 1]) if "--wb" in sys.argv else 1.0   # background weight: 1.0 = lock background, 0.7 for selfies
WORK = config.WORK                       # per-shot working data (can be another drive)
W = f"{WORK}/{NAME}"
T = config.TOOLS
PREV_DIR = config.PREV_DIR
FINAL_DIR = config.FINAL_DIR
GYRO = config.GYROFLOW
PPY = config.PROPAINTER_PYTHON
PY = sys.executable
FONT = config.ffmpeg_font()
os.makedirs(W, exist_ok=True); os.makedirs(PREV_DIR, exist_ok=True)
LOG = open(f"{W}/pipeline.log", "a", encoding="utf-8")


def log(msg):
    line = f"{time.strftime('%H:%M:%S')} [{NAME}] {msg}"
    print(line, flush=True); LOG.write(line + "\n"); LOG.flush()


def run(cmd, **kw):
    log("$ " + " ".join(str(c) for c in cmd)[:400])
    r = subprocess.run([str(c) for c in cmd], capture_output=True, text=True, **kw)
    if r.stdout: LOG.write(r.stdout[-4000:])
    if r.stderr: LOG.write(r.stderr[-4000:])
    if r.returncode:
        log(f"FAILED ({r.returncode}): {(r.stderr or r.stdout)[-800:]}")
        sys.exit(1)
    return r.stdout


def probe(path):
    o = json.loads(run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_packets", "-show_entries",
                        "stream=r_frame_rate,nb_read_packets", "-of", "json", path]))["streams"][0]
    n, d = o["r_frame_rate"].split("/")
    return float(n) / float(d), int(o["nb_read_packets"])


fps, nframes = probe(SRC)
cuts = [tuple(float(x) for x in r.split("-")) for r in RANGES.split(",")]
a0 = max(0, math.floor(min(c[0] for c in cuts) * fps) - round(fps))
a1 = min(nframes, math.ceil(max(c[1] for c in cuts) * fps) + round(fps))
NSEG = a1 - a0
log(f"source {SRC}: {nframes} frames @ {fps}; stabilising frames {a0}-{a1 - 1} ({NSEG} frames, cuts {cuts})")

# ---------------- gyro ----------------
import numpy as np, cv2


def tiny(path, start, n):
    o = subprocess.run(["ffmpeg", "-v", "error", "-ss", f"{start / fps:.6f}", "-i", path, "-frames:v", str(n), "-vf",
                        "scale=320:180:flags=area,format=gray", "-f", "rawvideo", "-"], capture_output=True).stdout
    return np.frombuffer(o, np.uint8).reshape(-1, 180, 320)


def jitter(frames, valid_key=True):
    d = []
    for i in range(1, len(frames)):
        m = None
        p0 = cv2.goodFeaturesToTrack(frames[i - 1], 300, 0.01, 6)
        if p0 is None: continue
        p1, st, _ = cv2.calcOpticalFlowPyrLK(frames[i - 1], frames[i], p0, None)
        ok = st.ravel() == 1
        if ok.sum() < 20: continue
        A, _ = cv2.estimateAffinePartial2D(p0[ok], p1[ok], method=cv2.RANSAC)
        if A is not None: d.append([A[0, 2], A[1, 2]])
    d = np.array(d)
    return float(np.abs(np.diff(d, axis=0)).mean()) if len(d) > 2 else 1e9


seg = f"{W}/seg.mov"
if not os.path.exists(seg):
    mp4 = f"{W}/{os.path.basename(MP4)}"
    shutil.copy(MP4, mp4)  # Gyroflow writes its project beside the input; the originals' folder may be read-only
    off = run([PY, "-I", f"{T}/match_offset.py", SRC, mp4]).strip()
    log("offset check: " + off)
    kv = dict(x.split("=") for x in off.split())
    offset_frames = int(kv["offset_frames"])
    if float(kv["score_head"]) < 0.3:
        log("WARNING weak structural match with the camera original (heavy grade or different framing?) - check geometry")
    run([GYRO, mp4, "--preset", config.PRESET, "--export-project", "2", "-f"])
    proj = json.load(open(mp4.rsplit(".", 1)[0] + ".gyroflow", encoding="utf-8"))
    vi = proj["video_info"]
    log(f"gyro project: lens {proj['calibration_data'].get('lens_model')} readout {proj['stabilization'].get('frame_readout_time')} ms, original {vi['num_frames']} frames")
    url = "file:///" + SRC.replace("\\", "/").replace(" ", "%20")
    proj["videofile"] = url
    proj["trim_ranges_ms"] = [[a0 / fps * 1000.0, a1 / fps * 1000.0]]
    proj.setdefault("output", {}).update({
        "codec": "ProRes", "codec_options": "ProRes 422 HQ", "pixel_format": "YUV422P10LE", "audio": True,
        "audio_codec": "Copy", "interpolation": "Lanczos4", "output_folder": W + "/", "output_filename": "seg.mov",
        "output_width": 3840, "output_height": 2160, "input_url": url, "input_filename": os.path.basename(SRC),
        "export_trims_separately": False})

    def render_with(offset_ms, out_name, width=3840, trim=None):
        pj = json.loads(json.dumps(proj))
        if offset_ms:
            dur = vi["duration_ms"]
            pj["offsets"] = {str(int(t)): offset_ms for t in np.linspace(0, dur, 6)}
        if trim: pj["trim_ranges_ms"] = [trim]
        pj["output"].update({"output_filename": out_name, "output_width": width, "output_height": width * 9 // 16})
        json.dump(pj, open(f"{W}/gyro_{out_name}.gyroflow", "w", encoding="utf-8"))
        run([GYRO, f"{W}/gyro_{out_name}.gyroflow", "-f"])
        return f"{W}/{out_name}"

    offset_ms = 0.0
    if offset_frames:
        # the clip starts later than the camera original: pick the gyro offset sign that actually stabilises
        cand = {}
        test_trim = [a0 / fps * 1000.0, min(a1, a0 + 4 * round(fps)) / fps * 1000.0]
        for sgn in (1, -1):
            om = sgn * offset_frames / fps * 1000.0
            pth = render_with(om, f"offtest_{'p' if sgn > 0 else 'm'}.mov", 960, test_trim)
            cand[om] = jitter(tiny(pth, 0, 100)); os.remove(pth)
        offset_ms = min(cand, key=cand.get)
        log(f"offset {offset_frames} frames: jitter by sign {cand} -> using {offset_ms:.1f} ms")
    render_with(offset_ms, "seg.mov")
    os.remove(mp4)
    _, sn = probe(seg)
    ok = sn == NSEG
    if ok:
        # first frame really is source frame a0? (structural check against neighbours)
        sf = tiny(seg, 10, 1)[0].astype(np.float32); src3 = tiny(SRC, a0 + 9, 3).astype(np.float32)
        z = lambda x: (cv2.Laplacian(x, cv2.CV_32F) - cv2.Laplacian(x, cv2.CV_32F).mean()).ravel()
        sc = [float(np.dot(z(sf), z(f)) / (np.linalg.norm(z(sf)) * np.linalg.norm(z(f)) + 1e-6)) for f in src3]
        ok = int(np.argmax(sc)) == 1
        log(f"trimmed gyro render alignment scores (frame-1, frame, frame+1): {np.round(sc, 3)}")
    if not ok:
        log(f"trimmed render not frame-exact ({sn} frames vs {NSEG}); rendering the full clip and cutting instead")
        os.remove(seg)
        full = render_with(offset_ms, "gyro_full.mov", trim=[0, nframes / fps * 1000.0])
        run(["ffmpeg", "-v", "error", "-y", "-ss", f"{a0 / fps:.6f}", "-i", full, "-frames:v", str(NSEG), "-map", "0:v:0",
             "-map", "0:a?", "-c", "copy", seg])
        os.remove(full)
        _, sn = probe(seg)
        if sn != NSEG:
            log(f"FAILED segment has {sn} frames, expected {NSEG}"); sys.exit(1)

# ---------------- analysis ----------------
if not os.path.exists(f"{W}/valid.npy"):
    log(run([PY, "-I", f"{T}/prep.py", seg, W]).strip())
if not os.path.exists(f"{W}/masks.npy"):
    log(run([PY, "-I", f"{T}/seg.py", seg, W, config.SEG_MODEL]).strip().splitlines()[-1])
if not os.path.exists(f"{W}/motion2.npz"):
    log(run([PY, "-I", f"{T}/motion2.py", W]).strip().splitlines()[-1])
if not os.path.exists(f"{W}/corr.npy"):
    log(run([PY, "-I", f"{T}/path.py", W, "0.03", str(WB), str(ZOOM)]).strip())

if "--upto-prep" in sys.argv:
    log("analysis ready (stopping before fill as requested)"); sys.exit(0)

# ---------------- 1080p fill ----------------
job = f"{W}/fill1080"
if not os.path.exists(f"{job}/done"):
    for d in ("frames", "masks"):
        shutil.rmtree(f"{job}/{d}", ignore_errors=True); os.makedirs(f"{job}/{d}")
    NP = 4      # fill renders (memory: leaves room for ProPainter running alongside)
    edges = [round(i * NSEG / NP) for i in range(NP + 1)]
    procs = []
    for i in range(NP):
        lg = open(f"{job}/render_{i}.log", "w")
        procs.append(subprocess.Popen([PY, "-I", f"{T}/render.py", seg, W, f"{job}/frames/%05d.png", "--w", "1920",
                                       "--start", str(edges[i]), "--count", str(edges[i + 1] - edges[i]), "--corr", f"{W}/corr.npy",
                                       "--bgonly", "--keyed", "--holes_out", f"{job}/masks", "--noaudio"], stdout=lg, stderr=subprocess.STDOUT))
    log(f"1080p fill: {NP} render processes")
    codes = [p.wait() for p in procs]
    if any(codes):
        log(f"FAILED render exit codes {codes}"); sys.exit(1)
    for f in os.listdir(f"{job}/frames"):
        if f.endswith(".json"): os.remove(f"{job}/frames/{f}")
    import numpy as np, cv2
    hole_px = [np.count_nonzero(cv2.imread(f"{job}/masks/{f}", 0)) for f in sorted(os.listdir(f"{job}/masks"))]
    frac = np.array(hole_px) / (1920 * 1080)
    log(f"real-pixel fill done; remaining holes for inpainting: mean {100 * frac.mean():.2f}% max {100 * frac.max():.2f}% ({int((frac > 0).sum())}/{len(frac)} frames)")
    open(f"{job}/holes.json", "w").write(json.dumps({"mean": float(frac.mean()), "max": float(frac.max()), "frames": int((frac > 0).sum())}))
    open(f"{job}/done", "w").write("ok")

if "--upto-fill" in sys.argv:
    log("real-pixel fill ready (stopping before inpainting as requested)"); sys.exit(0)

holes = json.load(open(f"{job}/holes.json"))
filled = f"{job}/filled"
if holes["frames"] == 0:
    filled = f"{job}/frames"
elif not (os.path.isdir(filled) and len(os.listdir(filled)) == NSEG):
    shutil.rmtree(f"{job}/pp", ignore_errors=True); shutil.rmtree(f"{job}/pp_in", ignore_errors=True)
    r = subprocess.run([PPY, f"{T}/pp_strips.py", job], capture_output=True, text=True)
    LOG.write(r.stdout[-3000:] + r.stderr[-3000:])
    if r.returncode:
        log("FAILED ProPainter strips: " + (r.stdout + r.stderr)[-800:]); sys.exit(1)
    log("ProPainter edge-strip fill done: " + r.stdout.strip().splitlines()[0][:200])

# ---------------- preview ----------------
prev = f"{PREV_DIR}/{NAME}_stabilized_preview_1080p.mp4"
cmp_ = f"{PREV_DIR}/{NAME}_compare_original_vs_stabilized.mp4"
if not os.path.exists(cmp_):
    run(["ffmpeg", "-v", "error", "-y", "-framerate", str(fps), "-start_number", "0", "-i", f"{filled}/%05d.png", "-i", seg,
         "-map", "0:v", "-map", "1:a?", "-vf", "scale=1920:1080:flags=lanczos,scale=out_color_matrix=bt709:out_range=tv",
         "-c:v", "libx264", "-crf", "15", "-preset", "slow", "-pix_fmt", "yuv420p", "-color_primaries", "bt709", "-color_trc", "bt709",
         "-colorspace", "bt709", "-c:a", "aac", "-b:a", "256k", "-shortest", "-movflags", "+faststart", prev])
    lab = "x=24:y=24:fontsize=34:fontcolor=white:box=1:boxcolor=black@0.55"
    run(["ffmpeg", "-v", "error", "-y", "-ss", f"{a0 / fps:.6f}", "-i", SRC, "-i", prev, "-filter_complex",
         f"[0:v]trim=end_frame={NSEG},setpts=PTS-STARTPTS,scale=960:540,drawtext=fontfile='{FONT}':text='ORIGINAL':{lab}[a];"
         f"[1:v]scale=960:540,drawtext=fontfile='{FONT}':text='STABILIZED - full frame':{lab}[b];[a][b]hstack",
         "-map", "1:a?", "-c:v", "libx264", "-crf", "17", "-preset", "medium", "-pix_fmt", "yuv420p", "-c:a", "copy",
         "-movflags", "+faststart", cmp_])
    log(f"preview ready: {prev}")
    if filled != f"{job}/frames":
        shutil.rmtree(f"{job}/frames", ignore_errors=True)      # filled/ + masks/ are all the final pass needs
    shutil.rmtree(f"{job}/pp_strips", ignore_errors=True)

# ---------------- final (after approval) ----------------
# 4K render of exactly the used cuts (contiguous cuts merged), straight into the deliverables: no full-segment
# intermediate (saves ~18 GB and ~10% render time). Original audio for the same span. Parts are temporary pieces.
if FINAL:
    os.makedirs(FINAL_DIR, exist_ok=True)
    groups = []
    for c0, c1 in sorted(cuts):
        # cover every source frame the cut touches (50 fps sequences cut at half source frames)
        f0, f1 = math.floor(c0 * fps + 1e-6), math.ceil(c1 * fps - 1e-6)
        if groups and f0 <= groups[-1][1]: groups[-1][1] = max(groups[-1][1], f1)
        else: groups.append([f0, f1])
    made = []
    for gi, (f0, f1) in enumerate(groups):
        out = f"{FINAL_DIR}/{os.path.splitext(os.path.basename(SRC))[0]}_STAB_{f0}-{f1}.mov"
        if not os.path.exists(out):
            NP = int(os.environ.get("STAB_NP", "4")); n = f1 - f0; s0 = f0 - a0   # parallel 4K renders (~4.3 GB RAM each)
            edges = [s0 + round(i * n / NP) for i in range(NP + 1)]
            parts, procs = [], []
            for i in range(NP):
                part = f"{W}/final{gi}_part{i}.mov"; parts.append(part)
                lg = open(f"{W}/render4k_{gi}_{i}.log", "w")
                procs.append(subprocess.Popen([PY, "-I", f"{T}/render.py", seg, W, part, "--w", "3840", "--start", str(edges[i]),
                                               "--count", str(edges[i + 1] - edges[i]), "--corr", f"{W}/corr.npy", "--bgonly", "--keyed",
                                               "--noaudio"] + (["--pp_fill", filled] if holes["frames"] else []), stdout=lg, stderr=subprocess.STDOUT))
            codes = [p_.wait() for p_ in procs]
            if any(codes):
                log(f"FAILED 4K render exit codes {codes}"); sys.exit(1)
            open(f"{W}/parts.txt", "w").write("".join(f"file '{p_}'\n" for p_ in parts))
            tmp = out[:-4] + ".partial.mov"
            run(["ffmpeg", "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", f"{W}/parts.txt", "-ss", f"{f0 / fps:.6f}", "-i", SRC,
                 "-map", "0:v:0", "-map", "1:a?", "-t", f"{n / fps:.6f}", "-c", "copy",
                 "-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709", tmp])
            os.replace(tmp, out)
            for p_ in parts: os.remove(p_)
        _, fn = probe(out)
        log(f"final {out}: {fn} frames (cut {f1 - f0}) {'OK' if fn == f1 - f0 else 'FRAME COUNT MISMATCH'}")
        made.append({"file": out, "src_in_frame": f0, "src_out_frame": f1, "fps": fps})
    json.dump({"source": SRC, "outputs": made}, open(f"{W}/final_outputs.json", "w"), indent=1)
log("done")
