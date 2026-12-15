"""ProPainter only on the border strips that contain holes, sized per time-chunk (much less GPU work than full frames).

usage: pp_strips.py JOBDIR    (JOBDIR/frames/*.png, JOBDIR/masks/*.png  ->  JOBDIR/filled/*.png)
For each overlapping chunk of frames and each edge with holes, the strip = that chunk's hole extent + context.
Results are cross-faded between chunks and pasted back only inside the (slightly dilated) hole masks.
"""
import os, sys, shutil, subprocess, numpy as np, cv2

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config

job = sys.argv[1]
CH, OV, CTX = 60, 10, 96
PP = config.PROPAINTER_DIR
PPY = config.PROPAINTER_PYTHON
names = sorted(os.listdir(f"{job}/frames"))
masks = np.stack([cv2.imread(f"{job}/masks/{n}", 0) > 0 for n in names])
N, H, W = masks.shape
r8 = lambda v: (int(v) + 7) // 8 * 8
starts = list(range(0, max(1, N - OV), CH - OV))
work = f"{job}/pp_strips"; os.makedirs(work, exist_ok=True)
tasks = []   # (chunk start, end, side, rect, outdir)
for ci, s in enumerate(starts):
    e = min(N, s + CH)
    u = masks[s:e].any(0)
    if not u.any():
        if e == N: break
        continue
    # assign every hole pixel to its nearest frame edge, so tall side holes don't inflate the top/bottom strips
    ys, xs = np.nonzero(u)
    near = np.argmin(np.stack([ys, H - 1 - ys, xs, W - 1 - xs]), 0)
    top, bot, lef, rig = ys[near == 0], ys[near == 1], xs[near == 2], xs[near == 3]
    rects = {}
    if len(top): rects["top"] = (0, 0, W, min(H // 2, r8(top.max() + 1 + CTX)))
    if len(bot): h = min(H // 2, r8(H - bot.min() + CTX)); rects["bottom"] = (0, H - h, W, H)
    if len(lef): rects["left"] = (0, 0, min(W // 2, r8(lef.max() + 1 + CTX)), H)
    if len(rig): w = min(W // 2, r8(W - rig.min() + CTX)); rects["right"] = (W - w, 0, W, H)
    for side, (x0, y0, x1, y1) in rects.items():
        tag = f"c{ci:02d}_{side}"; out = f"{work}/out/{tag}/frames"
        tasks.append((s, e, side, (x0, y0, x1, y1), out))
        if os.path.isdir(out) and len(os.listdir(out)) == e - s: continue
        fi, mi = f"{work}/in/{tag}", f"{work}/in/{tag}_m"
        for d in (fi, mi):
            shutil.rmtree(d, ignore_errors=True); os.makedirs(d)
        for k in range(s, e):
            cv2.imwrite(f"{fi}/{k - s:05d}.png", cv2.imread(f"{job}/frames/{names[k]}")[y0:y1, x0:x1])
            cv2.imwrite(f"{mi}/{k - s:05d}.png", masks[k, y0:y1, x0:x1].astype(np.uint8) * 255)
        print(f"{tag}: frames {s}-{e - 1} strip {x1 - x0}x{y1 - y0}", flush=True)
        r = subprocess.run([PPY, "inference_propainter.py", "-i", fi, "-m", mi, "-o", f"{work}/out", "--fp16",
                            "--subvideo_length", "60", "--neighbor_length", "10", "--ref_stride", "10", "--raft_iter", "12",
                            "--save_fps", "25", "--save_frames"], cwd=PP, capture_output=True, text=True)
        if r.returncode:
            print(r.stdout[-800:], r.stderr[-1500:]); sys.exit(f"{tag} failed")
        shutil.rmtree(fi, ignore_errors=True); shutil.rmtree(mi, ignore_errors=True)
    if e == N: break

os.makedirs(f"{job}/filled", exist_ok=True)
kd = np.ones((9, 9), np.uint8)
# in corners, prefer the strip of the nearest frame edge (it was sized for those pixels and has the most context)
_yy, _xx = np.mgrid[0:H, 0:W]
_ne = np.argmin(np.stack([_yy, H - 1 - _yy, _xx, W - 1 - _xx]), 0)
SIDEW = {s: 0.1 + 0.9 * cv2.GaussianBlur((_ne == k).astype(np.float32), (0, 0), 24)
         for k, s in enumerate(("top", "bottom", "left", "right"))}
for t, n in enumerate(names):
    img = cv2.imread(f"{job}/frames/{n}").astype(np.float32)
    m = masks[t]
    if m.any():
        md = cv2.dilate(m.astype(np.uint8), kd).astype(bool)   # ProPainter output is valid slightly past the hole too
        mbig = cv2.dilate(m.astype(np.uint8), np.ones((31, 31), np.uint8)).astype(bool)   # + ring for tone matching
        acc = np.zeros_like(img); wsum = np.zeros((H, W, 1), np.float32)
        # left/right first, then top/bottom; each chunk weighted by a ramp inside the chunk overlaps
        for side in ("left", "right", "top", "bottom"):
            for s, e, sd, (x0, y0, x1, y1), out in tasks:
                if sd != side or not (s <= t < e): continue
                w = 1.0
                if s > 0: w = min(w, (t - s + 1) / (OV + 1))
                if e < N: w = min(w, (e - t) / (OV + 1))
                pp = cv2.imread(f"{out}/{t - s:04d}.png").astype(np.float32)
                sub = mbig[y0:y1, x0:x1].astype(np.float32)
                # ramp the weight up from the strip's inner border, so where a side strip and a top/bottom strip
                # overlap (corners) they cross-fade instead of meeting at a hard straight line
                RMP = 72.0
                if side == "bottom": r = (np.arange(y1 - y0, dtype=np.float32)[:, None] + 1) / RMP
                elif side == "top": r = (np.arange(y1 - y0, dtype=np.float32)[::-1, None] + 1) / RMP
                elif side == "right": r = (np.arange(x1 - x0, dtype=np.float32)[None, :] + 1) / RMP
                else: r = (np.arange(x1 - x0, dtype=np.float32)[None, ::-1] + 1) / RMP
                sub = sub * np.clip(r, 1e-3, 1.0) * SIDEW[side][y0:y1, x0:x1]
                acc[y0:y1, x0:x1] += pp * (w * sub)[..., None]; wsum[y0:y1, x0:x1] += (w * sub)[..., None]
        have = wsum[..., 0] > 0
        fill = np.where(have[..., None], acc / np.maximum(wsum, 1e-6), img)
        # smooth tone match: carry the low-frequency difference between the real pixels in a ring around the
        # hole and the inpainted fill there into the hole, so filled areas don't come out as darker/lighter boxes
        # (real pixels just outside the hole vs. inpainted pixels just inside it, both low-passed)
        ring = mbig & ~md
        inner = m & ~cv2.erode(m.astype(np.uint8), np.ones((31, 31), np.uint8)).astype(bool) & have
        if ring.sum() > 200 and inner.sum() > 200:
            # edge-aware: pair every inpainted pixel just inside the hole with the nearest real pixel just outside it,
            # down-weight pairs that disagree in content (an edge crossing the border), then spread the offsets
            # (a wide low-pass of whole regions mixed dark subjects into bright sky and lifted it)
            realb = (~md).astype(np.uint8)
            dd, lab = cv2.distanceTransformWithLabels(realb ^ 1, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
            ry, rx = np.nonzero(realb ^ 1 == 0)                     # label i -> i-th zero pixel of (realb ^ 1)
            near = m & have & (dd < 4 + 12)                          # inpainted pixels within ~12 px of the real border
            ys_, xs_ = np.nonzero(near); li = lab[ys_, xs_] - 1
            bi, bf = cv2.GaussianBlur(img, (0, 0), 2.0), cv2.GaussianBlur(fill, (0, 0), 2.0)
            d = bi[ry[li], rx[li]] - bf[ys_, xs_]                    # (n, 3)
            wgt = 1.0 / (1.0 + (np.abs(d).max(1) / 18.0) ** 2)
            num = np.zeros_like(img); den = np.zeros((H, W), np.float32)
            num[ys_, xs_] = d * wgt[:, None]; den[ys_, xs_] = wgt
            num = cv2.GaussianBlur(num, (0, 0), 30); den = cv2.GaussianBlur(den, (0, 0), 30)
            dlt = np.where(den[..., None] > 1e-4, num / np.maximum(den, 1e-4)[..., None], 0)
            fill = fill + np.clip(dlt, -40, 40) * m[..., None]
            # detail match: the inpainted fill is smoother than camera footage -> sharpen it and add grain until its
            # fine-detail level matches the real pixels around the hole (removes the "clean patch" look)
            hp = lambda x: x - cv2.GaussianBlur(x, (0, 0), 1.2)
            sr = hp(img)[ring].std(0); sf = np.maximum(hp(fill)[inner].std(0), 1e-3)
            g = np.clip(sr / sf, 1.0, 2.5)
            fill = fill + ((g - 1)[None, None, :] * hp(fill)) * m[..., None]
            need = np.sqrt(np.maximum(sr ** 2 - (sf * g) ** 2, 0))
            if need.max() > 0.3:
                nz = cv2.GaussianBlur(np.random.randn(H, W).astype(np.float32), (0, 0), 0.6); nz /= nz.std() + 1e-6
                fill = fill + nz[..., None] * need[None, None, :] * m[..., None]
        a = cv2.GaussianBlur(md.astype(np.float32), (0, 0), 2.0)
        a = np.maximum(a, m.astype(np.float32)) * have * md
        img = a[..., None] * fill + (1 - a[..., None]) * img
    cv2.imwrite(f"{job}/filled/{n}", np.clip(img + 0.5, 0, 255).astype(np.uint8))
print("done", N, "tasks", len(tasks))
