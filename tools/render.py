"""Pass 2: full-frame (no-crop) stabilisation render.

Camera path: weighted high-frequency removal of background + subject motion (from motion2.npz).
Borders revealed by the correction are filled from neighbouring frames, two motion layers:
background pixels via a background homography, person pixels via the person's own similarity motion.
Leftovers are inpainted. Works natively on yuv422p10le planes (no colour conversion).

usage: render.py SRC WORKDIR OUT [--w 3840] [--start 0] [--count N] [--sigma 14] [--wb 0.55] [--K 15]
"""
import argparse, subprocess, collections, time, json, numpy as np, cv2

ap = argparse.ArgumentParser()
ap.add_argument("src"); ap.add_argument("work"); ap.add_argument("out")
ap.add_argument("--w", type=int, default=3840)
ap.add_argument("--start", type=int, default=0)
ap.add_argument("--count", type=int, default=0)
ap.add_argument("--sigma", type=float, default=10.0)
ap.add_argument("--lim", type=float, default=0.12)
ap.add_argument("--wb", type=float, default=0.55, help="background weight (subject gets 1-wb)")
ap.add_argument("--K", type=int, default=15, help="max neighbour distance for border fill")
ap.add_argument("--debug", action="store_true", help="tint filled regions (green=neighbour, red=inpaint)")
ap.add_argument("--noaudio", action="store_true")
ap.add_argument("--corr", default="", help="use a precomputed correction path (.npy, proxy units)")
ap.add_argument("--bgonly", action="store_true", help="neighbour fill uses background layer only")
ap.add_argument("--holes_out", default="", help="skip inpainting; write remaining-hole masks here (PNG per frame)")
ap.add_argument("--keyed", action="store_true", help="source has Gyroflow magenta-key borders (Y942/U962/V962) marking no-image areas")
ap.add_argument("--pp_fill", default="", help="dir of ProPainter-filled frames (any res, %%05d.png by absolute frame index) used for remaining holes")
a = ap.parse_args()
cv2.setNumThreads(16)

P = np.load(f"{a.work}/proxy.npy", mmap_mode="r")
MK = np.load(f"{a.work}/masks.npy", mmap_mode="r")
mo = np.load(f"{a.work}/motion2.npz")
N, PH, PW = P.shape
W = a.w; H = W * 9 // 16
F = W / PW
CW = W // 2
start = a.start; end = N if a.count == 0 else min(N, start + a.count)
rstart, rend = max(0, start - a.K), min(N, end + a.K)  # decoded range (neighbours outside the chunk)

# ---------------- camera path ----------------
def gsmooth(x, s):
    r = int(3 * s); k = np.exp(-0.5 * (np.arange(-r, r + 1) / s) ** 2); k /= k.sum()
    xp = np.pad(x, ((r, r), (0, 0)), mode="reflect")
    return np.stack([np.convolve(xp[:, i], k, mode="valid") for i in range(x.shape[1])], 1)

wb = np.array([a.wb, a.wb, 0.75, 0.75])  # rotation/scale: trust background more
traj = wb * np.cumsum(mo["db"], 0) + (1 - wb) * np.cumsum(mo["df"], 0)
lim = np.array([a.lim * PW, a.lim * PH, np.deg2rad(4), np.log(1.05)])
target = gsmooth(traj, a.sigma)
for _ in range(40):  # bounded path: pull the smooth TARGET toward traj where the bound is hit, re-smooth target
    target = gsmooth(traj + np.clip(target - traj, -lim, lim), a.sigma / 2)
corr = np.clip(target - traj, -lim, lim)
if a.corr: corr = np.load(a.corr)
np.save(f"{a.work}/corr_used.npy", corr)

C = np.array([PW / 2, PH / 2])
def sim(p):  # proxy-space similarity about centre
    dx, dy, da, ds = p; s = np.exp(ds); c, si = np.cos(da) * s, np.sin(da) * s
    R = np.array([[c, -si], [si, c]])
    M = np.eye(3); M[:2, :2] = R; M[:2, 2] = C + [dx, dy] - R @ C
    return M

S = np.diag([F, F, 1.0]); Si = np.linalg.inv(S)
Sc = np.diag([0.5, 1.0, 1.0]); Sci = np.linalg.inv(Sc)
def to_full(M): return S @ M @ Si
def to_chroma(M): return Sc @ M @ Sci

# cumulative raw bg/fg motion as matrices (proxy space), for predictions
Ab = [np.eye(3)]; Af = [np.eye(3)]
for t in range(1, N):
    Ab.append(sim(mo["db"][t]) @ Ab[-1]); Af.append(sim(mo["df"][t]) @ Af[-1])
def rel(Acum, i, j):  # maps frame-i coords -> frame-j coords
    return Acum[j] @ np.linalg.inv(Acum[i])

# ---------------- proxy-res alignment between frame t and neighbour j ----------------
clahe = cv2.createCLAHE(2.0, (8, 8))
E = {i: clahe.apply(P[i]) for i in range(max(0, a.start - a.K), min(N, (a.start + a.count if a.count else N) + a.K))}
kd = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25))
import os as _os
VALIDP = np.load(f"{a.work}/valid.npy", mmap_mode="r") if _os.path.exists(f"{a.work}/valid.npy") else None
_featcache = {}
def feats(t, which):
    key = (t, which)
    if key not in _featcache:
        person = (np.asarray(MK[t]) > 127).astype(np.uint8)
        m = (1 - cv2.dilate(person, kd)) * 255 if which == "bg" else cv2.erode(person, kd) * 255
        if VALIDP is not None: m = m * cv2.erode(np.asarray(VALIDP[t]).astype(np.uint8), np.ones((15, 15), np.uint8))
        c = cv2.goodFeaturesToTrack(E[t], 1500, 0.003, 5, mask=m.astype(np.uint8))
        _featcache[key] = np.zeros((0, 2), np.float32) if c is None else c.reshape(-1, 2).astype(np.float32)
        if len(_featcache) > 400: _featcache.pop(next(iter(_featcache)))
    return _featcache[key]

def align(t, j, which, side=None):
    """Return proxy-space 3x3 mapping frame-t coords -> frame-j coords for the given layer.
    side: prefer features within 35% of that frame edge (local plane for the strip being filled)."""
    pred = rel(Ab if which == "bg" else Af, t, j)
    p0 = feats(t, which)
    if side is not None and len(p0):
        x, y = p0[:, 0], p0[:, 1]
        sel = {"top": y < 0.35 * PH, "bottom": y > 0.65 * PH, "left": x < 0.35 * PW, "right": x > 0.65 * PW}[side]
        if sel.sum() >= 30: p0 = p0[sel]
    if len(p0) >= 20:
        guess = cv2.perspectiveTransform(p0[None], pred)[0].astype(np.float32)
        p1, st, _ = cv2.calcOpticalFlowPyrLK(E[t], E[j], p0, guess.copy(), winSize=(25, 25), maxLevel=3,
                                             flags=cv2.OPTFLOW_USE_INITIAL_FLOW)
        pr, st2, _ = cv2.calcOpticalFlowPyrLK(E[j], E[t], p1, p0.copy(), winSize=(25, 25), maxLevel=3,
                                              flags=cv2.OPTFLOW_USE_INITIAL_FLOW)
        ok = (st.ravel() == 1) & (st2.ravel() == 1) & (np.linalg.norm(p0 - pr, axis=1) < 1.0)
        if ok.sum() >= 20:
            if which == "bg":
                Hm, m = cv2.findHomography(p0[ok], p1[ok], cv2.USAC_MAGSAC, 1.5, maxIters=5000, confidence=0.999)
            else:
                A2, m = cv2.estimateAffinePartial2D(p0[ok], p1[ok], method=cv2.RANSAC, ransacReprojThreshold=2.0)
                Hm = None if A2 is None else np.vstack([A2, [0, 0, 1]])
            if Hm is not None and m is not None and m.sum() >= 15:
                # sanity: corners shouldn't move wildly vs prediction
                cn = np.float32([[0, 0], [PW, 0], [PW, PH], [0, PH]])[None]
                dev = np.abs(cv2.perspectiveTransform(cn, Hm) - cv2.perspectiveTransform(cn, pred)).max()
                if dev < 0.08 * PW:
                    return Hm, True
    return pred, False

# ---------------- io ----------------
ysz, csz = W * H, CW * H
fsz = (ysz + 2 * csz) * 2
vf = f"trim=start_frame={rstart}:end_frame={rend},setpts=PTS-STARTPTS"
if W != 3840: vf += f",scale={W}:{H}:flags=lanczos"
rd = subprocess.Popen(["ffmpeg", "-v", "error", "-i", a.src, "-vf", vf, "-f", "rawvideo", "-pix_fmt", "yuv422p10le", "-"],
                      stdout=subprocess.PIPE, bufsize=fsz * 2)
def read_frame():
    b = rd.stdout.read(fsz)
    if len(b) < fsz: return None
    arr = np.frombuffer(b, np.uint16)
    Y, U, V = arr[:ysz].reshape(H, W), arr[ysz:ysz + csz].reshape(H, CW), arr[ysz + csz:].reshape(H, CW)
    return (Y, U, V, key_valid(Y, U, V))


EDGE = np.zeros((H, W), bool)
_b = int(0.3 * min(W, H)); EDGE[:_b] = EDGE[-_b:] = True; EDGE[:, :_b] = EDGE[:, -_b:] = True
RIM = np.zeros((H, W), bool); _r = max(4, W // 240); RIM[:_r] = RIM[-_r:] = True; RIM[:, :_r] = RIM[:, -_r:] = True
KD = 21 if W < 3840 else 25   # key border margin; the half-width chroma's Lanczos footprint reaches ~8 luma px   # key border + Lanczos fringe: 9 px at 1080p, 17 px at 4K
def key_from_border(k):
    """keep only the key-coloured components that touch the frame border (+ anything inside EDGE, as before)."""
    k8 = k.astype(np.uint8)
    n, lab = cv2.connectedComponents(k8, connectivity=8)
    if n <= 1: return k
    border = np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]]))
    keep = np.zeros(n, bool); keep[border] = True; keep[0] = False
    return keep[lab] | (k & EDGE)

def key_valid(Y, U, V):
    """uint8 255 where the frame has real image; 0 on the Gyroflow key border (+ Lanczos fringe)."""
    if not a.keyed:
        return None
    k = (np.abs(U.astype(np.int16) - 962) < 40) & (np.abs(V.astype(np.int16) - 962) < 40)
    k = np.repeat(k, 2, axis=1) & (np.abs(Y.astype(np.int16) - 942) < 60)
    # key = magenta regions connected to the frame border (the gyro border can reach far past 30% of the frame
    # on fast swings; a fixed edge band left its inner part counted as real image -> magenta leaked into fills)
    k = key_from_border(k)
    # a gyro border only a few px wide is blended by the resample and misses the strict colour test: in the
    # outermost band of the frame also take loosely magenta pixels (both chroma channels high, bright)
    # (and right next to a detected border: key blended with dark picture fails the brightness test)
    lo = np.repeat((U.astype(np.int16) > 700) & (V.astype(np.int16) > 700), 2, axis=1)
    near = cv2.dilate(k.astype(np.uint8), np.ones((3 * KD, 3 * KD), np.uint8)).astype(bool)
    lo_rim = np.repeat((U.astype(np.int16) > 550) & (V.astype(np.int16) > 550), 2, axis=1) & (Y.astype(np.int16) > 400) & RIM
    k = k | (lo & near) | lo_rim
    k = cv2.dilate(k.astype(np.uint8), np.ones((KD, KD), np.uint8))
    return ((1 - k) * 255).astype(np.uint8)

if "%" in a.out:
    enc = ["-vf", "scale=in_color_matrix=bt709:in_range=tv:flags=lanczos+accurate_rnd+full_chroma_int", "-pix_fmt", "rgb24"]
elif a.out.lower().endswith(".mov"):
    enc = ["-c:v", "prores_ks", "-profile:v", "3", "-vendor", "apl0", "-pix_fmt", "yuv422p10le"]
else:
    enc = ["-c:v", "libx264", "-crf", "16", "-preset", "medium", "-pix_fmt", "yuv420p"]
ss = f"{start / 25:.3f}"
wr = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "yuv422p10le", "-s", f"{W}x{H}", "-r", "25",
                       "-i", "-", "-ss", ss, "-t", f"{(end - start) / 25:.3f}", "-i", a.src, "-map", "0:v", *([] if a.noaudio else ["-map", "1:a?"]),
                       *enc, "-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709",
                       *([] if "%" in a.out else ["-c:a", "copy" if a.out.lower().endswith(".mov") else "aac"]),
                       *(["-start_number", str(start)] if "%" in a.out else []), a.out], stdin=subprocess.PIPE)

# ---------------- per-frame compositing ----------------
INTERP = cv2.INTER_CUBIC
BAND = int(0.03 * W)       # overlap / feather band width (px, luma)
ERR_THR = 30.0             # max local luma mismatch (10-bit code values) for borrowed pixels
FEATHER = int(0.02 * W)

def warp_plane(src, Minv, rect, interp=INTERP, border=cv2.BORDER_REPLICATE):
    x0, y0, x1, y1 = rect
    T = np.array([[1, 0, x0], [0, 1, y0], [0, 0, 1]], float)
    return cv2.warpPerspective(src, Minv @ T, (x1 - x0, y1 - y0), flags=interp | cv2.WARP_INVERSE_MAP,
                               borderMode=border)

def valid_mask(Minv, rect, w, h):
    x0, y0, x1, y1 = rect
    T = np.array([[1, 0, x0], [0, 1, y0], [0, 0, 1]], float)
    g = np.stack(np.meshgrid(np.arange(x1 - x0, dtype=np.float32), np.arange(y1 - y0, dtype=np.float32)), -1)
    p = cv2.perspectiveTransform(g.reshape(1, -1, 2), Minv @ T).reshape(y1 - y0, x1 - x0, 2)
    return (p[..., 0] >= 0) & (p[..., 1] >= 0) & (p[..., 0] <= w - 1) & (p[..., 1] <= h - 1)

def chroma_rect(r): return (r[0] // 2, r[1], (r[2] + 1) // 2, r[3])

buf = collections.OrderedDict()
nxt = rstart
def get(i):
    global nxt
    while nxt <= min(i, rend - 1):
        f = read_frame()
        if f is None: break
        buf[nxt] = f; nxt += 1
    return buf.get(i)


def fill_rect(t, R, Cm, Cinv_p, oY, oU, oV, cur_valid, hole, amemo):
    rw, rh = R[2] - R[0], R[3] - R[1]
    # pixels an earlier edge rect already filled (corner overlaps) are kept as they are and act as reference,
    # instead of being refilled here and leaving a hard straight seam at this rect's border
    prev = DONE[R[1]:R[3], R[0]:R[2]].copy()
    sub_hole = hole[R[1]:R[3], R[0]:R[2]] & ~prev
    if not sub_hole.any(): return
    sub_cur = cur_valid[R[1]:R[3], R[0]:R[2]]
    dist = cv2.distanceTransform(sub_cur.astype(np.uint8), cv2.DIST_L2, 5)
    sub_need = (sub_hole | (dist < FEATHER + 2)) & ~prev
    fY = np.zeros((rh, rw), np.float32); fU = np.zeros((rh, rw // 2), np.float32); fV = np.zeros_like(fU)
    filled = np.zeros((rh, rw), bool)
    cur_core = sub_cur & (dist > 6) & (dist < BAND)
    cY = oY[R[1]:R[3], R[0]:R[2]].astype(np.float32); cU = oU[R[1]:R[3], R[0] // 2:R[2] // 2].astype(np.float32); cV = oV[R[1]:R[3], R[0] // 2:R[2] // 2].astype(np.float32)
    used = 0
    side = "top" if (R[1] == 0 and R[2] - R[0] == W and R[3] < H) else "bottom" if (R[3] == H and R[2] - R[0] == W and R[1] > 0)         else "left" if R[0] == 0 else "right"
    pz = PZONE[R[1]:R[3], R[0]:R[2]] if PZONE is not None else None
    # candidate neighbours: alignment + where each can supply background pixels
    cands = {}
    for dk in [d for k in range(1, a.K + 1) for d in (k, -k)]:
        j = t + dk
        if j < rstart or j >= rend or j not in buf: continue
        key = (j, "bg", side)
        if key not in amemo:
            amemo[key] = align(t, j, "bg", side)
            stats[f"align_{'ok' if amemo[key][1] else 'pred'}"] += 1
        Mj = to_full(amemo[key][0] @ Cinv_p)            # out -> raw_j (full)
        v = valid_mask(Mj, R, W, H) & sub_need
        VALj = buf[j][3]
        if VALj is not None: v &= warp_plane(VALj, Mj, R, cv2.INTER_LINEAR, cv2.BORDER_CONSTANT) >= 250
        if pz is not None: v &= ~pz
        if not (v & sub_hole).any(): continue
        v &= warp_plane(np.ascontiguousarray(MK[j]), Si @ Mj, R, cv2.INTER_LINEAR) < 102
        cands[dk] = (Mj, v)
    nh = max(1, int(sub_hole.sum()))
    src_lbl = np.zeros((rh, rw), np.int16)
    near_lbl = None
    for _ in range(6):
        unfilled = sub_need & ~filled
        if (sub_hole & ~filled).sum() < 0.001 * nh or not cands: break
        # greedy: neighbour covering most of what is still missing (slight preference for temporally closer)
        dk, (Mj, v) = max(cands.items(), key=lambda kv: (kv[1][1] & unfilled & sub_hole).sum() - 0.004 * abs(kv[0]) * nh)
        del cands[dk]
        gainpx = (v & unfilled & sub_hole).sum()
        if gainpx < 0.003 * nh: break
        Yj, Uj, Vj, _ = buf[t + dk]
        wy = warp_plane(Yj, Mj, R).astype(np.float32)
        cr = chroma_rect(R)
        wu = warp_plane(Uj, to_chroma(Mj), cr).astype(np.float32); wv = warp_plane(Vj, to_chroma(Mj), cr).astype(np.float32)
        ov = v & cur_core
        if ov.sum() < 300:
            stats["cand_no_overlap"] += 1; continue
        # exposure match (luma gain above black, chroma offset)
        g = np.clip((np.median(cY[ov]) - 64) / max(1.0, np.median(wy[ov]) - 64), 0.9, 1.1)
        wy = (wy - 64) * g + 64
        ovc = ov[:, ::2]
        if ovc.sum() > 150:
            wu += np.clip(np.median(cU[ovc]) - np.median(wu[ovc]), -12, 12); wv += np.clip(np.median(cV[ovc]) - np.median(wv[ovc]), -12, 12)
        # consistency: local mismatch against the real image right next to the hole, carried outward to hole pixels
        err = np.abs(cv2.GaussianBlur(wy, (0, 0), 1.5) - cv2.GaussianBlur(cY, (0, 0), 1.5)) * ov
        k = int(0.02 * W) | 1
        num = cv2.boxFilter(err, -1, (k, k), normalize=False); den = cv2.boxFilter(ov.astype(np.float32), -1, (k, k), normalize=False)
        lerr = np.where(den > 20, num / np.maximum(den, 1), 1e3)
        lvl = cv2.boxFilter(cY * ov, -1, (k, k), normalize=False) / np.maximum(den, 1)
        thr = np.minimum(ERR_THR, 0.08 * np.maximum(lvl - 64, 0) + 6)      # ~6 codes in shadows .. 30 in highlights
        rel = lerr / thr
        if np.median(rel[ov]) > 1.2:
            stats["cand_rejected_misaligned"] += 1; continue
        good_band = ov & (rel < 1.0)
        if good_band.sum() < 200:
            stats["cand_rejected_misaligned"] += 1; continue
        bad_band = ov & ~good_band
        if bad_band.any():
            # hole pixels whose nearest checked band pixel is a mismatch are rejected
            _, lbl_all = cv2.distanceTransformWithLabels((~ov).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
            ov_flat_bad = bad_band[ov]
            nearest_bad = ov_flat_bad[np.clip(lbl_all - 1, 0, len(ov_flat_bad) - 1)]
        else:
            nearest_bad = np.zeros((rh, rw), bool)
        acc = v & unfilled & ~nearest_bad
        if not acc.any(): continue
        # smooth tone harmonisation: the low-frequency difference to what is already there (real image next to the
        # gap, or pieces filled before) is carried into the new piece, so piece boundaries don't show as blocks
        ref = (v & (cur_core | filled)) | (prev & cv2.dilate(v.astype(np.uint8), np.ones((15, 15), np.uint8)).astype(bool))
        if ref.sum() > 200:
            sg = 0.02 * W
            def carry(dst, cur, m):
                mf = m.astype(np.float32)
                num = cv2.GaussianBlur((cur - dst) * mf, (0, 0), sg); den = cv2.GaussianBlur(mf, (0, 0), sg)
                return np.where(den > 1e-4, num / np.maximum(den, 1e-4), 0)
            base_Y = np.where(filled, fY, cY)
            wy = wy + np.clip(carry(wy, base_Y, ref), -60, 60)
            rc = ref[:, ::2]
            base_U = np.where(filled[:, ::2], fU, cU); base_V = np.where(filled[:, ::2], fV, cV)
            wu = wu + np.clip(carry(wu, base_U, rc), -25, 25); wv = wv + np.clip(carry(wv, base_V, rc), -25, 25)
        fY[acc] = wy[acc]; ac = acc[:, ::2]
        fU[ac] = wu[ac]; fV[ac] = wv[ac]
        filled |= acc; used += 1
        src_lbl[acc] = dk + 100
        stats["px_rejected_inconsistent"] += int((v & unfilled & nearest_bad & sub_hole).sum())
    stats["neighbours_used"] += used
    if used > 1 or (used and prev.any()):
        # soften seams between pieces borrowed from different frames (and against an earlier rect's fill)
        src_lbl[prev] = 1
        seam = (cv2.morphologyEx(src_lbl, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) > 0) & filled
        if seam.any():
            band = cv2.dilate(seam.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool) & filled
            wts = (filled | prev).astype(np.float32)
            def soft(p, m):
                return cv2.GaussianBlur(p * m, (0, 0), 3) / np.maximum(cv2.GaussianBlur(m, (0, 0), 3), 1e-3)
            pc = prev[:, ::2]
            fY = np.where(band, soft(np.where(prev, cY, fY), wts), fY)
            bc, wc = band[:, ::2], wts[:, ::2]
            fU = np.where(bc, soft(np.where(pc, cU, fU), wc), fU); fV = np.where(bc, soft(np.where(pc, cV, fV), wc), fV)
    resid = sub_hole & ~filled
    base = sub_cur
    comp_Y = np.where(base, cY, np.where(filled, fY, 0)); compc_ok = (base | filled)[:, ::2]
    comp_U = np.where(compc_ok, np.where(base[:, ::2], cU, fU), 0); comp_V = np.where(compc_ok, np.where(base[:, ::2], cV, fV), 0)
    if a.holes_out:
        HOLES[R[1]:R[3], R[0]:R[2]] &= ~filled      # an earlier rect's leftover hole that this rect filled
        HOLES[R[1]:R[3], R[0]:R[2]] |= resid
        resid = resid & False
    if resid.any() and a.pp_fill:
        PY, PU, PV = PPF
        pyr = PY[R[1]:R[3], R[0]:R[2]].copy()
        if cur_core.sum() > 500 and resid.sum() > 500:
            # the 1080p inpainted fill is upscaled here: restore 4K-level detail + grain to match the real image beside it
            hpY = lambda x: x - cv2.GaussianBlur(x, (0, 0), 1.5)
            sr = float(hpY(cY)[cur_core].std()); sf = max(float(hpY(pyr)[resid].std()), 1e-3)
            g = float(np.clip(sr / sf, 1.0, 2.5)); pyr = pyr + (g - 1) * hpY(pyr)
            need = np.sqrt(max(sr ** 2 - (sf * g) ** 2, 0.0))
            if need > 0.5:
                nz = cv2.GaussianBlur(np.random.randn(*pyr.shape).astype(np.float32), (0, 0), 0.7); nz /= nz.std() + 1e-6
                pyr = pyr + nz * need
        comp_Y = np.where(resid, pyr, comp_Y); rc = resid[:, ::2]
        comp_U = np.where(rc, PU[R[1]:R[3], R[0] // 2:R[2] // 2], comp_U); comp_V = np.where(rc, PV[R[1]:R[3], R[0] // 2:R[2] // 2], comp_V)
        filled |= resid
        stats["pp_px"] += int(resid.sum())
        resid = resid & False
    if resid.any():
        stats["inpaint_calls"] += 1
        q = 4
        sm = cv2.resize(resid.astype(np.uint8), (rw // q, rh // q), interpolation=cv2.INTER_AREA) > 0
        sm = cv2.dilate(sm.astype(np.uint8), np.ones((3, 3), np.uint8))
        outs = []
        for plane, w_ in ((comp_Y, rw), (comp_U, rw // 2), (comp_V, rw // 2)):
            small = cv2.resize(plane, (w_ // q, rh // q), interpolation=cv2.INTER_AREA)
            smk = cv2.resize(sm, (w_ // q, rh // q), interpolation=cv2.INTER_NEAREST)
            ip = cv2.inpaint(small, smk, 6, cv2.INPAINT_TELEA)
            ip = cv2.GaussianBlur(ip, (0, 0), 2)
            outs.append(cv2.resize(ip, (w_, rh), interpolation=cv2.INTER_CUBIC))
        comp_Y = np.where(resid, outs[0], comp_Y); rc = resid[:, ::2]
        comp_U = np.where(rc, outs[1], comp_U); comp_V = np.where(rc, outs[2], comp_V)
        filled |= resid
        stats["resid_px"] += int(resid.sum())
    DONE[R[1]:R[3], R[0]:R[2]] |= filled
    # feathered blend: current frame dominates away from the hole edge
    alpha = np.clip(dist / FEATHER, 0, 1)
    alpha = np.where(filled, alpha, np.where(sub_cur, 1.0, 0.0)).astype(np.float32)
    aY = alpha; aC = alpha[:, ::2]
    fillY = np.where(filled, comp_Y, cY); fillc = filled[:, ::2]
    fillU = np.where(fillc, comp_U, cU); fillV = np.where(fillc, comp_V, cV)
    bY = aY * cY + (1 - aY) * fillY; bU = aC * cU + (1 - aC) * fillU; bV = aC * cV + (1 - aC) * fillV
    if a.debug:
        gmask = (~sub_cur) & ~resid; bU[gmask[:, ::2]] -= 60; bV[gmask[:, ::2]] -= 60
        bV[resid[:, ::2]] += 120
    oY[R[1]:R[3], R[0]:R[2]] = np.clip(bY + 0.5, 0, 1023).astype(np.uint16)
    oU[R[1]:R[3], R[0] // 2:R[2] // 2] = np.clip(bU + 0.5, 0, 1023).astype(np.uint16)
    oV[R[1]:R[3], R[0] // 2:R[2] // 2] = np.clip(bV + 0.5, 0, 1023).astype(np.uint16)

def load_pp(t):
    """ProPainter RGB frame -> bt709 limited 10-bit Y/U/V planes at output size (float32)."""
    im = cv2.imread(f"{a.pp_fill}/{t:05d}.png", cv2.IMREAD_UNCHANGED)
    rgb = cv2.cvtColor(im, cv2.COLOR_BGR2RGB).astype(np.float32) / (65535.0 if im.dtype == np.uint16 else 255.0)
    rgb = cv2.resize(rgb, (W, H), interpolation=cv2.INTER_LANCZOS4)
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    y = 0.2126 * r + 0.7152 * g + 0.0722 * b
    cb, cr = (b - y) / 1.8556, (r - y) / 1.5748
    Yp = 64 + 876 * y
    Up = 512 + 896 * (cb[:, 0::2] + cb[:, 1::2]) / 2; Vp = 512 + 896 * (cr[:, 0::2] + cr[:, 1::2]) / 2
    # safety: key-magenta chroma that slipped into the 1080p fill (older fills had 1 px slivers) is replaced by
    # the surrounding chroma
    pink = (Up > 600) & (Vp > 600)
    if pink.any():
        pink = cv2.dilate(pink.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
        ok = (~pink).astype(np.float32); den = np.maximum(cv2.GaussianBlur(ok, (0, 0), 6), 1e-4)
        Up = np.where(pink, cv2.GaussianBlur(Up * ok, (0, 0), 6) / den, Up)
        Vp = np.where(pink, cv2.GaussianBlur(Vp * ok, (0, 0), 6) / den, Vp)
        py = np.repeat(pink, 2, axis=1)
        Yp = np.where(py, np.minimum(Yp, cv2.GaussianBlur(Yp * np.repeat(ok, 2, axis=1), (0, 0), 6)
                                     / np.maximum(cv2.GaussianBlur(np.repeat(ok, 2, axis=1), (0, 0), 6), 1e-4)), Yp)
    return Yp, Up, Vp


stats = collections.Counter()
t0 = time.time()
for t in range(start, end):
    get(min(rend - 1, t + a.K))
    for k in [k for k in buf if k < t - a.K]: del buf[k]
    Y, U, V, VAL = buf[t]
    Cm = sim(corr[t])                       # raw_t -> out (proxy)
    Mi = to_full(np.linalg.inv(Cm))         # out -> raw_t (full)
    full = (0, 0, W, H)
    L = cv2.INTER_LANCZOS4
    oY = warp_plane(Y, Mi, full, L); oU = warp_plane(U, to_chroma(Mi), chroma_rect(full), L); oV = warp_plane(V, to_chroma(Mi), chroma_rect(full), L)
    cur_valid = valid_mask(Mi, full, W, H)
    if VAL is not None: cur_valid &= warp_plane(VAL, Mi, full, cv2.INTER_LINEAR, cv2.BORDER_CONSTANT) >= 250
    hole = ~cur_valid
    HOLES = np.zeros((H, W), bool)
    DONE = np.zeros((H, W), bool)
    PZONE = None
    if a.pp_fill and hole.any(): PPF = load_pp(t)
    if hole.any() and a.bgonly:
        pz = warp_plane(np.ascontiguousarray(MK[t]), Si @ Mi, full, cv2.INTER_LINEAR, cv2.BORDER_REPLICATE) > 90
        kz = int(0.03 * W) | 1
        PZONE = cv2.dilate(pz.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kz, kz))).astype(bool)
    if hole.any():
        stats["frames_with_holes"] += 1
        ys, xs = np.nonzero(hole)                      # each hole pixel belongs to its nearest edge
        near = np.argmin(np.stack([ys, H - 1 - ys, xs, W - 1 - xs]), 0)
        top = ys[near == 0].max() + 1 if (near == 0).any() else 0
        bot = ys[near == 1].min() if (near == 1).any() else H
        lef = xs[near == 2].max() + 1 if (near == 2).any() else 0
        rig = xs[near == 3].min() if (near == 3).any() else W
        ev = lambda x: min(W, (x + 1) // 2 * 2)
        rects = []
        if top: rects.append((0, 0, W, min(H, top + BAND)))
        if bot < H: rects.append((0, max(0, bot - BAND), W, H))
        if lef: rects.append((0, 0, ev(lef + BAND), H))
        if rig < W: rects.append((max(0, rig - BAND) // 2 * 2, 0, W, H))
        Cinv_p = np.linalg.inv(Cm)
        amemo = {}
        for R in rects:
            fill_rect(t, R, Cm, Cinv_p, oY, oU, oV, cur_valid, hole, amemo)
    if a.holes_out:
        # chroma is per pixel pair (4:2:2): a hole must cover whole pairs (+1 px for chroma upsampling), or the
        # fill pixel next to a hole pixel keeps the key's chroma -> 1 px magenta slivers on hole sides
        hp = HOLES[:, 0::2] | HOLES[:, 1::2]
        HOLES = cv2.dilate(np.repeat(hp, 2, axis=1).astype(np.uint8), np.ones((1, 3), np.uint8)).astype(bool)
        cv2.imwrite(f"{a.holes_out}/{t:05d}.png", HOLES.astype(np.uint8) * 255)
    wr.stdin.write(oY.tobytes()); wr.stdin.write(oU.tobytes()); wr.stdin.write(oV.tobytes())
    if (t - start) % 25 == 0:
        el = time.time() - t0; done = t - start + 1
        print(f"frame {t}/{end - 1}  {done / el:.2f} fps  eta {(end - t - 1) * el / done / 60:.1f} min  {dict(stats)}", flush=True)
wr.stdin.close(); wr.wait(); rd.kill()
json.dump(dict(stats), open(a.out + ".stats.json", "w"))
print("done", a.out, dict(stats))
