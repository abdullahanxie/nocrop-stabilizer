"""Separate background (camera) and subject motion using person masks -> motion2.npz."""
import sys, numpy as np, cv2

OUT = sys.argv[1]
P = np.load(f"{OUT}/proxy.npy")
M = np.load(f"{OUT}/masks.npy")
import os
VALID = np.load(f"{OUT}/valid.npy") if os.path.exists(f"{OUT}/valid.npy") else None  # proxy-res image validity (gyro borders)
N, H, W = P.shape
clahe = cv2.createCLAHE(2.0, (8, 8))
E = np.stack([clahe.apply(f) for f in P])
k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31))
C = np.array([W / 2, H / 2])


def feats(img, mask, n_per_cell=30, gh=6, gw=8):
    pts = []
    for gy in range(gh):
        for gx in range(gw):
            y0, y1 = gy * H // gh, (gy + 1) * H // gh
            x0, x1 = gx * W // gw, (gx + 1) * W // gw
            mm = mask[y0:y1, x0:x1]
            if mm.mean() < 8:
                continue
            c = cv2.goodFeaturesToTrack(img[y0:y1, x0:x1], n_per_cell, 0.005, 6, mask=mm)
            if c is not None:
                pts.append(c.reshape(-1, 2) + [x0, y0])
    return np.concatenate(pts).astype(np.float32) if pts else np.zeros((0, 2), np.float32)


def motion(a, b, p0):
    if len(p0) < 10:
        return None, 0
    p1, st, _ = cv2.calcOpticalFlowPyrLK(a, b, p0, None, winSize=(25, 25), maxLevel=5)
    pr, st2, _ = cv2.calcOpticalFlowPyrLK(b, a, p1, None, winSize=(25, 25), maxLevel=5)
    ok = (st.ravel() == 1) & (st2.ravel() == 1) & (np.linalg.norm(p0 - pr, axis=1) < 1.0)
    if ok.sum() < 10:
        return None, 0
    A, m = cv2.estimateAffinePartial2D(p0[ok], p1[ok], method=cv2.RANSAC, ransacReprojThreshold=2.0,
                                       maxIters=5000, confidence=0.999)
    if A is None:
        return None, 0
    s = np.hypot(A[0, 0], A[1, 0])
    tc = A[:, :2] @ C + A[:, 2] - C
    return np.array([tc[0], tc[1], np.arctan2(A[1, 0], A[0, 0]), np.log(s)]), int(m.sum())


db = np.zeros((N, 4)); df = np.zeros((N, 4)); nb = np.zeros(N); nf = np.zeros(N)
for t in range(1, N):
    person = M[t - 1] > 127
    bg = (~cv2.dilate(person.astype(np.uint8), k).astype(bool)).astype(np.uint8) * 255
    fg = cv2.erode(person.astype(np.uint8), k) * 255
    if VALID is not None:
        vv = cv2.erode(VALID[t - 1].astype(np.uint8), np.ones((15, 15), np.uint8)) & cv2.erode(VALID[t].astype(np.uint8), np.ones((15, 15), np.uint8))
        bg = bg * vv; fg = fg * vv
    rb, nb[t] = motion(E[t - 1], E[t], feats(E[t - 1], bg))
    rf, nf[t] = motion(E[t - 1], E[t], feats(E[t - 1], fg))
    db[t] = rb if rb is not None else (rf if rf is not None else 0)
    df[t] = rf if rf is not None else db[t]
    if t % 100 == 0:
        print(t, "bg", db[t].round(2), int(nb[t]), "fg", df[t].round(2), int(nf[t]))
np.savez(f"{OUT}/motion2.npz", db=db, df=df, nb=nb, nf=nf)
print("weak bg frames", int((nb[1:] < 25).sum()), "weak fg frames", int((nf[1:] < 25).sum()))
for name, d in (("bg", db), ("fg", df)):
    tr = np.cumsum(d, 0)
    print(name, "mean|accel| xy", np.abs(np.diff(tr[:, :2], 2, 0)).mean(0).round(2),
          "rot deg", np.rad2deg(np.abs(np.diff(tr[:, 2], 2)).mean()).round(3))
print("corr of per-frame dx/dy bg vs fg", [round(float(np.corrcoef(db[1:, i], df[1:, i])[0, 1]), 2) for i in (0, 1)])
