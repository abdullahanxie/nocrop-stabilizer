"""Measure how shaky clips are (frame-to-frame jitter of the dominant motion), to decide which shots need stabilising
or to compare before/after.

usage: shake_rank.py VIDEO[@START-END] [VIDEO[@START-END] ...]     (seconds; default: first 12 s)
"""
import sys, subprocess, numpy as np, cv2
W, H = 480, 270
def shake(p, a, b):
    cmd = ["ffmpeg", "-v", "error", "-ss", str(a), "-t", str(b - a), "-i", p, "-vf", f"scale={W}:{H},format=gray", "-f", "rawvideo", "-"]
    f = np.frombuffer(subprocess.run(cmd, capture_output=True).stdout, np.uint8).reshape(-1, H, W)
    d = []
    for i in range(1, len(f)):
        p0 = cv2.goodFeaturesToTrack(f[i-1], 400, 0.01, 6)
        if p0 is None: continue
        p1, st, _ = cv2.calcOpticalFlowPyrLK(f[i-1], f[i], p0, None)
        ok = st.ravel() == 1
        A, _ = cv2.estimateAffinePartial2D(p0[ok], p1[ok], method=cv2.RANSAC)
        if A is not None: d.append([A[0, 2], A[1, 2], np.degrees(np.arctan2(A[1, 0], A[0, 0]))])
    d = np.array(d); acc = np.abs(np.diff(d, axis=0)).mean(0)
    return acc
shots = []
for arg in sys.argv[1:]:
    p, _, rng = arg.partition("@")
    a, b = (float(x) for x in rng.split("-")) if rng else (0.0, 12.0)
    shots.append((p, a, b))
if not shots:
    print(__doc__); sys.exit(0)
res = []
for p, a, b in shots:
    acc = shake(p, a, min(b, a + 12))
    res.append((acc[0] + acc[1] + 20 * acc[2], p, acc))
for score, p, acc in sorted(res, reverse=True):
    print(f"score {score:6.2f}  jitter x {acc[0]:5.2f} y {acc[1]:5.2f} px/frame (@480w)  rot {acc[2]:.3f} deg  {p}")
