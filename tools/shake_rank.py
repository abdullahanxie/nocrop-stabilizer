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
shots = [("C0416", "F:/New folder/V1-0060_C0416.mov", 0, 3.36), ("C0415", "F:/New folder/V1-0059_C0415.mov", 0, 3.84),
         ("C0422", "D:/RE/V1-0063_C0422.mov", 0, 5.36), ("C0423", "D:/RE/V1-0064_C0423.mov", 0, 2.88),
         ("C0435", "F:/New folder/V1-0079_C0435.mov", 2.72, 36.04), ("C0438", "F:/New folder/V1-0083_C0438.mov", 2.44, 40.08),
         ("C0445", "D:/RE/a/V1-0087_C0445.mov", 11.72, 47.1), ("C0471", "F:/New folder/V1-0103_C0471.mov", 0, 11.94),
         ("C0476", "F:/New folder/V1-0108_C0476.mov", 1.32, 12.18)]
for name, p, a, b in shots:
    acc = shake(p, a, min(b, a + 12))
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", str(a + 1), "-i", p, "-vf", "scale=320:-1,drawtext=fontfile='C\:/Windows/Fonts/arialbd.ttf':text='" + name + "':x=8:y=8:fontsize=28:fontcolor=yellow:box=1:boxcolor=black@0.6", "-frames:v", "1", f"thumb_{name}.jpg"])
    print(f"{name}: jitter x {acc[0]:5.2f} y {acc[1]:5.2f} px/frame (@480w)  rot {acc[2]:.3f} deg   score {acc[0]+acc[1]+20*acc[2]:5.2f}")
