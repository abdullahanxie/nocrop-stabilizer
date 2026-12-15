"""Remove thin magenta/green chroma lines (key-edge ringing) from 1080 filled frames.
A line = pixels whose chroma spikes towards magenta vs. a 15 px median across the line, forming a thin elongated
component; the band (+ its green partner) gets chroma and luma from that median. Changed frames backed up to filled_premag/.
usage: magclean.py [--dry] SHOT [SHOT...]"""
import sys, os, shutil, numpy as np, cv2
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config
from concurrent.futures import ThreadPoolExecutor
DRY = "--dry" in sys.argv
R = 7
def med1d(x, axis):
    p = [(0, 0)] * 3; p[axis] = (R, R); xp = np.pad(x, p, mode="edge")
    n = x.shape[axis]
    st = np.stack([np.take(xp, range(k, k + n), axis=axis) for k in range(2 * R + 1)])
    return np.median(st, 0)
ZONE = None
def clean(im):
    global ZONE
    if ZONE is None or ZONE.shape != im.shape[:2]:      # fills live at the borders; lines were all within ~360 px
        H, W = im.shape[:2]; ZONE = np.ones((H, W), bool); ZONE[400:H - 400, 400:W - 400] = False
    ycc = cv2.cvtColor(im, cv2.COLOR_BGR2YCrCb).astype(np.float32)
    i16 = im.astype(np.int16); MG = np.minimum(i16[..., 2], i16[..., 0]) - i16[..., 1]
    out = ycc.copy(); fixall = np.zeros(im.shape[:2], bool)
    for axis in (1, 0):                       # axis 1: median along rows -> catches vertical lines; axis 0 -> horizontal
        md = med1d(ycc, axis); d = ycc - md
        spike = (d[..., 1] > 3) & (d[..., 1] + d[..., 2] > 8) & ZONE    # towards magenta (Cr up; Cb up or ringing)
        strong = spike & (d[..., 1] + d[..., 2] > 16) & (MG > 25)        # and really magenta in RGB (min(R,B) - G)
        k, lab, st, _ = cv2.connectedComponentsWithStats(spike.astype(np.uint8), connectivity=8)
        keep = np.zeros(k, bool)
        for j in range(1, k):
            x, y, w, h, a = st[j]
            across, along = (w, h) if axis == 1 else (h, w)
            keep[j] = across <= 6 and along >= 8
        seed = keep[lab] & (cv2.dilate(strong.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0)
        if not seed.any(): continue
        # grow to whole components containing a strong pixel
        ids = np.unique(lab[seed]); comp = np.isin(lab, ids[ids > 0])
        ker = np.ones((1, 7), np.uint8) if axis == 1 else np.ones((7, 1), np.uint8)   # cover the green partner
        band = cv2.dilate(comp.astype(np.uint8), ker).astype(bool) & ~fixall
        out[band] = md[band]; fixall |= band
    if not fixall.any(): return im, 0
    res = cv2.cvtColor(np.clip(out + 0.5, 0, 255).astype(np.uint8), cv2.COLOR_YCrCb2BGR)
    return res, int(fixall.sum())
if __name__ == "__main__":
    for shot in [s for s in sys.argv[1:] if not s.startswith("--")]:
        d = f"{config.WORK}/{shot}/fill1080"; bk = f"{d}/filled_premag"
        src = lambda n: f"{bk}/{n}" if os.path.exists(f"{bk}/{n}") else f"{d}/filled/{n}"   # always clean from the original
        names = sorted(os.listdir(f"{d}/filled"))
        def f(n):
            im = cv2.imread(src(n)); res, c = clean(im)
            if c and not DRY:
                os.makedirs(bk, exist_ok=True)
                if not os.path.exists(f"{bk}/{n}"): shutil.copy2(f"{d}/filled/{n}", f"{bk}/{n}")
                cv2.imwrite(f"{d}/filled/{n}", res)
            return c
        with ThreadPoolExecutor(8) as ex: c = np.array(list(ex.map(f, names)))
        print(shot, "frames cleaned:", int((c > 0).sum()), "px:", int(c.sum()), "worst:", list(np.argsort(-c)[:6]), flush=True)
