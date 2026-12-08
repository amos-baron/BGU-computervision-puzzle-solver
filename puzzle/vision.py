"""Vision pipeline: from a photo of scattered pieces to per-edge descriptors.

Course references (page numbers in the course summary):
  thresholding + histogram valley ........ p.124-126
  connected components, 4/8-neighbourhood  p.172
  shape moments, eigenvalues ............. p.176-181
  contour following ("compass") .......... p.108
  arc-length (unit speed) parameterisation p.82-84
  curvature / corners .................... p.86-89
  Gaussian smoothing ..................... p.63-65
"""
from collections import deque
import numpy as np
from scipy import ndimage   # used only for hole filling / opening (not course material)

N_SAMPLES = 48   # samples per edge descriptor


# ================================================================ 1. segmentation
def background_colour(img):
    """Median colour of the image border (assumed to be table)."""
    border = np.concatenate([img[0], img[-1], img[:, 0], img[:, -1]])
    return np.median(border.astype(float), axis=0)


def gaussian_kernel(sigma):
    r = max(1, int(3 * sigma))
    k = np.exp(-np.arange(-r, r + 1) ** 2 / (2 * sigma ** 2))
    return k / k.sum()


def valley_threshold(values, bins=256):
    """Threshold at the valley between the two dominant hills of the histogram (course p.124-125).
    Falls back to Otsu's method if the histogram has no clear second hill."""
    hist, edges = np.histogram(values, bins=bins, range=(0, values.max() + 1e-6))
    h = np.convolve(hist.astype(float), gaussian_kernel(2.0), mode="same")
    centres = (edges[:-1] + edges[1:]) / 2
    p1 = int(np.argmax(h))                                  # background hill (largest)
    far = np.abs(np.arange(bins) - p1) > bins * 0.08
    if far.any() and h[far].max() > 0:
        # second hill: tallest bin weighted by its distance from the first hill, so a real separate
        # hill wins over a bump on the first hill's shoulder
        p2 = int(np.argmax(np.where(far, h * np.abs(np.arange(bins) - p1), -1)))
        a, b = sorted((p1, p2))
        v = a + int(np.argmin(h[a:b + 1]))
        return centres[v], dict(hist=h, centres=centres, peaks=(p1, p2), valley=v)
    # Otsu fallback
    w = np.cumsum(hist); mu = np.cumsum(hist * centres); tot = w[-1]
    between = (mu[-1] * w / tot - mu) ** 2 / (w * (tot - w) + 1e-9)
    v = int(np.argmax(between))
    return centres[v], dict(hist=h, centres=centres, peaks=(p1, p1), valley=v)


def connected_components(mask, connectivity=8):
    """Label connected components with BFS flood fill (course p.172)."""
    H, W = mask.shape
    lab = -np.ones((H, W), int)
    nbrs = [(-1, 0), (1, 0), (0, -1), (0, 1)]
    if connectivity == 8:
        nbrs += [(-1, -1), (-1, 1), (1, -1), (1, 1)]
    comps = []
    ys, xs = np.nonzero(mask)
    for y0, x0 in zip(ys, xs):
        if lab[y0, x0] >= 0:
            continue
        cid = len(comps)
        lab[y0, x0] = cid
        q = deque([(y0, x0)])
        pix = []
        while q:
            y, x = q.popleft()
            pix.append((y, x))
            for dy, dx in nbrs:
                yy, xx = y + dy, x + dx
                if 0 <= yy < H and 0 <= xx < W and mask[yy, xx] and lab[yy, xx] < 0:
                    lab[yy, xx] = cid
                    q.append((yy, xx))
        comps.append(np.array(pix))
    return lab, comps


def background_surface(img, table, step=4):
    """Table colour as a smooth function of position: per channel, a cubic in (x, y) fitted by
    least squares to the pixels currently believed to be table. Handles gradients and uneven lighting."""
    H, W = img.shape[:2]
    ys, xs = np.mgrid[0:H:step, 0:W:step]
    m = table[::step, ::step]
    def basis(x, y):
        x, y = x / W - 0.5, y / H - 0.5
        return np.stack([x ** i * y ** j for i in range(4) for j in range(4 - i)], -1)   # cubic
    A = basis(xs[m].astype(float), ys[m].astype(float))
    coef, *_ = np.linalg.lstsq(A, img[::step, ::step][m].astype(float), rcond=None)
    Y, X = np.mgrid[0:H, 0:W].astype(float)
    return basis(X, Y) @ coef                                  # H x W x 3


def segment(img, min_area_frac=0.25, refits=3):
    """Pieces vs. table. Returns label image (-1 = table) and info.
    The table colour starts as the median of the image border; then a smooth colour surface is
    fitted to the pixels classified as table and the threshold is redone (a few rounds), so a
    gradient or uneven light on the table is not mistaken for pieces."""
    bg = background_colour(img)
    dist = np.linalg.norm(img.astype(float) - bg, axis=2)
    thr, hinfo = valley_threshold(dist.ravel())
    for _ in range(refits):
        table = dist <= min(thr, np.percentile(dist, 50))       # confident table pixels only
        if table.sum() < 100:
            break
        bg = background_surface(img, table)
        dist = np.linalg.norm(img.astype(float) - bg, axis=2)
        thr, hinfo = valley_threshold(dist.ravel())
    fg = dist > thr
    # clean-up (not course material): remove specks, fill holes inside pieces
    fg = ndimage.binary_opening(fg, iterations=1)
    fg = ndimage.binary_fill_holes(fg)
    lab, comps = connected_components(fg)
    areas = np.array([len(c) for c in comps])
    keep = [i for i, a in enumerate(areas) if a > min_area_frac * np.median(areas[areas > areas.max() * 0.1])]
    remap = -np.ones(len(comps) + 1, int)
    for new, old in enumerate(keep):
        remap[old] = new
    lab = np.where(lab >= 0, remap[lab], -1)
    return lab, dict(bg=bg, dist=dist, threshold=thr, hist=hinfo, n=len(keep))


# ================================================================ 2. moments
def moments(mask_pixels):
    """Area, centroid, orientation, eccentricity from central moments (course p.176-181)."""
    y = mask_pixels[:, 0].astype(float); x = mask_pixels[:, 1].astype(float)
    m00 = len(x)
    cx, cy = x.mean(), y.mean()
    mu20, mu02, mu11 = ((x - cx) ** 2).mean(), ((y - cy) ** 2).mean(), ((x - cx) * (y - cy)).mean()
    C = np.array([[mu20, mu11], [mu11, mu02]])
    ev, evec = np.linalg.eigh(C)
    l2, l1 = ev
    return dict(area=m00, cx=cx, cy=cy, orientation=np.arctan2(evec[1, 1], evec[0, 1]),
                eccentricity=float(np.sqrt(1 - l2 / l1)) if l1 > 0 else 0.0)


# ================================================================ 3. contour
DIRS = [(1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1), (0, -1), (1, -1)]   # (dx,dy), clockwise on screen


def trace_boundary(mask):
    """Moore-neighbour tracing (the 'compass' walk, course p.108). Returns ordered (x,y) boundary pixels."""
    H, W = mask.shape
    ys, xs = np.nonzero(mask)
    i = np.lexsort((xs, ys))[0]
    x, y = xs[i], ys[i]                       # top-most, then left-most pixel
    start = (x, y)
    pts = [start]
    d = 6                                     # pretend we arrived moving up
    for _ in range(8 * mask.sum() + 10):
        for t in range(8):
            nd = (d + 6 + t) % 8
            nx, ny = x + DIRS[nd][0], y + DIRS[nd][1]
            if 0 <= nx < W and 0 <= ny < H and mask[ny, nx]:
                x, y, d = nx, ny, nd
                break
        else:
            break
        if (x, y) == start:
            break
        pts.append((x, y))
    return np.array(pts, float)


def smooth_closed(pts, sigma):
    k = gaussian_kernel(sigma)
    r = len(k) // 2
    ext = np.vstack([pts[-r:], pts, pts[:r]])
    return np.c_[np.convolve(ext[:, 0], k, "valid"), np.convolve(ext[:, 1], k, "valid")]


def resample_arclength(pts, step=1.0, closed=True):
    """Re-parameterise a curve to unit speed: equal arc length between samples (course p.82-84)."""
    P = np.vstack([pts, pts[:1]]) if closed else pts
    seg = np.hypot(*np.diff(P, axis=0).T)
    s = np.r_[0, np.cumsum(seg)]
    if closed:
        n = max(8, int(round(s[-1] / step)))
        t = np.linspace(0, s[-1], n, endpoint=False)
    else:
        t = np.linspace(0, s[-1], int(step)) if step > 1 else s
    return np.c_[np.interp(t, s, P[:, 0]), np.interp(t, s, P[:, 1])], s[-1]


def signed_area(C):
    x, y = C[:, 0], C[:, 1]
    return 0.5 * np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y)


# ================================================================ 4. corners via curvature
def turning_angle(C, k):
    """Angle (deg) between the chords to the points k samples back and k samples ahead.
    A discrete, scale-k estimate of curvature: 180 = straight, 90 = right-angle corner."""
    a = np.roll(C, k, axis=0) - C
    b = np.roll(C, -k, axis=0) - C
    cos = (a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) + 1e-9)
    return np.degrees(np.arccos(np.clip(cos, -1, 1)))


def straightness(C, k):
    """Max distance of the k samples on each side from their chord (0 = perfectly straight)."""
    n = len(C)
    out = np.zeros(n)
    idx = np.arange(n)
    for side in (-1, 1):
        A = C
        B = C[(idx + side * k) % n]
        AB = B - A
        L = np.linalg.norm(AB, axis=1) + 1e-9
        mx = np.zeros(n)
        for m in range(1, k):
            P = C[(idx + side * m) % n]
            d = np.abs(AB[:, 0] * (A[:, 1] - P[:, 1]) - (A[:, 0] - P[:, 0]) * AB[:, 1]) / L
            mx = np.maximum(mx, d)
        out += mx
    return out


SMOOTH_DEG = 150   # small-scale turning angle above which the contour counts as "smooth" (no corner, no tab neck)


def smooth_stretch(a_small, i0, i1, trim):
    """True if the contour from i0 to i1 (clockwise) has no sharp turn: a straight or gently curved
    border side. Tab/blank edges always contain sharp turns at their necks. The ends are trimmed
    because the corners themselves are sharp."""
    n = len(a_small)
    m = (i1 - i0) % n
    if m <= 2 * trim:
        return False
    idx = (i0 + np.arange(trim, m - trim)) % n
    return bool(a_small[idx].min() > SMOOTH_DEG)


def straight_frame(C, ang):
    """Axes e1, e2 and centre of a piece from the straight parts of its contour. The straight
    stretches of all four sides run at one angle modulo 90 deg, so the mean of exp(4i*phi) over
    locally straight points (turning angle > 170 deg) gives the orientation; tabs and blanks curve
    and add little. The centre is the middle of the straight points' extent along each axis."""
    t = np.roll(C, -2, 0) - np.roll(C, 2, 0)
    phi = np.arctan2(t[:, 1], t[:, 0])
    w = ang > 170
    if w.sum() < 8:
        w = np.ones(len(C), bool)
    th = np.angle(np.exp(4j * phi[w]).sum()) / 4
    e1, e2 = np.array([np.cos(th), np.sin(th)]), np.array([-np.sin(th), np.cos(th)])
    P = C[w]
    mid = lambda v: (np.percentile(v, 2) + np.percentile(v, 98)) / 2
    return e1, e2, mid(P @ e1) * e1 + mid(P @ e2) * e2


def diagonal_corners(C, S, ang, cand):
    """Each corner = the contour point reaching furthest along one of the piece's diagonals.
    Tabs sit near the middle of a side and point along the side's normal, so they reach less far
    along a diagonal than the corner; rounded corners and blanks next to a corner do not matter.
    Among points within 0.08*S of the furthest reach, a candidate corner (sharp, convex, straight
    on both sides) is preferred, so a big tab close to a corner does not win."""
    e1, e2, ctr = straight_frame(C, ang)
    q = []
    for a in (1, -1):
        for b in (1, -1):
            proj = (C - ctr) @ ((a * e1 + b * e2) / np.sqrt(2))
            good = cand[proj[cand] > proj.max() - 0.08 * S]
            q.append(int(good[np.argmax(proj[good])]) if len(good) else int(np.argmax(proj)))
    q = sorted(q)
    return q if len(set(q)) == 4 else None


def edges_plausibility(C, q, S, a_small, trim):
    """How much the 4 edges cut at corners q look like real jigsaw edges (lower = better):
    each edge is either smooth (a border side) or ONE clean tab or blank (bulging one way only),
    and the four edges have similar lengths. Wrong corners produce half tabs and lopsided sides."""
    n = len(C)
    segs = [C[(q[e] + np.arange((q[(e + 1) % 4] - q[e]) % n + 1)) % n] for e in range(4)]
    lens = np.array([np.linalg.norm(g[-1] - g[0]) for g in segs])
    if lens.min() < 1e-6:
        return np.inf
    med = np.median(lens)
    pen = 4 * np.abs(np.log(lens / med)).mean()
    for e, seg in enumerate(segs):
        A, B, L = seg[0], seg[-1], lens[e]
        if smooth_stretch(a_small, q[e], q[(e + 1) % 4], trim):
            if L < 0.7 * med:              # a border side is a full side, not a sliver cut off at a neck
                pen += 3.0
            continue
        ex = (B - A) / L
        v = ((seg - A) @ np.array([ex[1], -ex[0]])) / S
        inner = v[int(0.1 * len(v)):max(int(0.9 * len(v)), int(0.1 * len(v)) + 1)]
        main, other = max(inner.max(), -inner.min()), min(inner.max(), -inner.min())
        pen += max(0.0, other - 0.05) / 0.05 + max(0.0, 0.2 - main) / 0.05
    return pen


def find_corners(C, S, centre=None):
    """Corners of a piece: ~90 deg turn with straight contour on both sides, then either
      - 3 corners + one long smooth arc (corner piece of a round/oval puzzle, where the outer
        border replaces two sides); a virtual 4th corner is put where the two missing sides would meet, or
      - the 4-subset forming the most square quadrilateral, cross-checked against the diagonal rule
        (diagonal_corners); the set whose edges look more like real jigsaw edges is kept
        (edges_plausibility).
    Returns (contour indices of 4 corners, info); info['corner_pts'] holds their (x, y), which
    differ from the contour only for the virtual corner."""
    n = len(C)
    k = max(4, int(round(0.10 * S)))
    ks = max(3, int(round(0.05 * S)))
    ang = turning_angle(C, k)
    a_small = turning_angle(C, ks)
    st = straightness(C, k)
    k2 = max(k + 1, int(round(0.20 * S)))
    st2 = straightness(C, k2)   # a real corner is straight further out; a tab neck is not
    info = dict(angle=ang, straight=st, angle_small=a_small, ks=ks)
    back, ahead = np.roll(C, k, 0) - C, np.roll(C, -k, 0) - C
    convex = back[:, 0] * ahead[:, 1] - back[:, 1] * ahead[:, 0] < 0     # a corner turns inward; the base of a tab turns outward
    ok = (ang > 55) & (ang < 140) & convex & (st < 0.09 * S) & (st2 < 0.045 * S)
    score = np.abs(ang - 90) / 30 + st / (0.03 * S) + st2 / (0.015 * S)
    cand = sorted(np.nonzero(ok)[0], key=lambda i: score[i])
    sel = []
    for i in cand:                                       # non-maximum suppression along the contour
        if all(min(abs(i - j), n - abs(i - j)) > 0.2 * S for j in sel):
            sel.append(i)
    sel = sel[:14]
    from itertools import combinations
    trim = 2 * ks

    # --- corner piece of a round puzzle: B -> C, C ~> A (smooth arc), A -> B
    best3, bs3 = None, -1e9
    for comb in combinations(sel, 3):
        q = sorted(comb)
        for j in range(3):
            c_, a_, b_ = q[j], q[(j + 1) % 3], q[(j + 2) % 3]      # arc runs from c_ to a_ (clockwise)
            if not smooth_stretch(a_small, c_, a_, trim):
                continue
            if smooth_stretch(a_small, a_, b_, trim) or smooth_stretch(a_small, b_, c_, trim):
                continue                                            # the two real sides must carry tabs/blanks
            A, B, Cc = C[a_], C[b_], C[c_]
            ab, cb = np.linalg.norm(A - B), np.linalg.norm(Cc - B)
            cosB = np.dot(A - B, Cc - B) / (ab * cb + 1e-9)
            angB = np.degrees(np.arccos(np.clip(cosB, -1, 1)))
            if not (65 < angB < 115) or not (0.6 < ab / cb < 1.6) or min(ab, cb) < 0.5 * S:
                continue
            ac = np.linalg.norm(A - Cc)                             # the arc replaces two sides: A, B, C ~ right triangle
            if not (0.8 < ac / np.hypot(ab, cb) < 1.25) or ac < 1.15 * max(ab, cb):
                continue
            s3 = -np.abs(angB - 90) / 15 - abs(np.log(ab / cb)) - 0.05 * (score[a_] + score[b_] + score[c_])
            if s3 > bs3:
                bs3, best3 = s3, (a_, b_, c_)
    if best3 is not None:
        a_, b_, c_ = best3
        D = C[a_] + C[c_] - C[b_]                                   # where the missing sides would meet
        m = (a_ - c_) % n
        arc = (c_ + np.arange(m + 1)) % n
        v = int(arc[np.argmin(np.linalg.norm(C[arc] - D, axis=1))])   # split the arc nearest to D
        q = sorted([a_, b_, c_, v])
        pts = C[q].copy()
        pts[q.index(v)] = D
        info.update(corner_pts=pts, virtual=q.index(v))
        return q, info

    if len(sel) < 4:
        diag = diagonal_corners(C, S, ang, np.nonzero(ok)[0])
        if diag is None:
            return None, info
        info.update(corner_pts=C[diag].copy(), virtual=None)
        return diag, info
    best, bs = None, -1e9
    for comb in combinations(sel, 4):
        q = sorted(comb)
        Q = C[q]
        sides = np.linalg.norm(np.roll(Q, -1, 0) - Q, axis=1)
        mean = sides.mean()
        sq = abs(signed_area(Q)) / mean ** 2 - 2 * sides.std() / mean - 0.05 * sum(score[i] for i in q)
        sq -= 2 * np.abs(sides - S).mean() / S                       # sides should be ~ one piece size
        a_ = np.roll(Q, 1, 0) - Q; b_ = np.roll(Q, -1, 0) - Q          # quadrilateral angles ~ 90 deg
        qang = np.degrees(np.arccos(np.clip((a_ * b_).sum(1) / (np.linalg.norm(a_, axis=1) * np.linalg.norm(b_, axis=1)), -1, 1)))
        sq -= np.abs(qang - 90).mean() / 15
        if centre is not None:                                          # corners ~ S/sqrt(2) from the centroid
            sq -= 2 * np.abs(np.linalg.norm(Q - centre, axis=1) - S / np.sqrt(2)).mean() / S
        # leaving a real corner, the contour heads toward the neighbouring corners; at a tab neck
        # it heads into the tab instead
        dev = []
        for t, i in enumerate(q):
            for step, other in ((k2, Q[(t + 1) % 4]), (-k2, Q[t - 1])):
                u, w = C[(i + step) % n] - C[i], other - C[i]
                dev.append(np.degrees(np.arccos(np.clip(np.dot(u, w) / (np.linalg.norm(u) * np.linalg.norm(w) + 1e-9), -1, 1))))
        sq -= np.mean(dev) / 15
        if sq > bs:
            bs, best = sq, q
    # second opinion: the diagonal rule. Keep whichever corner set gives more plausible edges.
    diag = diagonal_corners(C, S, ang, np.nonzero(ok)[0])
    if diag is not None and diag != best:
        p_best = edges_plausibility(C, best, S, a_small, trim)
        p_diag = edges_plausibility(C, diag, S, a_small, trim)
        info.update(plausibility=(p_best, p_diag))
        if p_diag < p_best:
            best = diag
    info.update(corner_pts=C[best].copy(), virtual=None)
    return best, info


# ================================================================ 5. edges and descriptors
def describe_edge(C, i0, i1, S, img, lab, pid, smooth=None):
    """Shape and colour descriptor of the contour stretch from corner i0 to corner i1.
    Shape: the stretch in a canonical frame (A at origin, B on +x axis, +y = outward),
    re-sampled by arc length -> works for tabs with necks. Colour: strip just inside the edge.
    smooth: the stretch has no sharp turn -> a border side (flat), even if it is curved
    (round/oval puzzles), however far it bulges."""
    n = len(C)
    m = (i1 - i0) % n
    seg = C[(i0 + np.arange(m + 1)) % n]
    A, B = seg[0], seg[-1]
    ex = (B - A) / np.linalg.norm(B - A)
    ey_out = np.array([ex[1], -ex[0]])       # contour is clockwise on screen -> outside is to the left
    L = np.linalg.norm(B - A)
    local = np.c_[(seg - A) @ ex, (seg - A) @ ey_out] / S
    res, _ = resample_arclength(local, step=N_SAMPLES, closed=False)
    v = res[:, 1]
    inner = v[int(0.1 * N_SAMPLES):int(0.9 * N_SAMPLES)]
    if smooth:
        typ = 0
    elif smooth is None:
        typ = 1 if inner.max() > 0.1 else (-1 if inner.min() < -0.1 else 0)   # 1 tab, -1 blank, 0 flat
    else:                                       # has a neck: tab or blank, whichever bulge is larger
        typ = 1 if inner.max() >= -inner.min() else -1
    # colour strip, sampled along the local inward normal
    segr, _ = resample_arclength(seg, step=N_SAMPLES, closed=False)
    tang = np.gradient(segr, axis=0)
    tang /= np.linalg.norm(tang, axis=1, keepdims=True) + 1e-9
    inward = np.c_[-tang[:, 1], tang[:, 0]]
    H, W = lab.shape
    cols = np.zeros((N_SAMPLES, 3))
    for t in range(N_SAMPLES):
        acc, cnt = np.zeros(3), 0
        for d in (3.0, 4.0, 5.0):
            x, y = np.round(segr[t] + d * inward[t]).astype(int)
            if 0 <= x < W and 0 <= y < H and lab[y, x] == pid:
                acc += img[y, x]; cnt += 1
        cols[t] = acc / cnt if cnt else np.nan
    # fill gaps in the strip from neighbours
    bad = np.isnan(cols[:, 0])
    if bad.all():
        cols[:] = 0
    elif bad.any():
        idx = np.arange(N_SAMPLES)
        for c in range(3):
            cols[bad, c] = np.interp(idx[bad], idx[~bad], cols[~bad, c])
    return dict(type=typ, shape=res, colour=cols, length=L / S, A=A, B=B, pts=seg)


def analyse(img, lab, seg_info):
    """Per piece: moments, contour, corners, 4 edge descriptors."""
    n = seg_info["n"]
    areas = np.array([(lab == i).sum() for i in range(n)])
    S = float(np.sqrt(np.median(areas)))
    pieces = []
    for pid in range(n):
        mask = lab == pid
        pix = np.argwhere(mask)
        mom = moments(pix)
        raw = trace_boundary(mask)
        C = smooth_closed(raw, 1.2)
        C, perim = resample_arclength(C, 1.0)
        if signed_area(C) < 0:          # make clockwise on screen (y down)
            C = C[::-1]
        q, cinfo = find_corners(C, S, np.array([mom['cx'], mom['cy']]))
        pc = dict(id=pid, moments=mom, contour=C, corners=q, ok=q is not None, edges=[],
                  corner_pts=cinfo.get("corner_pts"), virtual=cinfo.get("virtual"))
        if q is not None:
            trim = 2 * cinfo["ks"]
            for e in range(4):
                a, b = q[e], q[(e + 1) % 4]
                virt = cinfo["virtual"] is not None and cinfo["virtual"] in (e, (e + 1) % 4)
                sm = virt or smooth_stretch(cinfo["angle_small"], a, b, trim)
                pc["edges"].append(describe_edge(C, a, b, S, img, lab, pid, smooth=sm))
        pieces.append(pc)
    return pieces, S
