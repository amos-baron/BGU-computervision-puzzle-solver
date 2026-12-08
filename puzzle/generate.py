"""Synthetic jigsaw puzzles with ground truth.

Draws a picture, cuts it into pieces with classic "keyhole" tabs (a neck and
a round head), scatters and rotates the pieces on a table and renders a photo.
Everything returned in `truth` is only used for evaluation, never by the solver.
"""
import numpy as np
from matplotlib.path import Path


# ---------------------------------------------------------------- picture
def scene(W, H, rng):
    """Procedural landscape: sky gradient, sun, three mountain ridges, lake, balloons."""
    y, x = np.mgrid[0:H, 0:W].astype(float)
    t = y / H
    hue = rng.random()
    img = np.stack([40 + 200 * t * (0.6 + 0.4 * hue), 90 + 110 * t, 200 - 60 * t], -1)
    sx, sy, sr = (0.2 + 0.6 * rng.random()) * W, (0.15 + 0.15 * rng.random()) * H, 0.08 * min(W, H) + 6
    d = np.hypot(x - sx, y - sy)
    glow = (np.exp(-(d - sr) / 40) * 0.6)[..., None]
    img = img + glow * (np.array([255, 200, 120]) - img)
    img[d < sr] = [255, 235, 150]
    cols = [[120, 90, 150], [90, 105, 80], [150, 140, 80]]
    for i, base in enumerate([0.42, 0.55, 0.66]):
        a = (0.03 + 0.06 * rng.random(3)) * H
        f = np.array([1 + 2 * rng.random(), 3 + 3 * rng.random(), 7 + 5 * rng.random()])
        ph = 6 * rng.random(3)
        ridge = base * H - sum(a[j] * np.sin(2 * np.pi * f[j] * x / W + ph[j]) for j in range(3))
        m = y > ridge
        shade = 0.85 + 0.15 * np.sin(x * 0.15 + y * 0.05)
        col = np.array(cols[i])[None, None, :] * shade[..., None] + ((y - ridge) * 0.15)[..., None]
        img[m] = col[m]
    lake = 0.8 * H
    m = y > lake
    ref = 0.55 + 0.1 * np.sin(y * 0.9 + x * 0.05)
    img[m] = np.stack([30 + 60 * ref, 80 + 70 * ref, 140 + 60 * ref], -1)[m]
    palette = [[230, 60, 70], [250, 200, 40], [60, 200, 120], [240, 120, 200], [255, 255, 255], [80, 140, 255], [255, 140, 40]]
    for k in range(7):
        bx, by, br = rng.random() * W, rng.random() * 0.45 * H, 6 + 12 * rng.random()
        dd = np.hypot(x - bx, (y - by) * 0.85)
        inside = dd < br
        img[inside] = (np.array(palette[k])[None, :] * (1 - 0.35 * dd[inside] / br)[:, None])
        string = (np.abs(x - bx) < 0.8) & (y > by + br) & (y < by + 2.2 * br)
        img[string] = [60, 50, 40]
    return np.clip(img, 0, 255)


# ---------------------------------------------------------------- piece shapes
def tab_profile(rng, n=48):
    """One edge in a local frame: u in [0,1] along the edge, v = bulge (in units of S).
    Shape: straight base, narrow neck, round head (so v is NOT a function of u)."""
    c = 0.42 + 0.16 * rng.random()          # tab centre along the edge
    r = 0.10 + 0.03 * rng.random()          # head radius
    h = 0.20 + 0.06 * rng.random()          # height of the head centre
    nw = r * (0.55 + 0.15 * rng.random())   # half-width of the neck
    skew = (rng.random() - 0.5) * 0.04
    pts = [(0.0, 0.0)]
    pts += [(u, 0.0) for u in np.linspace(0.05, c - nw - 0.04, 4)]
    pts += [(c - nw - 0.01, 0.03), (c - nw, 0.08)]
    a0, a1 = np.pi + np.arccos(min(0.99, nw / r)) * 0.9, -np.arccos(min(0.99, nw / r)) * 0.9
    for a in np.linspace(a0, a1, 22):      # head: clockwise over the top
        pts.append((c + skew + r * np.cos(a), h + r * np.sin(a)))
    pts += [(c + nw, 0.08), (c + nw + 0.01, 0.03)]
    pts += [(u, 0.0) for u in np.linspace(c + nw + 0.04, 0.95, 4)]
    pts.append((1.0, 0.0))
    return np.array(pts)


def flat_profile():
    return np.array([(u, 0.0) for u in np.linspace(0, 1, 8)])


def cut(rows, cols, S, rng):
    """Return piece outlines (clockwise on screen, y down) in source-image coordinates."""
    Hs = [[(tab_profile(rng), 1 if rng.random() < 0.5 else -1) for _ in range(cols)] for _ in range(rows - 1)]
    Vs = [[(tab_profile(rng), 1 if rng.random() < 0.5 else -1) for _ in range(cols - 1)] for _ in range(rows)]

    def h_edge(i, j):   # between row i and i+1, left -> right, +v bulges downward
        prof, s = Hs[i][j]
        return np.c_[j * S + prof[:, 0] * S, (i + 1) * S + s * prof[:, 1] * S]

    def v_edge(i, j):   # between col j and j+1, top -> bottom, +v bulges right
        prof, s = Vs[i][j]
        return np.c_[(j + 1) * S + s * prof[:, 1] * S, i * S + prof[:, 0] * S]

    def straight(p0, p1):
        f = flat_profile()[:, 0][:, None]
        return np.asarray(p0) + f * (np.asarray(p1) - np.asarray(p0))

    pieces = []
    for i in range(rows):
        for j in range(cols):
            x0, y0, x1, y1 = j * S, i * S, (j + 1) * S, (i + 1) * S
            top = h_edge(i - 1, j) if i > 0 else straight((x0, y0), (x1, y0))
            right = v_edge(i, j) if j < cols - 1 else straight((x1, y0), (x1, y1))
            bottom = h_edge(i, j)[::-1] if i < rows - 1 else straight((x1, y1), (x0, y1))
            left = v_edge(i, j - 1)[::-1] if j > 0 else straight((x0, y1), (x0, y0))
            poly = np.vstack([top[:-1], right[:-1], bottom[:-1], left[:-1]])
            pieces.append({"id": len(pieces), "row": i, "col": j, "poly": poly})
    return pieces


# ---------------------------------------------------------------- photo
def make_photo(rows=4, cols=5, S=48, seed=1, rotate=True, noise=6.0, bg=(14, 16, 20)):
    """Render a photo of scattered pieces. Returns (photo uint8 HxWx3, truth dict)."""
    rng = np.random.default_rng(seed)
    W, H = cols * S, rows * S
    src = scene(W, H, rng)
    pieces = cut(rows, cols, S, rng)
    n = len(pieces)
    cell = int(round(S * 2.3))
    gc = int(np.ceil(np.sqrt(n * 1.4)))
    gr = int(np.ceil(n / gc))
    TW, TH = gc * cell, gr * cell
    yy, xx = np.mgrid[0:TH, 0:TW]
    tex = 4 * np.sin((yy * TW + xx) * 0.37)
    img = np.array(bg, float)[None, None, :] + (tex + noise * 0.6 * rng.standard_normal((TH, TW)))[..., None]
    label = -np.ones((TH, TW), int)
    slots = rng.permutation(gc * gr)
    for idx, p in enumerate(pieces):
        gx, gy = slots[idx] % gc, slots[idx] // gc
        th = rng.random() * 2 * np.pi if rotate else (rng.random() - 0.5) * 0.12
        cx = (gx + 0.5) * cell + (rng.random() - 0.5) * 0.15 * S
        cy = (gy + 0.5) * cell + (rng.random() - 0.5) * 0.15 * S
        pc = np.array([(p["col"] + 0.5) * S, (p["row"] + 0.5) * S])
        c, s = np.cos(th), np.sin(th)
        R = np.array([[c, -s], [s, c]])
        poly_t = (p["poly"] - pc) @ R.T + [cx, cy]
        x0, y0 = np.floor(poly_t.min(0)).astype(int)
        x1, y1 = np.ceil(poly_t.max(0)).astype(int) + 1
        x0, y0, x1, y1 = max(0, x0), max(0, y0), min(TW, x1), min(TH, y1)
        gy_, gx_ = np.mgrid[y0:y1, x0:x1]
        q = np.c_[gx_.ravel() + 0.5, gy_.ravel() + 0.5]
        inside = Path(poly_t).contains_points(q)
        q = q[inside]
        srcp = (q - [cx, cy]) @ R + pc               # inverse rotation
        ix = np.clip(srcp[:, 0].astype(int), 0, W - 1)
        iy = np.clip(srcp[:, 1].astype(int), 0, H - 1)
        bright = 1 + (rng.random() - 0.5) * 0.08
        X, Y = q[:, 0].astype(int), q[:, 1].astype(int)
        img[Y, X] = src[iy, ix] * bright + noise * rng.standard_normal((len(q), 3))
        label[Y, X] = p["id"]
        p.update(theta=th, center_table=(cx, cy))
    truth = {"rows": rows, "cols": cols, "S": S, "label": label, "pieces": pieces, "source": src.astype(np.uint8)}
    return np.clip(img, 0, 255).astype(np.uint8), truth
