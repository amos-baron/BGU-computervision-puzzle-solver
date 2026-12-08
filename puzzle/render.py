"""Figures for every pipeline stage."""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection

TYPE_COLOUR = {1: "#ff8a3d", -1: "#3fb6d3", 0: "#b0b6bb"}
TYPE_NAME = {1: "tab", -1: "blank", 0: "flat"}


def _save(fig, path):
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)


def segmentation(img, lab, info, path):
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.8), gridspec_kw=dict(width_ratios=[1, 1.5]))
    h = info["hist"]
    ax[0].plot(h["centres"], h["hist"], color="k")
    ax[0].axvline(info["threshold"], color="#d9481f", lw=2, label=f"threshold = {info['threshold']:.1f}")
    for p in h["peaks"]:
        ax[0].axvline(h["centres"][p], color="#1f6f86", ls="--", lw=1)
    ax[0].set(title="Histogram of colour distance from the table", xlabel="distance", ylabel="pixels (smoothed)")
    ax[0].set_yscale("log"); ax[0].legend()
    rng = np.random.default_rng(0)
    pal = rng.uniform(60, 255, (lab.max() + 2, 3))
    over = img.astype(float) * 0.35
    m = lab >= 0
    over[m] += 0.65 * pal[lab[m]]
    ax[1].imshow(over.astype(np.uint8)); ax[1].set_title(f"{info['n']} connected components"); ax[1].axis("off")
    _save(fig, path)


def contours(img, pieces, path):
    fig, ax = plt.subplots(figsize=(11, 11 * img.shape[0] / img.shape[1]))
    ax.imshow(img); ax.axis("off")
    for p in pieces:
        if not p["ok"]:
            C = p["contour"]; ax.plot(C[:, 0], C[:, 1], color="red", lw=1)
            ax.text(p["moments"]["cx"], p["moments"]["cy"], "?", color="red", fontsize=14)
            continue
        for e in p["edges"]:
            ax.plot(e["pts"][:, 0], e["pts"][:, 1], color=TYPE_COLOUR[e["type"]], lw=2.2)
        Q = p["corner_pts"]
        ax.scatter(Q[:, 0], Q[:, 1], c="#ffd34d", s=22, zorder=3)
        ax.text(p["moments"]["cx"], p["moments"]["cy"], str(p["id"]), color="w", ha="center", va="center", fontsize=8)
    ax.set_xlim(0, img.shape[1]); ax.set_ylim(img.shape[0], 0)
    ax.set_title("Contours, corners (yellow; outside the piece = virtual corner of a round piece), edges: tab (orange) / blank (blue) / flat (grey)", fontsize=9)
    _save(fig, path)


def curvature(piece, S, path):
    from .vision import turning_angle, straightness
    C = piece["contour"]
    k = max(4, int(round(0.10 * S)))
    ang, st = turning_angle(C, k), straightness(C, k)
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.5), gridspec_kw=dict(width_ratios=[1, 2]))
    pts = C.reshape(-1, 1, 2); segs = np.concatenate([pts[:-1], pts[1:]], 1)
    lc = LineCollection(segs, cmap="viridis_r", array=ang[:-1], lw=3)
    ax[0].add_collection(lc); ax[0].autoscale(); ax[0].invert_yaxis(); ax[0].set_aspect("equal"); ax[0].axis("off")
    if piece["ok"]:
        Q = piece["corner_pts"]; ax[0].scatter(Q[:, 0], Q[:, 1], c="red", s=40, zorder=3)
    ax[0].set_title(f"Piece {piece['id']}: contour coloured by turning angle")
    s = np.arange(len(C))
    ax[1].plot(s, ang, color="k", lw=1, label="turning angle at scale k (180 = straight)")
    ax[1].axhspan(55, 125, color="#1f6f86", alpha=0.08, label="corner band (55-125 deg)")
    ax2 = ax[1].twinx(); ax2.plot(s, st / S, color="#d9481f", lw=1, alpha=0.7); ax2.set_ylabel("non-straightness / S", color="#d9481f")
    if piece["ok"]:
        for q in piece["corners"]:
            ax[1].axvline(q, color="red", lw=1.5)
    ax[1].set(xlabel="arc length (px)", ylabel="degrees", title="Curvature along the contour; red = chosen corners")
    ax[1].legend(loc="lower right", fontsize=8)
    _save(fig, path)


def edge_profiles(piece, path):
    fig, axs = plt.subplots(4, 1, figsize=(8, 7.5), sharex=True)
    for e, ax in zip(piece["edges"], axs):
        sh = e["shape"]
        ax.plot(sh[:, 0], sh[:, 1], color=TYPE_COLOUR[e["type"]], lw=2.5)
        ax.axhline(0, color="k", lw=0.5)
        ax.set_aspect("equal"); ax.set_ylim(-0.5, 0.5)
        ax.imshow(np.clip(e["colour"][None], 0, 255).astype(np.uint8), extent=(0, e["length"], -0.48, -0.40), aspect="auto")
        ax.set_ylabel(TYPE_NAME[e["type"]])
    axs[0].set_title(f"Piece {piece['id']}: edge shapes in the canonical frame (units of S) + colour strip")
    axs[-1].set_xlabel("along the edge")
    _save(fig, path)


def _resample(P, n):
    """n points evenly spaced by arc length along the polyline P."""
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
    t = np.linspace(0, d[-1], n)
    return np.c_[np.interp(t, d, P[:, 0]), np.interp(t, d, P[:, 1])]


def _rigid(src, tgt, w=None):
    """Weighted least-squares rotation + translation (Kabsch) with tgt ~ src @ M.T + t."""
    w = np.ones(len(src)) if w is None else w
    ms = (w[:, None] * src).sum(0) / w.sum()
    mt = (w[:, None] * tgt).sum(0) / w.sum()
    A, B = src - ms, tgt - mt
    a = (w * (A * B).sum(1)).sum()
    b = (w * (A[:, 0] * B[:, 1] - A[:, 1] * B[:, 0])).sum()
    th = np.arctan2(b, a)
    M = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    return M, mt - ms @ M.T


def place_pieces(pieces, sol, R, C, D, pad, iters=40, n_pts=40, w_grid=0.05):
    """Rigid pose of every piece in the output canvas.
    Start: each piece's 4 corners fitted onto its grid cell. Then, repeatedly, each piece is
    re-fitted so that its edges lie on the matching edges of its (already posed) neighbours;
    a weak pull of its corners to the grid cell stops the whole layout from drifting."""
    n = R * C
    slot = [divmod(l, 4) for l in sol]                       # (piece index, rotation)
    corners, grid = [], []
    for i, (k, rot) in enumerate(slot):
        r, c = divmod(i, C)
        x0, y0 = pad + c * D, pad + r * D
        grid.append(np.array([[x0, y0], [x0 + D, y0], [x0 + D, y0 + D], [x0, y0 + D]], float))
        corners.append(np.array([pieces[k]["corner_pts"][(s + rot) % 4] for s in range(4)]))
    pose = [_rigid(corners[i], grid[i]) for i in range(n)]

    # matched seams: (slot i, its points, slot j, j's points in the same order along the seam)
    def edge(i, side):
        k, rot = slot[i]
        return _resample(pieces[k]["edges"][(side + rot) % 4]["pts"], n_pts)
    seams = []
    for i in range(n):
        r, c = divmod(i, C)
        if c + 1 < C:
            seams.append((i, edge(i, 1), i + 1, edge(i + 1, 3)[::-1]))
        if r + 1 < R:
            seams.append((i, edge(i, 2), i + C, edge(i + C, 0)[::-1]))
    mine = [[] for _ in range(n)]
    for i, Pi, j, Pj in seams:
        mine[i].append((Pi, j, Pj)); mine[j].append((Pj, i, Pi))

    for _ in range(iters):
        for i in range(n):
            src, tgt, w = [corners[i]], [grid[i]], [np.full(4, w_grid * n_pts)]
            for P, j, Q in mine[i]:
                Mj, tj = pose[j]
                src.append(P); tgt.append(Q @ Mj.T + tj); w.append(np.ones(len(P)))
            pose[i] = _rigid(np.vstack(src), np.vstack(tgt), np.concatenate(w))
    return slot, pose


def _erode(lab, r):
    """Shrink every labelled region by r pixels (drops the rim of table colour at the outline)."""
    keep = np.ones(lab.shape, bool)
    for _ in range(r):
        for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            keep &= np.roll(np.roll(lab, dy, 0), dx, 1) == lab
        lab = np.where(keep, lab, -1)
    return lab


def assemble_image(img, lab, pieces, sol, R, C, S, wrong=None, cell=None, rim=3):
    """Warp every piece into the canvas with a rigid transform fitted to its neighbours' seams."""
    sides = [np.linalg.norm(np.roll(p["corner_pts"], -1, 0) - p["corner_pts"], axis=1)
             for p in pieces if p["corner_pts"] is not None]
    D = cell or int(round(np.median(np.concatenate(sides))))
    pad = int(0.5 * D)
    out = np.full((R * D + 2 * pad, C * D + 2 * pad, 3), 245, np.uint8)
    covered = np.zeros(out.shape[:2], bool)
    lab_in = _erode(lab, rim)
    slot, pose = place_pieces(pieces, sol, R, C, D, pad)
    for (k, rot), (M, t) in zip(slot, pose):
        p = pieces[k]
        box = p["contour"] @ M.T + t
        x0, y0 = np.maximum(np.floor(box.min(0)).astype(int) - 2, 0)
        x1, y1 = np.minimum(np.ceil(box.max(0)).astype(int) + 3, [out.shape[1], out.shape[0]])
        yy, xx = np.mgrid[y0:y1, x0:x1]
        q = np.c_[xx.ravel(), yy.ravel()].astype(float)
        s = (q - t) @ M                                      # inverse of a rotation = transpose
        sx, sy = np.round(s[:, 0]).astype(int), np.round(s[:, 1]).astype(int)
        valid = (sx >= 0) & (sy >= 0) & (sx < img.shape[1]) & (sy < img.shape[0])
        valid[valid] &= lab_in[sy[valid], sx[valid]] == p["id"]
        out[yy.ravel()[valid], xx.ravel()[valid]] = img[sy[valid], sx[valid]]
        covered[yy.ravel()[valid], xx.ravel()[valid]] = True
    # cosmetic: fill thin cracks between pieces = what a morphological closing of the covered area adds
    g = 2 * rim + 3
    def dilate(m):
        for ax in (0, 1):
            acc = m.copy()
            for d in range(1, g + 1):
                acc |= np.roll(m, d, ax) | np.roll(m, -d, ax)
            m = acc
        return m
    crack = ~covered & ~dilate(~dilate(covered))
    f = out.astype(float)
    for _ in range(g):
        hole = crack & ~covered
        if not hole.any():
            break
        acc = np.zeros_like(f); cnt = np.zeros(covered.shape)
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                sh_c = np.roll(np.roll(covered, dy, 0), dx, 1)
                acc += np.roll(np.roll(f, dy, 0), dx, 1) * sh_c[..., None]; cnt += sh_c
        fill = hole & (cnt > 0)
        f[fill] = acc[fill] / cnt[fill][:, None]
        covered = covered | fill
    return f.astype(np.uint8), pad, D


def assembled(img, lab, pieces, sol, R, C, S, path, wrong=None, source=None, title=""):
    im, pad, D = assemble_image(img, lab, pieces, sol, R, C, S)
    n = 2 if source is not None else 1
    fig, axs = plt.subplots(1, n, figsize=(7 * n, 7 * im.shape[0] / im.shape[1]))
    axs = np.atleast_1d(axs)
    axs[0].imshow(im); axs[0].axis("off"); axs[0].set_title(title)
    if wrong is not None:
        for i, bad in enumerate(wrong):
            if bad:
                r, c = divmod(i, C)
                axs[0].add_patch(plt.Rectangle((pad + c * D + 2, pad + r * D + 2), D - 4, D - 4, fill=False, ec="red", lw=2))
    if source is not None:
        axs[1].imshow(source); axs[1].axis("off"); axs[1].set_title("original picture (ground truth, not used by the solver)")
    _save(fig, path)
