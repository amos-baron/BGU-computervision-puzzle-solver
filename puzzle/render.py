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


def assemble_image(img, lab, pieces, sol, R, C, S, wrong=None, cell=None):
    """Warp every piece into its slot with a similarity transform fitted to its 4 corners."""
    D = cell or int(round(S))
    pad = int(0.5 * D)
    out = np.full((R * D + 2 * pad, C * D + 2 * pad, 3), 245, np.uint8)
    covered = np.zeros(out.shape[:2], bool)
    for i, labl in enumerate(sol):
        k, rot = divmod(labl, 4)
        p = pieces[k]
        r, c = divmod(i, C)
        x0, y0 = pad + c * D, pad + r * D
        tgt = np.array([[x0, y0], [x0 + D, y0], [x0 + D, y0 + D], [x0, y0 + D]], float)
        src = np.array([p["corner_pts"][(s + rot) % 4] for s in range(4)])
        # similarity src -> tgt (least squares)
        ms, mt = src.mean(0), tgt.mean(0)
        A, B = src - ms, tgt - mt
        a = (A * B).sum() / (A ** 2).sum()
        b = (A[:, 0] * B[:, 1] - A[:, 1] * B[:, 0]).sum() / (A ** 2).sum()
        M = np.array([[a, -b], [b, a]])
        Minv = np.linalg.inv(M)
        m = int(0.45 * D)
        yy, xx = np.mgrid[max(0, y0 - m):min(out.shape[0], y0 + D + m), max(0, x0 - m):min(out.shape[1], x0 + D + m)]
        q = np.c_[xx.ravel(), yy.ravel()].astype(float)
        s = (q - mt) @ Minv.T + ms
        sx, sy = np.round(s[:, 0]).astype(int), np.round(s[:, 1]).astype(int)
        valid = (sx >= 0) & (sy >= 0) & (sx < img.shape[1]) & (sy < img.shape[0])
        valid[valid] &= lab[sy[valid], sx[valid]] == p["id"]
        out[q[valid, 1].astype(int), q[valid, 0].astype(int)] = img[sy[valid], sx[valid]]
        covered[q[valid, 1].astype(int), q[valid, 0].astype(int)] = True
    # cosmetic: fill the 1-2 px cracks between pieces (lost at segmentation) from covered neighbours
    inside = np.zeros_like(covered); inside[pad:pad + R * D, pad:pad + C * D] = True
    f = out.astype(float)
    for _ in range(3):
        hole = inside & ~covered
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
