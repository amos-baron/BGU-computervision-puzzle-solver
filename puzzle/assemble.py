"""Assembly: which piece goes in which slot, and in which rotation.

Label convention: label = 4*k + rot means piece k with rotation rot, where edge (s+rot)%4
of the piece faces side s of the slot (0 top, 1 right, 2 bottom, 3 left).

Two solvers:
  relaxation_labeling ... course p.116-117 (objects = slots, labels = (piece, rotation),
                          compatibility = exp(-cost/T) between neighbouring slots)
                          + a uniqueness step and a final one-to-one assignment
                          (both not course material).
  greedy ................ baseline: fill row by row, always the cheapest fit.
"""
import numpy as np
from scipy.optimize import linear_sum_assignment   # final one-to-one assignment (not course material)


# ---------------------------------------------------------------- puzzle structure
def infer_dims(typ):
    """Rows x cols from the number of border (one flat edge) pieces: 2(R-2)+2(C-2) of them."""
    n = len(typ)
    flats = (typ == 0).sum(1)
    border = int((flats == 1).sum())
    best, bd = None, 1e9
    for R in range(2, n + 1):
        if n % R:
            continue
        C = n // R
        if C < R:
            continue
        d = abs(2 * (R - 2) + 2 * (C - 2) - border) * 10 + (C - R) * 0.01
        if d < bd:
            bd, best = d, (R, C)
    return best


def feasibility(typ, R, C, soft=1e-3):
    """Prior over labels for each slot: 1 if the piece's flat edges face exactly the puzzle border."""
    n = len(typ)
    K = 4 * n
    F = np.full((R * C, K), soft)
    for i in range(R * C):
        r, c = divmod(i, C)
        need = [r == 0, c == C - 1, r == R - 1, c == 0]
        for lab in range(K):
            k, rot = divmod(lab, 4)
            if all((typ[k, (s + rot) % 4] == 0) == need[s] for s in range(4)):
                F[i, lab] = 1.0
    return F


def pair_costs(cost, n):
    """Cost between labels of horizontally (Rr) and vertically (Rd) adjacent slots, shape (K,K)."""
    lab = np.arange(4 * n)
    k, rot = lab // 4, lab % 4
    Rr = cost[k[:, None], (1 + rot[:, None]) % 4, k[None, :], (3 + rot[None, :]) % 4]   # my right edge vs its left edge
    Rd = cost[k[:, None], (2 + rot[:, None]) % 4, k[None, :], (0 + rot[None, :]) % 4]   # my bottom edge vs its top edge
    return Rr, Rd


def neighbour_matrices(R, C):
    N = R * C
    right, down = np.zeros((N, N)), np.zeros((N, N))
    for i in range(N):
        r, c = divmod(i, C)
        if c + 1 < C:
            right[i, i + 1] = 1
        if r + 1 < R:
            down[i, i + C] = 1
    return right, down


def total_cost(sol, Rr, Rd, R, C):
    t = 0.0
    for i, lab in enumerate(sol):
        r, c = divmod(i, C)
        if c + 1 < C:
            t += Rr[lab, sol[i + 1]]
        if r + 1 < R:
            t += Rd[lab, sol[i + C]]
    return t


# ---------------------------------------------------------------- relaxation labeling
def relaxation_labeling(cost, typ, R, C, T=0.35, iters=200, alpha=0.3, gamma=1.0, support="product", log=None):
    """Classic multiplicative relaxation labeling update (Rosenfeld-Hummel-Zucker form):
         q_i(l) = mean over neighbours j of  sum_l' r_ij(l,l') p_j(l')
         p_i(l) <- p_i(l) * q_i(l)^alpha / normaliser
    plus a uniqueness step after every iteration: the total belief that piece k is used
    anywhere is pushed toward 1 (divide by its mass^gamma). Final labels: one-to-one
    assignment (Hungarian) on the converged beliefs."""
    n = len(typ)
    Rr_c, Rd_c = pair_costs(cost, n)
    Rr, Rd = np.exp(-Rr_c / T), np.exp(-Rd_c / T)
    lab = np.arange(4 * n)
    same = (lab[:, None] // 4) == (lab[None, :] // 4)
    Rr[same] = 0; Rd[same] = 0
    F = feasibility(typ, R, C)
    P = F / F.sum(1, keepdims=True)
    right, down = neighbour_matrices(R, C)
    deg = (right.sum(1) + right.sum(0) + down.sum(1) + down.sum(0))[:, None]
    history = []
    for it in range(iters):
        if support == "mean":
            Q = right @ (P @ Rr.T) + right.T @ (P @ Rr) + down @ (P @ Rd.T) + down.T @ (P @ Rd)
            Q = Q / deg
            Q = Q / (Q.max() + 1e-300)
        else:   # "product": a label must be supported by every neighbour (log-sum of supports)
            L = (right @ np.log(P @ Rr.T + 1e-30) + right.T @ np.log(P @ Rr + 1e-30)
                 + down @ np.log(P @ Rd.T + 1e-30) + down.T @ np.log(P @ Rd + 1e-30)) / deg
            Q = np.exp(L - L.max(1, keepdims=True))
        P = P * (Q + 1e-12) ** alpha * F
        P /= P.sum(1, keepdims=True)
        mass = P.reshape(R * C, n, 4).sum((0, 2))                 # how much each piece is used
        P = (P.reshape(R * C, n, 4) / (mass[None, :, None] + 1e-12) ** gamma).reshape(R * C, 4 * n)
        P /= P.sum(1, keepdims=True)
        ent = -(P * np.log(P + 1e-12)).sum(1).mean()
        history.append(ent)
        if log:
            log(f"  iter {it:3d}  mean entropy {ent:.3f}")
        if ent < 1e-4:
            break
    # one-to-one assignment slots <-> pieces
    best_rot = P.reshape(R * C, n, 4).argmax(2)
    score = P.reshape(R * C, n, 4).max(2)
    rows, cols = linear_sum_assignment(-np.log(score + 1e-300))
    sol = [0] * (R * C)
    for i, k in zip(rows, cols):
        sol[i] = 4 * k + best_rot[i, k]
    return sol, dict(P=P, entropy=history, total=total_cost(sol, Rr_c, Rd_c, R, C))


# ---------------------------------------------------------------- local refinement (not course material)
def refine(sol, cost, typ, R, C, passes=30):
    """Hill climbing on the total cost: swap two pieces (each re-rotated optimally) or re-rotate one,
    accept any move that lowers the total. Fixes isolated mistakes left by either solver."""
    n = len(typ)
    Rr, Rd = pair_costs(cost, n)
    F = feasibility(typ, R, C, soft=0.0)
    sol = list(sol)

    def local(i, lab, s):
        r, c = divmod(i, C)
        t = 0.0 if F[i, lab] > 0 else 32.0
        if c > 0: t += Rr[s[i - 1], lab]
        if c + 1 < C: t += Rr[lab, s[i + 1]]
        if r > 0: t += Rd[s[i - C], lab]
        if r + 1 < R: t += Rd[lab, s[i + C]]
        return t

    def best_rot(i, k, s):
        return min((local(i, 4 * k + rot, s), 4 * k + rot) for rot in range(4))

    for _ in range(passes):
        improved = False
        for i in range(R * C):                       # re-rotate in place
            cur = local(i, sol[i], sol)
            c2, lab2 = best_rot(i, sol[i] // 4, sol)
            if c2 < cur - 1e-9:
                sol[i] = lab2; improved = True
        for i in range(R * C):                       # swap pairs
            for j in range(i + 1, R * C):
                ki, kj = sol[i] // 4, sol[j] // 4
                before = local(i, sol[i], sol) + local(j, sol[j], sol)
                trial = list(sol)
                trial[i] = best_rot(i, kj, trial)[1]
                trial[j] = best_rot(j, ki, trial)[1]
                trial[i] = best_rot(i, kj, trial)[1]
                after = local(i, trial[i], trial) + local(j, trial[j], trial)
                if after < before - 1e-9:
                    sol = trial; improved = True
        if not improved:
            break
    return sol, total_cost(sol, Rr, Rd, R, C)


# ---------------------------------------------------------------- greedy baseline
def greedy(cost, typ, R, C):
    """Place a corner piece top-left, then fill row by row with the cheapest fitting (piece, rotation).
    Tried from every corner piece; the lowest total cost wins."""
    n = len(typ)
    Rr_c, Rd_c = pair_costs(cost, n)
    F = feasibility(typ, R, C, soft=0.0)
    best = None
    corners = [k for k in range(n) if (typ[k] == 0).sum() == 2]
    for k0 in corners or range(n):
        rots = [rot for rot in range(4) if F[0, 4 * k0 + rot] > 0] or [0]
        sol, used = [4 * k0 + rots[0]], {k0}
        for i in range(1, R * C):
            r, c = divmod(i, C)
            bl, bc = None, np.inf
            for lab in range(4 * n):
                k = lab // 4
                if k in used:
                    continue
                cs = 0.0 if F[i, lab] > 0 else 8.0 * 4       # structural mismatch is heavily penalised
                if c > 0:
                    cs += Rr_c[sol[i - 1], lab]
                if r > 0:
                    cs += Rd_c[sol[i - C], lab]
                if cs < bc:
                    bc, bl = cs, lab
            sol.append(bl)
            used.add(bl // 4)
        tot = total_cost(sol, Rr_c, Rd_c, R, C)
        if best is None or tot < best[1]:
            best = (sol, tot)
    return best[0], dict(total=best[1])


# ---------------------------------------------------------------- evaluation
def evaluate(sol, R, C, truth_rc, true_dims):
    """truth_rc[k] = (row, col) of detected piece k in the original picture.
    Position accuracy under the best of the 4 global rotations, and neighbour accuracy."""
    tR, tC = true_dims
    best, best_flags = 0, [False] * len(sol)
    for g in range(4):
        if g % 2 == 0 and (R, C) != (tR, tC):
            continue
        if g % 2 == 1 and (C, R) != (tR, tC):
            continue
        flags = []
        for i, lab in enumerate(sol):
            r, c = divmod(i, C)
            want = [(r, c), (c, R - 1 - r), (R - 1 - r, C - 1 - c), (C - 1 - c, r)][g]
            flags.append(tuple(truth_rc[lab // 4]) == want)
        if sum(flags) > best:
            best, best_flags = sum(flags), flags
    pairs = good = 0
    for i, lab in enumerate(sol):
        r, c = divmod(i, C)
        for j in ([i + 1] if c + 1 < C else []) + ([i + C] if r + 1 < R else []):
            a, b = truth_rc[lab // 4], truth_rc[sol[j] // 4]
            pairs += 1
            good += abs(a[0] - b[0]) + abs(a[1] - b[1]) == 1
    return dict(position=best / len(sol), correct=best, total=len(sol), neighbours=good / max(1, pairs),
                slot_ok=best_flags)
