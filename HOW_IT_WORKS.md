# How the puzzle solver works

This document walks through every stage of the pipeline, from the photo to the assembled picture. Each stage has three parts:

- **Theory:** the idea behind the stage, with the course page where it is taught (`p.XX` refers to the course summary "Introduction to Computational and Biological Vision").
- **In the code:** the functions that implement it and what they actually compute, including the constants.
- **Limits:** what makes the stage fail.

The pipeline is wired together in [`puzzle/pipeline.py`](puzzle/pipeline.py) (`solve`):

```
photo ─► 1 segmentation ─► 2 connected components ─► 3 moments
      ─► 4 contour (trace, smooth, resample) ─► 5 corners ─► 6 edge descriptors
      ─► 7 matching costs ─► 8 assembly (relaxation labeling / greedy) ─► 9 rendering + evaluation
```

Notation used throughout:

- `S` is the typical piece size in pixels: the square root of the median piece area (computed in `vision.analyse`). Every length threshold is a fraction of `S`, so the code works at any image resolution.
- A piece's **contour** `C` is an ordered list of points around its outline, one pixel apart, running clockwise on screen (y points down).
- An **edge** is the stretch of contour between two neighbouring corners. Its **type** is `+1` tab (a knob sticking out), `-1` blank (a socket cut in), or `0` flat (the puzzle border).

---

## 0. Input

**In the code** ([`solve.py`](solve.py)). The photo is loaded as RGB and, if its longer side exceeds `--max-size` (default 1400 px), it is downscaled with Lanczos filtering. This keeps the pure-Python stages (flood fill, contour tracing) fast. In `synthetic` mode, [`puzzle/generate.py`](puzzle/generate.py) produces the photo instead (see [Synthetic puzzles](#synthetic-puzzles)).

**Assumptions about the photo:**
- It is taken from above.
- The pieces lie on a plain table whose colour contrasts with them.
- No two pieces touch.
- The pieces form one complete puzzle: a grid, either rectangular or with a curved (round or oval) outer border.

---

## 1. Segmentation: pieces vs. table

**Theory (p.124–126).** If an image has two kinds of pixels, here table and piece, a histogram of some pixel feature is *bimodal*: it has two hills. The best global threshold sits in the **valley** between them. When there is no clear valley, **Otsu's method** is the standard fallback: it picks the threshold that maximises the variance *between* the two classes, which is the same as minimising the variance within each class.

The feature used is not brightness but **colour distance from the table**. This works for any table colour, light or dark, and for pieces of any colour, as long as they differ from the table.

**In the code** (`vision.segment`, `vision.valley_threshold`, `vision.background_colour`):

1. **Table colour.** `background_colour` takes the median RGB of all pixels on the image border, assuming the photo's border shows table.
2. **Feature.** For every pixel, `dist = ‖RGB − table colour‖`, the Euclidean distance in RGB space.
   - **Uneven tables and lighting** (`background_surface`, not course material). One table colour fails when the table has a gradient or the lighting is uneven. In puzzle7 the magenta table is much brighter in the centre than at the corners, and everything merged into one blob. So the code takes the pixels that are confidently table (below both the threshold and the median distance) and fits a smooth **cubic polynomial surface in (x, y)** to their colours by least squares. It then measures `dist` against that local table colour and repeats this 3 times.
3. **Threshold.** `valley_threshold`:
   - builds a 256-bin histogram of `dist` and smooths it with a Gaussian (σ = 2 bins);
   - takes the highest bin `p1` as the table hill (the table covers most of the photo);
   - takes the second hill `p2` as the bin at least 8% of the range away from `p1` that maximises *height × distance from `p1`*. This prefers the real piece hill over a shoulder of the table hill;
   - places the threshold at the lowest point between `p1` and `p2`.

   If there is no second hill, it falls back to Otsu: `argmax  (μ_T·ω(t) − μ(t))² / (ω(t)·(1 − ω(t)))`, computed from cumulative sums of the histogram.
4. **Clean-up (not course material, `scipy.ndimage`).** One binary opening removes isolated specks, and hole filling closes holes inside pieces where the picture happens to be table-coloured.

**Output figure:** `02_segmentation.png` shows the histogram on a log scale, with the two hills (dashed) and the chosen threshold (red).

**Limits.** Any part of a piece that is close to the table colour is lost: white pieces on a white table (puzzle1), or a green background with green picture content. The pixels at a piece's border are a blend of piece and table, so a thin fringe of table colour can remain. That fringe is the coloured outline visible in the assembled image.

---

## 2. Connected components

**Theory (p.172).** After thresholding, each piece is a group of connected foreground pixels. Connectivity is defined by a neighbourhood: 4-neighbourhood (up, down, left, right) or 8-neighbourhood (adding the diagonals). With 8-connectivity, a piece whose outline narrows to a diagonal one-pixel bridge still counts as one region.

**In the code** (`vision.connected_components`). A breadth-first flood fill: scan the mask, and from every unlabelled foreground pixel grow a new label through its 8 neighbours using a queue. `segment` then discards components smaller than 25% of the median size of the "real" components (those larger than 10% of the biggest). This removes crumbs and dust while keeping every piece. The result is a label image: `-1` for table, `0…n−1` for pieces.

**Limits.** Touching pieces merge into one component. `pipeline.solve` warns when a component is more than 1.6× the median area, but it does not split it.

---

## 3. Shape moments

**Theory (p.176–181).** Moments summarise a region's shape:

- area `m00`
- centroid `(x̄, ȳ)` = the first moments divided by the area
- central second moments `μ20, μ02, μ11`, which form a 2×2 covariance matrix

The covariance matrix's **eigenvectors** give the region's principal axes (its orientation). Its **eigenvalues** `λ1 ≥ λ2` give the spread along each axis. **Eccentricity** `√(1 − λ2/λ1)` is 0 for a round blob and approaches 1 for an elongated one.

**In the code** (`vision.moments`). It computes exactly these quantities from a piece's pixel coordinates, using `np.linalg.eigh` on the covariance matrix. The **centroid** is used later: corner selection prefers corners roughly `S/√2` from the centroid, which is where the corners of an `S × S` square lie. The orientation and eccentricity are computed for completeness and are not used further.

---

## 4. Contour: trace, smooth, re-parameterise

### 4a. Boundary tracing

**Theory (p.108).** Moore-neighbour tracing, the "compass" walk. Start at a boundary pixel and repeatedly look around the current pixel in a fixed rotational order, starting just after the direction you arrived from. Step to the first foreground pixel found. Stop when you return to the start. The result is the ordered outer boundary of the region.

**In the code** (`vision.trace_boundary`). It starts at the top-most, then left-most pixel of the mask, with 8 compass directions in clockwise screen order (`DIRS`). From arrival direction `d`, it checks directions `d+6, d+7, …`, which means starting 90° to the left of the direction of travel. Each step adds one boundary pixel.

### 4b. Smoothing

**Theory (p.63–65).** A traced pixel boundary is jagged: it only moves in 45° steps. Convolving the x and y coordinate sequences with a Gaussian removes this pixel noise while keeping the real shape. Because the contour is closed, the convolution must wrap around.

**In the code** (`vision.smooth_closed`). A Gaussian kernel with σ = 1.2 px (radius 3σ) is applied separately to x and y. The sequence is padded with its own end and start, so the convolution wraps around the closed curve.

### 4c. Arc-length (unit-speed) parameterisation

**Theory (p.82–84).** A curve can be parameterised in many ways. A **unit-speed** (arc-length) parameterisation puts samples at equal distances *along the curve*. This is what makes "k samples ahead" mean the same physical distance everywhere, which the curvature measures in stage 5 rely on.

**In the code** (`vision.resample_arclength`). It computes the cumulative arc length `s` of the polygon, then linearly interpolates x(s) and y(s) at equally spaced values of `s`:
- **closed contours:** one sample per pixel;
- **open edge stretches (stage 6):** exactly `N_SAMPLES = 48` samples per edge, so edges of different lengths can be compared sample by sample.

Finally, `vision.signed_area` (the shoelace formula) checks the orientation, and the contour is reversed if needed so that every contour runs clockwise on screen. Consistent orientation is what lets later stages say "the outside of the piece is to the left of the direction of travel".

---

## 5. Corners

This is the hardest stage. Every later stage depends on it: wrong corners mean wrong edges, which mean wrong types and wrong matches.

**Theory (p.86–89).** Curvature is how fast the tangent direction turns per unit length. Corners are points of high curvature. On a sampled contour, curvature is estimated *at a scale*: compare the direction to a point `k` samples back with the direction to a point `k` samples ahead. A small `k` responds to fine detail and noise. A large `k` responds only to big features. On a jigsaw piece, high curvature also occurs at the **necks** and **heads** of tabs, so "high curvature" alone does not identify a corner. The code combines several cues that only a real corner satisfies.

### 5a. Per-point measurements

All of these are computed for every contour point `i`, with `k = 0.10·S`, `ks = 0.05·S`, `k2 = 0.20·S`:

| Measure | Function | Meaning |
|---|---|---|
| `ang` = turning angle at scale `k` | `turning_angle(C, k)` | Angle between the chords `C[i−k] − C[i]` and `C[i+k] − C[i]`. 180° = straight; 90° = right-angle corner. |
| `a_small` = turning angle at scale `ks` | `turning_angle(C, ks)` | The same at a finer scale. Used in stage 6 to detect *any* sharp turn, such as a tab neck. |
| `st` = straightness at scale `k` | `straightness(C, k)` | On each side of `i`, the largest distance of the `k` contour samples from the chord to `C[i±k]`. The two sides are summed; 0 = perfectly straight on both sides. |
| `st2` = straightness at scale `k2` | `straightness(C, k2)` | The same, twice as far out. A real corner stays straight further out; at a tab neck, one side curls into the tab. |
| `convex` | cross product of the two chords | A corner turns *inward*, a convex turn. The base of a tab turns *outward*, a concave turn. |

### 5b. Candidates

A point is a **candidate corner** if all of these hold:
- `55° < ang < 140°`
- `convex`
- `st < 0.09·S`
- `st2 < 0.045·S`

Each candidate also gets a **quality score**, where lower is better:

```
score = |ang − 90°| / 30° + st / (0.03·S) + st2 / (0.015·S)
```

**Non-maximum suppression** then keeps the best-scoring candidate and drops any other within `0.2·S` of it along the contour. This repeats down the list, keeping at most 14 candidates.

### 5c. Choosing the corners

There are two hypotheses.

**(i) Corner piece of a round or oval puzzle (3 corners + an arc).** In a round puzzle, a corner piece has two ordinary edges with tabs or blanks, and one long smooth arc that replaces two straight sides. For every triple of candidates, and every choice of which stretch is the arc (from corner `C` to corner `A`, with middle corner `B`), the code accepts the triple only if:

- the arc stretch is **smooth**: its fine-scale turning angle stays above 150° everywhere, apart from the trimmed ends (`smooth_stretch`);
- the two other stretches are **not** smooth, so they contain tab or blank necks;
- the angle at `B` is between 65° and 115°, and the two real sides have similar lengths (ratio 0.6–1.6, each at least 0.5·S);
- `A, B, C` form roughly a right triangle (`|AC| ≈ √(|AB|² + |BC|²)`, within 0.8–1.25), and the arc's chord is at least 1.15 × the longer real side. Without this last check, a straight edge of an ordinary border piece could pass as the "arc".

If any triple passes, the best-scoring one wins. A **virtual fourth corner** is placed at `D = A + C − B`, where the two missing straight sides would meet, completing the parallelogram. The arc is split at its point nearest `D`, and `info['corner_pts']` holds `D` itself (which lies outside the piece). The piece then looks like any other four-sided piece to the rest of the pipeline, with two flat edges.

**(ii) Ordinary piece (4 corners).** Every 4-subset of candidates, taken in contour order, is scored as a quadrilateral `Q`. The score rewards a square-like outline the size of one piece:

- `+ area(Q) / mean_side²`: large and square, not thin;
- `− 2 · std(sides) / mean_side`: equal sides;
- `− 2 · mean|side − S| / S`: sides about one piece long;
- `− mean|angle − 90°| / 15`: right angles;
- `− 2 · mean| ‖Q − centroid‖ − S/√2 | / S`: corners where a square's corners would be;
- `− 0.05 · Σ score`: individually good corners;
- `− mean(direction deviation) / 15`: for each corner, the angle between the contour heading `k2` samples away and the direction to the neighbouring corner. At a real corner the contour runs toward its neighbours; at a tab neck it runs into the tab.

The highest-scoring quadrilateral wins.

**(iii) Second opinion: the diagonal rule** (`straight_frame`, `diagonal_corners`). The candidate search in (ii) depends on every real corner being a sharp turn. That fails when a corner is slightly rounded, or when a tab or blank starts right next to it: the corner then turns gently, while the nearby neck turns sharply. The diagonal rule doesn't need sharp corners at all:

1. **Orientation.** The straight stretches of all four sides run at one angle modulo 90°. With `φ` the tangent direction, the angle of `Σ exp(4iφ)` over locally straight points (turning angle > 170°), divided by 4, gives the piece's orientation, which defines axes `e1, e2`. Tabs and blanks curve, so they add little to the sum. The centre is the middle of the straight points' extent along each axis.
2. **Corners.** For each diagonal `d = ±e1 ± e2`, the corner is the contour point that reaches furthest along `d`. A tab sits near the middle of a side and points along that side's normal, so it reaches less far along a diagonal than the corner does. Rounded corners and blanks next to a corner don't change this.
3. **Large tabs.** Among the points within `0.08·S` of the furthest reach, a candidate corner from 5b is preferred if one exists. This stops a large tab close to a corner from winning (the synthetic puzzles have such tabs).

The rule assumes roughly rectangular pieces, so it can fail on skewed ones. That happens in puzzle2, where the oval cut gives pieces whose corner angles are around 67° and 113°.

**(iv) Choosing between (ii) and (iii)** (`edges_plausibility`). When the two methods disagree, the code keeps the corner set whose four edges look more like real jigsaw edges. Wrong corners always leave a trace in the edges: half a tab on one edge, an edge that bulges both in and out, very unequal side lengths, or a short "flat" sliver cut off at a neck. The penalty, where lower is better, adds up:

- `4 · mean |log(length / median length)|`: the four sides should be about equally long.
- For a smooth (flat) edge: `+3` if it is shorter than `0.7 ×` the median side. A border side is a full side, not a sliver.
- For any other edge: `(bulge the "wrong" way − 0.05·S) / 0.05·S`, counted only above zero, because a real tab or blank bulges one way only. Plus `(0.2·S − main bulge) / 0.05·S`, also only above zero, because a real tab or blank is pronounced.

If fewer than 4 candidates exist for (ii), the diagonal rule is used on its own. A piece is left out of the assembly (it shows as a red `?` in figure 03) only if both methods fail.

**Output figures:**
- `03_contours_corners_edges.png`: the corners (yellow; a dot outside a piece is a virtual corner) and the edge types.
- `04_curvature_example.png`: one piece's contour coloured by turning angle, with the turning-angle and straightness curves and the chosen corners.

**Limits.**
- Each method alone has a known failure mode: (ii) confuses necks with corners on pieces whose tabs sit close to a corner, and (iii) fails on strongly skewed pieces. The plausibility check covers a piece only if at least one of the two finds the right corners.
- Both methods get less reliable at low resolution, when `S` is under about 100 px.

---

## 6. Edge descriptors

**Theory (p.171–172, p.82–84).** To compare edges between pieces that lie at different positions and rotations, each edge is described in its own **canonical frame**, which removes position, rotation and scale. Because the frame is fixed to the edge itself, the description does not depend on how the piece lay on the table. The shape is sampled by **arc length**, not by x-coordinate, because a tab with a neck folds back over itself: its height is not a function of position along the edge, but its arc-length samples are well defined.

**In the code** (`vision.describe_edge`). For the stretch from corner `A` to corner `B`:

1. **Canonical frame.** The origin is at `A`; the x-axis points from `A` to `B`; the y-axis points *outward* (to the left of the direction of travel, since contours run clockwise); lengths are in units of `S`.
2. **Shape.** The stretch is re-sampled to 48 equally spaced arc-length points (stage 4c), giving `shape`, an array of 48×2 points.
3. **Type.**
   - If the stretch is *smooth* (no fine-scale turn sharper than 150°, `smooth_stretch`), it is **flat** (`0`), however much it bulges. This is what makes the curved borders of round puzzles count as border edges.
   - Otherwise, look at the middle 80% of the samples: it is a **tab** (`+1`) if it rises more than 0.1·S outward, and a **blank** (`−1`) if it dips more than 0.1·S inward.
   - Edges next to a virtual corner are always flat.
4. **Colour strip.** At each of the 48 samples, step 3, 4 and 5 px along the inward normal and average the RGB of the pixels that belong to this piece. The result is `colour`, an array of 48 colours: what the picture looks like just inside the cut. Samples where no pixel was found are filled by interpolation from their neighbours.
5. **Length.** `|AB| / S`.

`vision.analyse` runs stages 3–6 for every piece and returns the list of pieces with their contour, corners and four edge descriptors.

**Output figure:** `05_edge_descriptors_example.png` shows one piece's four edges in the canonical frame, each with its colour strip.

---

## 7. Matching cost between edges

**Theory (p.113, Gestalt laws).** Two edges belong together if:
- **Shape (complementarity).** A tab is the mirror image of the blank it fits into.
- **Colour (similarity and good continuation).** The picture continues across the cut, so the colours just inside the two edges should agree, point by point along the seam.
- **Length.** The two edges are the same length.

**In the code** (`match.cost_tensor`). This builds a 4-D array `cost[k, e, l, f]`: the cost of edge `e` of piece `k` touching edge `f` of piece `l`. Lower is better.

1. **Mirroring** (`match.mirror`). When two pieces are glued, edge B runs in the opposite direction to edge A, and B's outward direction points into A. So B is expressed in A's frame by reversing its samples, mapping `u → L − u` along the edge, and flipping `v → −v`. A perfect tab/blank pair then gives identical point lists.
2. **Shape term.** `d_shape` = the root-mean-square distance between A's 48 points and mirrored B's 48 points, in units of S.
3. **Colour term.** `d_col` = the mean RGB distance between A's colour strip and B's strip reversed, divided by 255.
4. **Length term.** `d_len = |len_A − len_B|`.
5. **Combined cost:**
   ```
   cost = 10 · w_shape · d_shape  +  4 · w_colour · d_col  +  d_len
   ```
   The weights `w_shape` and `w_colour` default to 1 (CLI `--w-shape`, `--w-colour`).
6. **Type rule.** Only tab-against-blank pairs (`type_A · type_B = −1`) keep their cost. Every other pair (tab–tab, blank–blank, anything with a flat edge) and any piece against itself gets `INCOMPATIBLE = 6.0`.

The whole tensor is computed at once with numpy broadcasting. Costs typically range from about 1.5 for a good pair to about 5 for a poor but type-compatible one.

---

## 8. Assembly

The puzzle is an `R × C` grid of **slots**. A solution assigns every slot a **label** `λ = 4·k + rot`: piece `k` turned by `rot` quarter-turns. Edge `(s + rot) mod 4` of the piece then faces side `s` of the slot (0 top, 1 right, 2 bottom, 3 left).

### 8a. Grid size and border constraints

**In the code** (`assemble.infer_dims`, `assemble.feasibility`).

- **Grid size.** Unless `--rows/--cols` are given, the code counts the *border pieces* (exactly one flat edge). An `R × C` puzzle has `2(R − 2) + 2(C − 2)` of them. Among all factorisations `R × C = n`, it picks the one whose predicted border count is closest.
- **Feasibility.** A label fits a slot only if the piece's flat edges face exactly the outside of the puzzle: a corner piece in a corner, turned so that both flat sides face out; a border piece on the matching side; an interior piece inside. This gives a prior: `F[slot, label] = 1` when it fits, and a small `soft` value otherwise.
- **Pair costs** (`assemble.pair_costs`). For every pair of labels, `Rr[λ, λ']` is the cost of placing `λ'` directly to the right of `λ` (my right edge against its left edge), and `Rd` is the same for below. Both are read out of the cost tensor.

### 8b. Relaxation labeling (the main solver)

**Theory (p.116–117, p.145–147).** Relaxation labeling is an iterative way to choose consistent labels for interacting objects. Each object `i` keeps a probability `p_i(λ)` for every label. Each pair of neighbours has a **compatibility** `r_ij(λ, λ')`, which says how well label `λ` on `i` agrees with label `λ'` on `j`. In every iteration, a label gains confidence if the neighbours' current beliefs support it:

```
q_i(λ) = support for λ from the neighbours
p_i(λ) ← p_i(λ) · q_i(λ)^α,   then normalise
```

Repeating this, local evidence spreads through the grid until the labelling settles. Here the objects are the slots and the labels are (piece, rotation) pairs.

**In the code** (`assemble.relaxation_labeling`):

| Ingredient | Implementation |
|---|---|
| Compatibility | `r(λ, λ') = exp(−cost / T)` with `T = 0.35`; 0 if `λ` and `λ'` are the same piece. |
| Initial beliefs | `F` normalised per slot: uniform over the structurally valid labels, `soft = 1e-3` for the rest. |
| Support (`support="product"`, default) | `q_i(λ) = exp( mean over neighbours j of  log Σ_λ' r_ij(λ,λ') p_j(λ') )`, a geometric mean, so a label needs support from *every* neighbour. The classic arithmetic mean is available as `support="mean"`; in experiments it reached only about 70%. |
| Update | `p ← p · q^α · F` with `α = 0.3`, then normalise per slot. |
| Uniqueness (an addition) | After every iteration, divide each piece's beliefs by its total mass over all slots (raised to `γ = 1`). This pushes each piece toward being used exactly once; without it, several slots settle on the same good piece. |
| Stopping | At most 200 iterations, or when the mean entropy of the beliefs falls below `1e-4`. |
| Final labels | A one-to-one assignment between slots and pieces that maximises the summed log-beliefs, using `scipy.optimize.linear_sum_assignment` (the Hungarian algorithm; not course material). Each piece takes its most likely rotation for its slot. |

`T`, `α` and `γ` were chosen by grid search on synthetic puzzles.

### 8c. Greedy baseline

**In the code** (`assemble.greedy`). This is the simple baseline:
1. Put a corner piece in the top-left slot, in a valid rotation.
2. Fill the remaining slots in row order. Each slot gets the unused (piece, rotation) with the lowest cost against its left and top neighbours. A structurally invalid choice costs an extra 32.
3. Repeat starting from every corner piece, and keep the solution with the lowest total cost.

Greedy is fast and often perfect. An early mistake cannot be undone, though, and it spreads along the row.

### 8d. Choosing between them, and optional refinement

- **`--method auto`** (the default) runs both solvers and keeps the solution with the lower **total cost**: the sum of `Rr` and `Rd` over all adjacent slot pairs (`assemble.total_cost`). This criterion never looks at the ground truth.
- **`--refine`** (off by default; not course material) runs `assemble.refine`, a hill climb. It repeatedly re-rotates single pieces and swaps pairs of pieces (each re-rotated optimally), and accepts any move that lowers the local cost. A structural mismatch costs 32. It stops when no move helps, or after 30 passes.

---

## 9. Rendering and evaluation

### 9a. Rendering the result

**In the code** (`render.place_pieces`, `render.assemble_image`; not course material).

1. **Start position.** Each piece gets the rigid transform (rotation and translation, no scaling) that best maps its four corners in the photo onto its slot's corners. This is the closed-form 2-D least-squares (Kabsch / Procrustes) solution. Virtual corners take part like any other corner, which is how round-puzzle corner pieces land in their slots.
2. **Fit the seams to each other.** Real pieces are not identical squares, and detected corners are a few pixels off, so snapping every piece to an ideal grid leaves gaps and overlaps. For every pair of neighbours, the two touching edge outlines are resampled to 40 points by arc length, one of them reversed so the points correspond along the seam. Then, for 40 rounds, each piece in turn is re-fitted (weighted Kabsch) so that its edge points land on its neighbours' current edge points. A weak pull of its corners towards the grid cell stops the whole layout from drifting. If a seam stays visibly open after this, the two edges really do not fit, which usually means the solver made a mistake there.
3. **Draw.** Every output pixel near the piece is pulled back through the inverse transform and copied if it lands on this piece in the label image. The label image is first shrunk by 3 px, which drops the rim of table colour and shadow at each outline (see the limits of stage 1).
4. **Fill cracks.** The thin cracks left between pieces are the pixels that a morphological closing of the covered area would add. They are filled from covered neighbours, for display only.

Tabs extend into the neighbouring slots, as in a real puzzle.

The other figures come from `render.segmentation`, `render.contours`, `render.curvature` and `render.edge_profiles`. They are described in the stages above.

### 9b. Evaluation (synthetic puzzles only)

**In the code** (`assemble.evaluate`, `solve.truth_positions`). Each detected piece is mapped to its true (row, column) by a majority vote over the generator's label image. Two scores are computed:

- **Position accuracy:** the fraction of pieces in the correct slot, under the best of the 4 global rotations of the whole puzzle. A solution that is correct but upside down still counts as correct.
- **Neighbour accuracy:** the fraction of adjacent slot pairs whose pieces really are neighbours in the original. This gives partial credit when large blocks are right but shifted.

Wrong slots are outlined in red in `06_assembled.png`, next to the original picture.

---

## Synthetic puzzles

[`puzzle/generate.py`](puzzle/generate.py) makes test puzzles with known answers. Nothing in `truth` is ever passed to the solver.

1. **Picture** (`scene`). A procedural landscape: a sky gradient, a sun with a glow, three sine-wave mountain ridges, a lake and coloured balloons. It is made so that colour varies across the whole picture.
2. **Cutting** (`cut`, `tab_profile`). Every internal edge gets a classic "keyhole" tab: a straight base, a narrow neck and a round head, with random position, size, height and skew, pointing randomly into one piece or the other. Border edges are straight. Neighbouring pieces share the exact same curve, so tab and blank fit perfectly.
3. **Photo** (`make_photo`). Each piece is placed at a random spot on a dark, slightly textured table. It is rotated by a random angle (or kept nearly upright with `--no-rotate`), given a small brightness change, and covered with Gaussian pixel noise (`--noise`).

`experiments.py` runs a grid of sizes (3×4 up to 6×8), noise levels and seeds, plus a shape-only vs colour-only ablation, and writes `results/experiments.md` and `results/experiments.csv`.

---

## Where each stage lives

| Stage | Functions | File |
|---|---|---|
| 1 Segmentation | `background_colour`, `background_surface`, `valley_threshold`, `segment` | `puzzle/vision.py` |
| 2 Components | `connected_components` | `puzzle/vision.py` |
| 3 Moments | `moments` | `puzzle/vision.py` |
| 4 Contour | `trace_boundary`, `smooth_closed`, `resample_arclength`, `signed_area` | `puzzle/vision.py` |
| 5 Corners | `turning_angle`, `straightness`, `smooth_stretch`, `straight_frame`, `diagonal_corners`, `edges_plausibility`, `find_corners` | `puzzle/vision.py` |
| 6 Edges | `describe_edge`, `analyse` | `puzzle/vision.py` |
| 7 Costs | `stack`, `mirror`, `cost_tensor` | `puzzle/match.py` |
| 8 Assembly | `infer_dims`, `feasibility`, `pair_costs`, `relaxation_labeling`, `greedy`, `refine`, `total_cost` | `puzzle/assemble.py` |
| 9 Output | `place_pieces`, `assemble_image`, `assembled`, `contours`, `curvature`, `edge_profiles`, `segmentation`; `evaluate` | `puzzle/render.py`, `puzzle/assemble.py` |
| Wiring | `solve` | `puzzle/pipeline.py` |
| CLI | `main`, `write_outputs`, `truth_positions` | `solve.py` |
