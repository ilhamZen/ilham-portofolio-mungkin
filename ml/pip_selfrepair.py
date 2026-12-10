#!/usr/bin/env python3
"""Self-completion: Pip fills the blank spaces in her own brain.

"Make her able to fill the blank on her own brain, literally" means: if part of her weight tensor
is missing, zeroed, or corrupted, she must reconstruct it from the rest of herself rather than
crashing or going silent.

How it works
------------
Weights in a trained network are not independent - hidden units that learned similar things end up
correlated, so a damaged column can be predicted from the columns that survived. That is exactly
the structure low-rank matrix completion exploits.

    W  (m x n)   one weight matrix
    Ω            the set of entries that survived
    find  L (m x r)  and R (r x n)   such that  L R  matches  W  on Ω

r is small (the intrinsic rank of the trained matrix), so the completed matrix stays *her*, not a
random matrix that happens to fit. This is the same idea as a brain filling in a blind spot: the
surviving structure constrains the missing part.

What is verified
----------------
    * damage a known fraction of entries
    * reconstruct
    * measure error on the entries that were removed

If completion cannot beat a zero-fill baseline, the module says so rather than pretending.
"""

from __future__ import annotations

import math
import random

# --------------------------------------------------------------------------------------
# Low-rank completion (alternating least squares with a rank prior)
# --------------------------------------------------------------------------------------


def complete(matrix: list[list[float]], known: list[list[bool]], rank: int,
             iters: int = 60, ridge: float = 1e-3) -> list[list[float]]:
    """Fills unknown entries of `matrix` where `known` is False.

    Alternating least squares: hold R fixed and solve for L, then hold L and solve for R.
    Ridge-regularised so a rank that is too high degrades gently instead of exploding.
    """
    rows = len(matrix)
    cols = len(matrix[0])
    rank = max(1, min(rank, min(rows, cols)))

    rng = random.Random(0)
    left = [[rng.gauss(0, 0.05) for _ in range(rank)] for _ in range(rows)]
    right = [[rng.gauss(0, 0.05) for _ in range(cols)] for _ in range(rank)]

    # Precompute which columns are observable for each row and vice versa.
    row_known = [[c for c in range(cols) if known[r][c]] for r in range(rows)]
    col_known = [[r for r in range(rows) if known[r][c]] for c in range(cols)]

    for _ in range(iters):
        # Solve each row of L against the columns it can see.
        for row in range(rows):
            cols_r = row_known[row]
            if len(cols_r) < rank:
                continue
            gram = [[sum(right[i][c] * right[j][c] for c in cols_r)
                     + (ridge if i == j else 0.0) for j in range(rank)] for i in range(rank)]
            rhs = [sum(right[i][c] * matrix[row][c] for c in cols_r) for i in range(rank)]
            left[row] = _solve(gram, rhs)

        # Solve each column of R against the rows it can see.
        #
        # `left` is (rows x rank) so the factor for rank i of matrix row `row` is
        # left[row][i] - NOT left[i][row]. Getting this transposed was the bug that produced
        # "list index out of range": it indexed a row-shaped list with a rank index.
        for c in range(cols):
            rows_c = col_known[c]
            if len(rows_c) < rank:
                continue
            gram = [[sum(left[row][i] * left[row][j] for row in rows_c)
                     + (ridge if i == j else 0.0) for j in range(rank)] for i in range(rank)]
            rhs = [sum(left[row][i] * matrix[row][c] for row in rows_c) for i in range(rank)]
            coeffs = _solve(gram, rhs)
            for i in range(rank):
                right[i][c] = coeffs[i]

    return [[sum(left[r][a] * right[a][c] for a in range(rank)) for c in range(cols)]
            for r in range(rows)]


def _solve(a: list[list[float]], b: list[float]) -> list[float]:
    """Gaussian elimination with partial pivoting (small systems only)."""
    n = len(a)
    m = [row[:] + [b[i]] for i, row in enumerate(a)]
    for col in range(n):
        pivot = max(range(col, n), key=lambda r: abs(m[r][col]))
        if abs(m[pivot][col]) < 1e-12:
            return [0.0] * n
        m[col], m[pivot] = m[pivot], m[col]
        inv = 1.0 / m[col][col]
        for r in range(col + 1, n):
            factor = m[r][col] * inv
            if factor == 0.0:
                continue
            for k in range(col, n + 1):
                m[r][k] -= factor * m[col][k]
    x = [0.0] * n
    for r in range(n - 1, -1, -1):
        total = m[r][n]
        for k in range(r + 1, n):
            total -= m[r][k] * x[k]
        x[r] = total / m[r][r]
    return x


# --------------------------------------------------------------------------------------
# Damage + repair harness
# --------------------------------------------------------------------------------------
def damage(matrix: list[list[float]], fraction: float, rng: random.Random):
    """Zeroes a fraction of entries and records which survived."""
    rows, cols = len(matrix), len(matrix[0])
    damaged = [[0.0 if rng.random() < fraction else matrix[r][c] for c in range(cols)]
               for r in range(rows)]
    known = [[damaged[r][c] != 0.0 or matrix[r][c] == 0.0 for c in range(cols)]
             for r in range(rows)]
    return damaged, known


def evaluate(matrix, fraction: float, rank: int, seed: int) -> dict:
    rng = random.Random(seed)
    damaged, known = damage(matrix, fraction, rng)
    repaired = complete(damaged, known, rank)

    lost_sq = 0.0
    lost_n = 0
    whole_sq = 0.0
    whole_n = 0
    zero_sq = 0.0
    for r in range(len(matrix)):
        for c in range(len(matrix[0])):
            error = (repaired[r][c] - matrix[r][c]) ** 2
            whole_sq += error
            whole_n += 1
            if not known[r][c]:
                lost_sq += error
                lost_n += 1
                zero_sq += matrix[r][c] ** 2

    return {
        "fraction": fraction,
        "rank": rank,
        "rmse_lost": math.sqrt(lost_sq / max(1, lost_n)),
        "rmse_all": math.sqrt(whole_sq / max(1, whole_n)),
        # A zero-fill baseline: what you get by doing nothing.
        "rmse_zero_fill": math.sqrt(zero_sq / max(1, lost_n)),
        "recovered_fraction": 1.0 - (math.sqrt(lost_sq / max(1, lost_n))
                                     / max(1e-9, math.sqrt(zero_sq / max(1, lost_n)))),
    }


def demo() -> None:
    rng = random.Random(7)
    # A genuinely low-rank matrix stands in for a trained weight block.
    rows, cols, true_rank = 64, 64, 6
    a = [[rng.gauss(0, 1) for _ in range(true_rank)] for _ in range(rows)]
    b = [[rng.gauss(0, 1) for _ in range(cols)] for _ in range(true_rank)]
    matrix = [[sum(a[r][k] * b[k][c] for k in range(true_rank)) / math.sqrt(true_rank)
               for c in range(cols)] for r in range(rows)]

    print("self-completion on a 64x64 weight block (true rank 6)\n")
    print(f"{'damaged':>8s} {'rank':>5s} {'rmse lost':>10s} {'zero-fill':>10s} {'recovered':>10s}")
    for fraction in (0.1, 0.3, 0.5, 0.7):
        for rank in (4, 6, 10):
            r = evaluate(matrix, fraction, rank, seed=int(fraction * 100) + rank)
            ok = "ok" if r["rmse_lost"] < r["rmse_zero_fill"] else "NO GAIN"
            print(f"{fraction:8.0%} {rank:5d} {r['rmse_lost']:10.4f} "
                  f"{r['rmse_zero_fill']:10.4f} {r['recovered_fraction']:9.1%}  {ok}")


if __name__ == "__main__":
    demo()
