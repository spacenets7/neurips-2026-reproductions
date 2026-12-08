"""Exact two-query population weights for the fixed-support FastRP law."""

from fractions import Fraction
from itertools import product
import json
from math import comb, isqrt, pi


def expected_weights(n, s, basis, squared_scale):
    gram = [[Fraction(0) for _ in basis] for _ in basis]
    total_probability = Fraction(0)
    # Other coordinates contribute only to the support count. The common
    # magnitude of each selected entry cancels during row normalization.
    for column in product((-1, 0, 1), repeat=2):
        hits = sum(entry != 0 for entry in column)
        outside = s - hits
        if not 0 <= outside <= n - 2:
            continue
        probability = Fraction(comb(n - 2, outside), comb(n, s) * 2**hits)
        total_probability += probability
        features = [max(0, sum(a * b for a, b in zip(row, column))) for row in basis]
        for i in range(len(basis)):
            for j in range(len(basis)):
                gram[i][j] += probability * squared_scale * features[i] * features[j]
    assert total_probability == 1
    assert all(gram[i][i] == Fraction(s, 2 * n) for i in range(len(basis)))
    return [[entry / sum(row) for entry in row] for row in gram]


def main():
    n = 100
    s = isqrt(n)
    # Both scaled bases have the identity as their input Gram matrix.
    coordinate = expected_weights(n, s, ((1, 0), (0, 1)), Fraction(1))
    rotated = expected_weights(n, s, ((1, 1), (1, -1)), Fraction(1, 2))
    a, b = coordinate[0][1], rotated[0][1]
    assert a == Fraction(s - 1, 2 * (n - 1) + s - 1)
    assert b == Fraction(n - s, 2 * (n - 1) + n - s)
    assert a != b
    print(json.dumps({
        "ambient_dimension": n,
        "nonzeros_per_column": s,
        "both_input_grams": [[1, 0], [0, 1]],
        "sparse_coordinate_cross_weight": str(a),
        "sparse_rotated_cross_weight": str(b),
        "gaussian_cross_weight_for_either_pair": 1 / (pi + 1),
    }, indent=2))


if __name__ == "__main__":
    main()
