from collections import defaultdict

import numpy as np

from research.first_teams.experiment import examples


def test_prior_collaboration_and_overlapping_triangles():
    papers = defaultdict(list, {
        1989: [(1, 2), (1, 3), (2, 3), (3, 4)],
        1991: [(1, 2, 3, 9), (1, 3, 4)],
        1992: [(2, 3, 4)],
    })
    x, y = examples(papers, 1990, {(1, 3, 4)})
    # One triangle and one open wedge. Prior group and out-of-horizon
    # outcomes cannot generate a positive. Future outsider is not a candidate.
    assert x.shape == (2, 21)
    np.testing.assert_array_equal(y, [True, False])
    assert list(x[0, 3:9]) == [1, 1, 1, 1, 1, 1]
    assert list(x[1, 3:9]) == [1, 1, 1, 1, 0, 6]
