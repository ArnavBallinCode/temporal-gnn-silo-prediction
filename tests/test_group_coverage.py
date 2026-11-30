from collections import Counter

import numpy as np

from research.group_coverage.pilot import features, matched_histories


def test_matched_loss_preserves_events_and_candidate_rows():
    history = [(age, (p, p+1, p+2)) for age in (1, 3) for p in range(20)]
    person, random = matched_histories(history, np.random.default_rng(42))
    assert 0 < len(person) == len(random) < len(history)
    assert Counter(random) <= Counter(history)
    surviving = {g for _, g in person}
    assert all((g in surviving) == (event in person) for event in history for _, g in [event])
    groups = [(0, 1, 2), (90, 91, 92)]
    np.testing.assert_allclose(features(history, groups), [[np.log1p(2), 1], [0, 5]])
