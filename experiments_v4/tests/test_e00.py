import math
import unittest

import numpy as np
import pandas as pd
from pandas.testing import assert_frame_equal

from core.bootstrap import compare
from core.evaluation import evaluate
from core.folds import check_grouping, registry


def fixture(target, score, items=None, groups=None, days=None):
    n = len(target)
    labels = pd.DataFrame(dict(search_id=groups or ['s'] * n, item_id=items or list(map(str, range(n))),
                               day=days or [2] * n, target=target))
    return labels, labels[['search_id', 'item_id']].assign(score=score)


class Metric(unittest.TestCase):
    def score(self, *args, **kwargs):
        return evaluate(*fixture(*args, **kwargs))[0]['ndcg']

    def test_perfect(self): self.assertEqual(self.score([0, 3, 1], [-1, 3, 1]), 1)
    def test_reversed(self): self.assertAlmostEqual(self.score([3, 0], [0, 1]), 1 / math.log2(3))
    def test_zero(self):
        aggregate, search = evaluate(*fixture([0, 0], [1, 2]))
        self.assertEqual(aggregate['evaluated_groups'], 0)
        self.assertIsNone(aggregate['ndcg'])
        self.assertTrue(np.isnan(search.ndcg.iloc[0]))

    def test_single_positive(self): self.assertEqual(self.score([1], [4]), 1)
    def test_linear_mixed_short(self):
        got = self.score([0, 1, 3], [0, 2, 1])
        self.assertAlmostEqual(got, (1 + 3 / math.log2(3)) / (3 + 1 / math.log2(3)))
        self.assertNotAlmostEqual(got, (1 + 7 / math.log2(3)) / (7 + 1 / math.log2(3)))

    def test_at_boundary(self):
        self.assertAlmostEqual(self.score([0] * 9 + [3, 0], list(range(12, 1, -1))), 1 / math.log2(11))

    def test_outside_top10(self): self.assertEqual(self.score([0] * 10 + [3], list(range(12, 1, -1))), 0)
    def test_lexical_ties(self): self.assertEqual(self.score([1, 0], [0, 0], ['10', '2']), 1)
    def test_leading_zero(self): self.assertEqual(self.score([1, 0], [0, 0], ['02', '2']), 1)
    def test_macro(self):
        self.assertEqual(self.score([1] + [0] * 10 + [3], [1] + list(range(12, 1, -1)), groups=['a'] + ['b'] * 11), .5)

    def test_duplicate(self):
        a, b = fixture([1, 0], [1, 0])
        for labels, preds in [(a, pd.concat([b, b])), (pd.concat([a, a]), b)]:
            with self.assertRaisesRegex(ValueError, 'Duplicate'): evaluate(labels, preds)

    def test_missing(self):
        a, b = fixture([1, 0], [1, 0])
        with self.assertRaisesRegex(ValueError, 'missing=1'): evaluate(a, b.iloc[:1])

    def test_extra(self):
        a, b = fixture([1, 0], [1, 0])
        with self.assertRaisesRegex(ValueError, 'unexpected=1'): evaluate(a.iloc[:1], b)

    def test_bad_score(self):
        for value in (np.nan, np.inf, -np.inf):
            with self.assertRaisesRegex(ValueError, 'finite'): self.score([1], [value])

    def test_bad_identifier(self):
        a, b = fixture([1, 0], [1, 0])
        for ids in (pd.Series(['a', None], dtype='str'), pd.Series(['a', '']), pd.Series([1, 2])):
            bad = a.assign(item_id=ids)
            with self.assertRaisesRegex(ValueError, 'nonempty string'): evaluate(bad, b)

    def test_permutation(self):
        a, b = fixture([1, 3, 0, 0], [0, 0, 0, 0], ['03', '1', '02', '2'], ['x', 'y', 'y', 'x'])
        assert_frame_equal(evaluate(a, b)[1].sort_index(), evaluate(a.iloc[::-1], b.sample(frac=1, random_state=42))[1].sort_index())

    def test_compare_nonzero_stratified(self):
        a, b = fixture([1, 0, 3, 0, 1, 0], [0, 1, 1, 0, 1, 0], groups=['a', 'a', 'b', 'b', 'c', 'c'], days=[2, 2, 3, 3, 3, 3])
        c = b.assign(score=[1, 0, 1, 0, 1, 0])
        out, _ = compare(a, b, c)
        d = (1 - 1 / math.log2(3)) / 3
        self.assertAlmostEqual(out['delta'], d)
        np.testing.assert_allclose(out['ci95'], [d, d])
        self.assertEqual((out['improved'], out['degraded'], out['unchanged']), (1, 0, 2))
        self.assertEqual(compare(a, b, b)[0]['ci95'], [0, 0])

    def test_bootstrap_nondegenerate(self):
        a, b = fixture([1, 0, 1, 0], [1, 0, 0, 1], groups=['a', 'a', 'b', 'b'])
        c = b.assign(score=[0, 1, 1, 0])
        out, _ = compare(a, b, c, batch=7)
        d = 1 - 1 / math.log2(3)
        np.testing.assert_allclose(out['ci95'], [-d, d])
        self.assertEqual(compare(a, b, c, batch=7)[0], out)

    def test_folds(self):
        a, _ = fixture([1] * 5, [1] * 5, groups=list('abcde'), days=list(range(5)))
        self.assertEqual(registry(a)['T2']['train']['rows'], 2)
        with self.assertRaisesRegex(ValueError, 'spans'): registry(a.assign(search_id=list('aabcd')))
        with self.assertRaisesRegex(ValueError, 'Noncontiguous'): check_grouping(pd.DataFrame({'search_id': ['x', 'y', 'x']}))
