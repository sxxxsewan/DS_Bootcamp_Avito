"""Paired, day-stratified search-level bootstrap."""
import numpy as np
from .evaluation import evaluate


def compare(labels, baseline, challenger, repetitions=10_000, seed=42, batch=32):
    if repetitions < 1 or batch < 1:
        raise ValueError('Repetitions and batch must be positive')
    _, a = evaluate(labels, baseline)
    _, b = evaluate(labels, challenger)
    a, b = a.dropna(subset=['ndcg']), b.dropna(subset=['ndcg'])
    if a.empty or not a.index.equals(b.index) or not a.day.equals(b.day):
        raise ValueError('No matching evaluated searches')
    paired = a[['day', 'ndcg']].rename(columns={'ndcg': 'baseline'}).assign(challenger=b.ndcg)
    paired['delta'] = paired.challenger - paired.baseline

    def summary(p):
        return dict(groups=len(p), baseline=float(p.baseline.mean()), challenger=float(p.challenger.mean()),
                    delta=float(p.delta.mean()), absolute_delta=abs(float(p.delta.mean())),
                    improved=int(p.delta.gt(0).sum()), degraded=int(p.delta.lt(0).sum()),
                    unchanged=int(p.delta.eq(0).sum()))

    rng = np.random.default_rng(seed)
    combined = np.zeros(repetitions)
    by_day = {}
    for day, group in paired.groupby('day', sort=True):
        d = group.delta.to_numpy()
        totals = np.zeros(repetitions)
        # Exact shortcut for a degenerate stratum.
        if np.all(d == d[0]):
            totals.fill(d[0] * len(d))
        else:
            for start in range(0, repetitions, batch):
                size = min(batch, repetitions - start)
                totals[start:start + size] = d[rng.integers(len(d), size=(size, len(d)), dtype=np.int32)].sum(axis=1)
        combined += totals
        by_day[str(day)] = summary(group) | {'ci95': np.quantile(totals / len(d), [.025, .975]).tolist()}
    return summary(paired) | {'ci95': np.quantile(combined / len(paired), [.025, .975]).tolist(),
                              'by_day': by_day, 'repetitions': repetitions, 'seed': seed}, paired
