"""Learn log cardinality from unordered range predicates. CPU only."""
import argparse
import json
import sqlite3
from pathlib import Path

import numpy as np

COLS = ("price", "area", "age", "distance")
N = 12000
SAMPLE = 128


def housing(seed, shift=False):
    """Synthetic integer percentiles. Shift changes the price/area relationship."""
    rng = np.random.default_rng(seed)
    area, age, dist, noise = rng.normal(size=(4, N))
    price = (0.82 if not shift else -0.3) * area - .34 * dist - .18 * age + .26 * noise
    raw = np.stack([price, area, age, dist], axis=1)
    return raw.argsort(axis=0).argsort(axis=0) * 100 // N


def queries(seed, count):
    rng = np.random.default_rng(seed)
    lo = rng.integers(0, 90, (count, 4))
    hi = np.minimum(99, lo + rng.integers(4, 64, lo.shape))
    # Remove zero to two predicates. At least two columns always participate.
    order = rng.random(lo.shape).argsort(axis=1)
    drop = order < rng.integers(0, 3, (count, 1))
    lo[drop], hi[drop] = 0, 99
    return np.stack([lo, hi], axis=-1)


def features(q):
    lo, hi = q[:, :, 0], q[:, :, 1] + 1
    width = (hi - lo) / 100
    ids = np.broadcast_to(np.eye(4), (len(q), 4, 4))
    x = np.concatenate([ids, np.stack([lo / 100, hi / 100, width,
                                        np.log(width)], axis=2)], axis=2)
    return x * (width < 1)[:, :, None]


def counts(data, q):
    # Each row mask is an integer bitset. Intersections run in native code.
    masks = [[int.from_bytes(np.packbits(col < k)) for k in range(101)]
             for col in data.T]
    out = []
    for query in q:
        bits = -1
        for table, (lo, hi) in zip(masks, query):
            bits &= table[hi + 1] ^ table[lo]
        out.append(bits.bit_count())
    return np.array(out)


def sql_count(db, query):
    where = " AND ".join(f"{col} BETWEEN ? AND ?" for col in COLS)
    return db.execute("SELECT COUNT(*) FROM homes WHERE " + where,
                      query.flatten().tolist()).fetchone()[0]


def verify_sql(data, q):
    with sqlite3.connect(":memory:") as db:
        db.execute("CREATE TABLE homes(price INT, area INT, age INT, distance INT)")
        db.executemany("INSERT INTO homes VALUES(?,?,?,?)", data.tolist())
        np.testing.assert_array_equal(counts(data, q), [sql_count(db, a) for a in q])


class SetNet:
    """Shared predicate encoder, symmetric sum and nonlinear regression head."""
    def __init__(self, seed=42):
        self.rng = np.random.default_rng(seed)
        def weight(a, b):
            return self.rng.normal(0, np.sqrt(2 / a), (a, b))
        self.params = [weight(8, 64), np.zeros(64), weight(64, 64),
                       np.zeros(64), weight(64, 1), np.zeros(1)]

    def forward(self, x):
        w, b, v, c, u, d = self.params
        mask = x[:, :, :4].sum(axis=2, keepdims=True)
        h = np.maximum(0, x @ w + b) * mask
        pooled = h.sum(axis=1)
        z = np.maximum(0, pooled @ v + c)
        return (z @ u + d).ravel(), (h, pooled, z)

    def gradients(self, x, y):
        pred, (h, pooled, z) = self.forward(x)
        _, _, v, _, u, _ = self.params
        diff = (pred - y)[:, None] * (2 / len(x))
        dz = (diff @ u.T) * (z > 0)
        dh = (dz @ v.T)[:, None, :] * (h > 0)
        return [x.reshape(-1, 8).T @ dh.reshape(-1, 64), dh.sum((0, 1)),
                pooled.T @ dz, dz.sum(0), z.T @ diff, diff.sum(0)]

    def fit(self, x, y, epochs):
        m, s = [[np.zeros_like(p) for p in self.params] for _ in range(2)]
        step = 0
        for epoch in range(epochs):
            order = self.rng.permutation(len(y))
            for start in range(0, len(y), 128):
                idx = order[start:start + 128]
                step += 1
                lr = .003 * (.25 if epoch >= .8 * epochs else 1)
                for i, g in enumerate(self.gradients(x[idx], np.log1p(y[idx]))):
                    m[i] = .9 * m[i] + .1 * g
                    s[i] = .999 * s[i] + .001 * g * g
                    self.params[i] -= lr * (m[i] / (1 - .9 ** step)) / (
                        np.sqrt(s[i] / (1 - .999 ** step)) + 1e-8)

    def predict(self, x):
        return np.expm1(np.clip(self.forward(x)[0], 0, np.log1p(N)))


def drift(reference, current):
    """Largest pairwise correlation change in two small table samples."""
    a, b = [np.corrcoef(t[:512].T) for t in (reference, current)]
    return float(np.max(np.abs(a - b)))


def metrics(pred, truth):
    err = np.exp(np.abs(np.log1p(pred) - np.log1p(truth)))
    return {k: round(float(v), 3) for k, v in
            zip(["median", "p95", "p99"], np.quantile(err, [.5, .95, .99]))}


def benchmark(epochs):
    seen = set()
    def unique(seed, size):
        rows = []
        for q in queries(seed, size * 2):
            if q.tobytes() not in seen:
                seen.add(q.tobytes())
                rows.append(q)
                if len(rows) == size:
                    return np.stack(rows)
        raise RuntimeError("Insufficient unique queries")
    train = unique(100, 16000)
    test = unique(200, 2000)
    data = housing(1)
    reference = data
    model = SetNet()
    model.fit(features(train), counts(data, train), epochs)
    assert not set(map(bytes, train)).intersection(map(bytes, test))
    pred = model.predict(features(test))
    result = {"epochs": epochs, "train": len(train), "test_per_scenario": len(test)}
    for name, shift in [("matched", False), ("shifted", True)]:
        data = housing(2, shift)
        verify_sql(data, test[:100])
        truth = counts(data, test)
        independent = N * np.prod((test[:, :, 1] - test[:, :, 0] + 1) / 100, axis=1)
        sample = counts(data[:SAMPLE], test) * N / SAMPLE
        delta = drift(reference, data)
        guarded = independent if delta > .20 else pred
        result[name] = {k: metrics(v, truth) for k, v in
                        [("independence", independent), ("sample128", sample),
                         ("setnet", pred), ("guarded", guarded)]}
        result[name]["max_correlation_change"] = round(delta, 4)
        worst = np.argsort(abs(np.log1p(pred) - np.log1p(truth)))[-1]
        result[name]["worst_case"] = dict(ranges=test[worst].tolist(),
                                          predicted=round(pred[worst], 2),
                                          actual=int(truth[worst]))
    np.savez("weights.npz", *model.params)
    Path("results.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--query", nargs=8, type=int, metavar="BOUND")
    args = parser.parse_args()
    if args.query:
        q = np.array(args.query).reshape(1, 4, 2)
        if (q < 0).any() or (q > 99).any() or (q[:, :, 0] > q[:, :, 1]).any():
            parser.error("Provide four inclusive low/high pairs in 0..99")
        if not Path("weights.npz").exists():
            parser.error("Train the model first: python rowlens.py")
        model = SetNet()
        with np.load("weights.npz") as saved:
            model.params = [saved[f"arr_{i}"] for i in range(6)]
        print("Estimated:", round(model.predict(features(q))[0], 2),
              "Actual:", counts(housing(2), q)[0])
    else:
        benchmark(args.epochs)
