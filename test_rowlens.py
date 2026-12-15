import unittest
import numpy as np
import rowlens as r


class Tests(unittest.TestCase):
    def test_sql(self):
        r.verify_sql(r.housing(77), r.queries(10, 50))

    def test_bounds(self):
        data = r.housing(9)
        q = np.array([[[0, 99]] * 4, [[0, 0]] + [[0, 99]] * 3])
        np.testing.assert_array_equal(r.counts(data, q), [r.N, r.N // 100])

    def test_permutation(self):
        x = r.features(r.queries(34, 40))
        net = r.SetNet()
        np.testing.assert_allclose(net.forward(x)[0], net.forward(x[:, ::-1])[0],
                                   atol=1e-10)

    def test_gradient(self):
        net = r.SetNet()
        x = r.features(r.queries(41, 13))
        y = np.arange(len(x))
        def loss():
            return ((net.forward(x)[0] - y) ** 2).mean()
        for p, g in zip(net.params, net.gradients(x, y)):
            idx = np.unravel_index(abs(g).argmax(), g.shape)
            old = p[idx]
            p[idx] = old + 1e-6
            plus = loss()
            p[idx] = old - 1e-6
            minus = loss()
            p[idx] = old
            self.assertAlmostEqual(g[idx], (plus - minus) / 2e-6, places=5)

    def test_learning(self):
        x = r.features(r.queries(7, 512))
        y = r.counts(r.housing(5), r.queries(7, 512))
        net = r.SetNet()
        def mse():
            return np.mean((net.forward(x)[0] - np.log1p(y)) ** 2)
        before = mse()
        net.fit(x, y, 5)
        self.assertLess(mse(), before)

    def test_drift(self):
        self.assertLess(r.drift(r.housing(1), r.housing(2)), .20)
        self.assertGreater(r.drift(r.housing(1), r.housing(2, True)), .20)
