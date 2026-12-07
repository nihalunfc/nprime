import numpy as np

from nprime.onset import SparseNet, cone_stats, predict_onset, random_regular, readout_set


def test_light_cone_is_exact():
    G = random_regular(600, 4, 3)
    inp = np.arange(16)
    out = readout_set(G, inp, k=16)
    d = int(cone_stats(G, inp, out, [1])["d_min"])
    X = np.random.default_rng(0).standard_normal((8, 16))
    for L, blind in ((d - 1, True), (d, False)):
        net = SparseNet([G] * L, inp, out, 3, bias=True, seed=1)
        _, _, lg = net.forward(X)
        assert np.allclose(lg, lg[:, :1]) == blind


def test_predict_onset_matches_graph():
    for n, k in ((512, 6), (2048, 4)):
        G = random_regular(n, k, 11)
        out = readout_set(G, np.arange(64))
        assert int(cone_stats(G, np.arange(64), out, [1])["d_min"]) == predict_onset(n, k)
