from nprime.lehmer.bnb import run as bnb
from nprime.lehmer.index2 import search
from nprime import opn_two, opn_big, harish_level


def test_bnb_reproduces_hagis_and_5370():
    assert bnb(14, y_max=200000)['omega_lower_bound'] == 1991
    assert bnb(24, y_max=2000000)['omega_lower_bound'] == 5370


def test_index2_small():
    for r in range(2, 12):
        assert search(r)['found'] == []


def test_two_fake_finds_known_spoofs_in_disguise():
    r = opn_two.run(1201)
    assert {(x['s'], x['x'], x['y']) for x in r['rows']} >= {(231, 22021, 13), (693, -127, 19)}
    assert all(x['kind'] != 'two fakes' for x in r['rows'])


def test_big_square_pass_finds_descartes_and_voight():
    r = opn_big.run(1, 2 * 10 ** 5, log=None)
    assert sorted(h['x'] for h in r['hits']) == [-127, 22021]


def test_congruence_bias_small():
    r = harish_level.run(1500, levels=(1, 2))
    assert abs(r['rows'][0]['B_from_psi1'] + 2) < 0.2 and abs(r['rows'][1]['B_from_psi1'] + 4) < 0.4
