"""ellis.compile_sampler: routing by certificate, result layout on both routes, and the C++ masked frame and Clifft
sampling the same distributions (exactly with deterministic loss, statistically with random loss and noise)."""
import frame_oracle as fo
import numpy as np
import pytest
import stim
from ellis.certify import Certificate, LossModel, certify
from ellis.check_exact import mark_losses, same_distribution
from ellis.noise import surface_memory
from ellis.sampler import route
from test_frame import close, random_circuit, random_losses, with_loss_checks

import ellis
from ellis import _clifft
from ellis import frame as mf

METHODS = ["frame", "clifft"]
# Contextual: no single reference fits every loss pattern of its markers (test_certify's contradiction circuit).
CONTEXTUAL = stim.Circuit("RX 2\nCX 2 0\nI_ERROR[loss](0.1) 2 0\nCZ 0 2\nI_ERROR[loss](0.1) 0 2\nCX 2 0\n"
                          "I_ERROR[loss](0.1) 2 0\nMX 1\nCX 1 2\nI_ERROR[loss](0.1) 1 2\nMX 1")


def test_routes_by_certificate():
    s = ellis.compile_sampler(surface_memory(3, 3, 1e-3, 1e-2), seed=1)
    assert (s.method, s.certificate.verdict, s.certificate.method) == ("frame", "proven", "frame-css")
    s = ellis.compile_sampler(CONTEXTUAL, seed=1)
    assert (s.method, s.certificate.verdict) == ("clifft", "contextual") and "contextual" in s.reason
    # proven only with a gauge, which the C++ frame does not apply: Clifft samples it exactly (qubit 0 ends in |->)
    gauged = stim.Circuit("RX 0 1 2\nCZ 0 1 1 2 0 2\nCZ 0 1 1 2 0 2\nS 0\nS 0\nMX 0 1 2")
    cert = certify(gauged, LossModel(after="any", noiseless_loss_free=False, from_start=True))
    s = ellis.compile_sampler(gauged, certificate=cert, seed=1)
    assert cert.method == "diagonal-blocks+gauge" and s.method == "clifft"
    assert (s.sample(100).measurements == [1, 0, 0]).all()
    for verdict in ("contextual", "consistent_on_family", "outside-assumptions"):
        assert route(Certificate(verdict, "exact-search", np.zeros(3, bool)))[0] == "clifft"
    assert route(Certificate("proven", "frame-css", np.zeros(3, bool)))[0] == "frame"


def test_explicit_methods_skip_certify():
    for method in METHODS:
        s = ellis.compile_sampler(CONTEXTUAL, method=method, seed=1)
        assert s.method == method and s.certificate is None
    with pytest.raises(ValueError):
        ellis.compile_sampler(CONTEXTUAL, method="numpy")


@pytest.mark.parametrize("method", ["auto", *METHODS])
@pytest.mark.parametrize("text", ["R 0 1\nMPP X0*X1", "M 0\nCX rec[-1] 1", "R 0\nHERALDED_ERASE[x](0.1) 0\nM 0"])
def test_rejects_non_clifford_operations(method, text):
    with pytest.raises(ValueError):
        ellis.compile_sampler(stim.Circuit(text), method=method)


@pytest.mark.parametrize("method", ["auto", *METHODS])
def test_rejects_a_misspelled_loss_marker(method):
    with pytest.raises(ValueError, match="unknown tag `los` on `I_ERROR`"):
        ellis.compile_sampler(stim.Circuit("R 0\nI_ERROR[los](0.01) 0\nM 0"), method=method)


def test_auto_certifies_only_the_marked_losses():
    # contextual under PESSIMISTIC (certify's default without markers), but sampling never loses an atom here
    unmarked = stim.Circuit("RX 2\nCX 2 0\nCZ 0 2\nCX 2 0\nMX 1\nCX 1 2\nMX 1")
    assert certify(unmarked, n_random=0).verdict == "contextual"
    s = ellis.compile_sampler(unmarked, seed=1)
    assert (s.method, s.certificate.verdict) == ("frame", "proven")
    assert ellis.compile_sampler(unmarked, certify_options={"model": certify(unmarked).model}).method == "clifft"


@pytest.mark.parametrize("method", METHODS)
def test_result_layout_and_bit_packing(method):
    c = surface_memory(3, 3, 0.01, 0.02)
    n, M, D, O = 300, c.num_measurements, c.num_detectors, c.num_observables
    s = ellis.compile_sampler(c, method=method, seed=5)
    assert (s.num_qubits, s.num_measurements, s.num_detectors, s.num_observables) == (c.num_qubits, M, D, O)
    r = s.sample(n)
    assert [x.shape for x in (r.measurements, r.detectors, r.observables, r.heralds)] == [(n, M), (n, D), (n, O), (n, M)]
    assert all(x.dtype == bool for x in (r.measurements, r.detectors, r.observables, r.heralds))
    packed = ellis.compile_sampler(c, method=method, seed=5).sample(n, bit_packed=True)
    for name in ("measurements", "detectors", "observables", "heralds"):
        a, b = getattr(r, name), getattr(packed, name)
        assert b.dtype == np.uint8 and (np.packbits(a, axis=1, bitorder="little") == b).all(), name
    r = s.sample(n, bit_packed=True, threads=2)
    assert [x.shape for x in (r.measurements, r.detectors, r.observables, r.heralds)] == [
        (n, (M + 7) // 8), (n, (D + 7) // 8), (n, 1), (n, (M + 7) // 8)]


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("bit_packed", [False, True])
@pytest.mark.parametrize("reload", [False, True])
def test_detectors_are_stims_m2d_of_the_measurements(method, bit_packed, reload):
    # Pauli gates, an inverted readout and MPAD make the detector constants nonzero on the frame route
    c = stim.Circuit("R 0 1\nX 0\nM 0 !1\nMPAD 1\nDETECTOR rec[-3]\nDETECTOR rec[-2]\nDETECTOR rec[-1]\n"
                     "OBSERVABLE_INCLUDE(0) rec[-3] rec[-1]") + surface_memory(3, 3, 0.02, 0.03)
    if reload:
        c = fo.reload_at_resets(c)[0]
    r = ellis.compile_sampler(c, method=method, seed=8).sample(3000, bit_packed=bit_packed, threads=2)
    d, o = c.compile_m2d_converter().convert(measurements=r.measurements, separate_observables=True, bit_packed=bit_packed)
    assert (d == r.detectors).all() and (o == r.observables).all()
    assert r.detectors.any() and r.observables.any() and r.heralds.any()


@pytest.mark.parametrize("method", METHODS)
def test_noiseless_lossless_detectors_are_zero(method):
    # raw parities are 1 here (X, `M !q`, MPAD 1); detection events are relative to the noiseless reference
    c = stim.Circuit("R 0 1\nX 0\nM 0 !1\nMPAD 1\nDETECTOR rec[-3]\nDETECTOR rec[-2]\nDETECTOR rec[-1]\n"
                     "OBSERVABLE_INCLUDE(0) rec[-3] rec[-1]") + surface_memory(3, 3, 0.0, 0.0)
    s = ellis.compile_sampler(c, method=method, seed=2)
    for r in (s.sample(200), s.sample(200, bit_packed=True)):
        assert not r.detectors.any() and not r.observables.any() and not r.heralds.any()


def frame_and_clifft(c, losses, n):
    """Measurements and heralds of `c` with `losses` (p = 1 markers) from the masked frame, given this loss pattern's
    exact reference, and from Clifft."""
    marked = mark_losses(c, losses)
    exact = Certificate("proven", "frame-css", mf.strip_loss(mf.explicit_lossy_circuit(c, losses)).reference_sample())
    out = []
    for method in METHODS:
        r = ellis.compile_sampler(marked, method=method, certificate=exact, seed=3).sample(n)
        out.append((r.measurements, r.heralds))
    return out


@pytest.mark.parametrize("text,losses", [
    ("RX 0\nR 1\nCX 0 1\nMR 0 1\nCX 0 1\nH 1\nM 0 1", {2: [0]}),                 # MR on a lost qubit keeps it lost
    ("RX 0\nR 1\nCX 0 1\nM 0\nI_ERROR[reload] 0\nRX 0\nCZ 0 1\nMX 0 1", {2: [0]}),  # reload, then entangled again
    ("RX 0 1\nCX 0 1\nMPAD 1 0\nM !0\nMX !1", {1: [1]}),                         # MPAD, inverted readout of a lost qubit
    ("RX 0\nR 1 2\nCX 0 1\nCX 1 2\nCZ 0 2\nH 0\nM 0 1 2", {1: [1]}),             # gates with a lost partner
    ("R 0 1\nX 0\nI_ERROR[reload] 0\nCX 0 1\nM 0 1", {-1: [0]}),                 # reload of an atom lost from the start
    ("RX 0\nI_ERROR[reload] 0\nMX 0", {}),                                        # a present atom keeps its state
    ("RX 0\nR 1\nCX 0 1\nHERALDED_ERASE[herald_loss_event](0) 0 1\nM 0 1", {2: [0]}),    # a loss check
])
def test_frame_and_clifft_agree_exactly_on_deterministic_loss(text, losses):
    c = stim.Circuit(text)
    (a, ha), (b, hb) = frame_and_clifft(c, losses, c.num_measurements + 64)
    assert same_distribution(a, b) and (ha == hb).all() and (ha == ha[0]).all()


def test_frame_and_clifft_agree_exactly_on_random_circuits():
    rng = np.random.default_rng(31)
    for t in range(90):
        c = random_circuit(rng, reload_markers=t % 3 == 0, partner_noise=t % 2 == 0)
        if t % 2:
            c, _ = fo.reload_at_resets(c)
        losses = random_losses(rng, c, 1, 4)
        (a, ha), (b, hb) = frame_and_clifft(c, losses, c.num_measurements + 64)
        assert same_distribution(a, b) and (ha == hb).all(), (str(c), losses)


@pytest.mark.parametrize("method", METHODS)
def test_two_qubit_noise_skips_a_present_partner_of_a_lost_atom(method):
    n = 40000
    r = ellis.compile_sampler(stim.Circuit("R 0 1\nI_ERROR[loss](0.5) 0\nDEPOLARIZE2(0.3) 0 1\nM 0 1"),
                              method=method, seed=4).sample(n)
    lost = r.heralds[:, 0]
    assert not r.heralds[:, 1].any() and not r.measurements[lost, 1].any()
    assert close(r.measurements[~lost, 1].mean(), np.array(0.3 * 8 / 15), (~lost).sum())   # X or Y on qubit 1


@pytest.mark.parametrize("method", ["auto", *METHODS])
def test_loss_check_reads_the_loss_and_readout_sets_lost_readouts(method):
    c = stim.Circuit("R 0 1\nI_ERROR[loss](1) 0\nHERALDED_ERASE[herald_loss_event](0) 0 1\nM 0 1")
    r = ellis.compile_sampler(c, method=method, readout=ellis.Readout(lost=(1, 0, 0)), seed=1).sample(500)
    assert (r.measurements == [1, 0, 0, 0]).all() and not r.heralds.any()


def readouts_after_checks(c):
    """(record index of the last loss check of q before the readout, or None; record index of the readout) for every
    readout of q in `c`."""
    last, pairs, m = {}, [], 0
    for inst in c.flattened():
        if inst.name == "MPAD" or stim.gate_data(inst.name).produces_measurements:
            for t in inst.targets_copy():
                if mf.is_loss_check(inst):
                    last[t.value] = m
                elif inst.name != "MPAD":
                    pairs.append((last.get(t.value), m))
                m += 1
    return pairs


@pytest.mark.parametrize("method", ["auto", *METHODS])
def test_loss_check_is_the_herald_of_later_readouts(method):
    c = with_loss_checks(surface_memory(3, 3, 0.01, 0.03))
    s = ellis.compile_sampler(c, method=method, seed=5)
    assert s.method == ("frame" if method == "auto" else method)
    r = s.sample(4000)
    pairs = readouts_after_checks(c)
    assert r.heralds.any() and all(chk is not None for chk, _ in pairs[-9:])
    for chk, m in pairs:
        assert (r.heralds[:, m] == (r.measurements[:, chk] if chk is not None else 0)).all()


@pytest.mark.parametrize("method", ["auto", *METHODS])
def test_lost_partner_pauli_flips_the_present_partner(method):
    c = stim.Circuit("R 0 1\nI_ERROR[loss](1) 0\nCZ 0 1\nII_ERROR[loss_interaction](1, 0, 0) 0 1\nM 1")
    assert ellis.compile_sampler(c, method=method, seed=1).sample(300).measurements.all()


@pytest.mark.parametrize("method", METHODS)
def test_partner_noise_rates(method):
    n = 40000
    c = stim.Circuit("R 0 1 2\nI_ERROR[loss](0.5) 0\nII_ERROR[loss_interaction](0.2, 0.1, 0.3) 0 1 1 0\n"
                     "E(0.3) X0 X2\nELSE_CORRELATED_ERROR(0.5) X1 X2\nM 0 1 2")
    r = ellis.compile_sampler(c, method=method, seed=8).sample(n)
    lost = r.heralds[:, 0]
    assert not r.heralds[:, 1:].any()
    flips = np.array([r.measurements[lost, 1].mean(), r.measurements[~lost, 1].mean(), r.measurements[:, 2].mean()])
    x1 = 0.3   # X or Y from the partner Pauli, on qubit 1 where qubit 0 is lost
    e = 0.5 * 0.7
    expected = np.array([x1 * (1 - e) + (1 - x1) * e, e, 0.3 + e])
    assert close(flips, expected, min(lost.sum(), (~lost).sum()))


@pytest.mark.parametrize("method", METHODS)
def test_lost_readouts_follow_the_readout(method):
    n, c = 40000, stim.Circuit("R 0\nI_ERROR[loss](0.5) 0\nHERALDED_ERASE[herald_loss_event](0) 0\nH 0\nM 0")
    r = ellis.compile_sampler(c, method=method, readout=ellis.Readout((0.2, 0.5, 0.3)), seed=7).sample(n)
    lost, m, h = r.measurements[:, 0], r.measurements[:, 1], r.heralds[:, 1]
    assert not h[~lost].any() and close(m[~lost].mean(), np.array(0.5), (~lost).sum())
    rates = np.array([h[lost].mean(), (m & ~h)[lost].mean(), (m & h)[lost].mean()])
    assert close(rates, np.array([0.3, 0.5, 0.15]), lost.sum())


@pytest.mark.parametrize("text", [
    "R 0 1\nX 0\nI_ERROR[loss](0.5) 0\nI_ERROR[reload] 0\nH 0\nCX 0 1\nM 0 1",
    "R 0 1\nX 0\nI_ERROR[loss](0.5) 0\nI_ERROR[reload](0.4) 0\nH 0\nCX 0 1\nM 0 1",
])
def test_frame_and_clifft_agree_on_random_reloads(text):
    n, c = 20000, stim.Circuit(text)
    (a, ha), (b, hb) = frame_and_clifft(c, {}, n)
    assert close(a.mean(0), b.mean(0), n) and close(ha.mean(0), hb.mean(0), n)
    for m, h in ((a, ha), (b, hb)):
        assert (m[~h[:, 0], 0] == m[~h[:, 0], 1]).all()        # a present or reloaded atom stays correlated


@pytest.mark.parametrize("reload", [False, True])
def test_frame_and_clifft_agree_on_lossy_surface_memory(reload):
    c, n = surface_memory(3, 3, 0.01, 0.03), 20000
    if reload:
        c = fo.reload_at_resets(c)[0]
    s = ellis.compile_sampler(c, seed=6)
    assert s.method == "frame"
    a = s.sample(n)
    b = ellis.compile_sampler(c, method="clifft", seed=6).sample(n)
    assert close(a.detectors.mean(0), b.detectors.mean(0), n) and close(a.heralds.mean(0), b.heralds.mean(0), n)
    assert close(a.observables.mean(0), b.observables.mean(0), n) and 0.1 < a.heralds.any(1).mean() < 0.99


def test_clifft_online_active_width_stays_small_on_lossy_clifford_circuits():
    program = _clifft.Backend(surface_memory(5, 5, 1e-3, 1e-2), seed=1).program
    stats = program.sample(2000, seed=1, collect_stats=True).stats
    assert stats.strategy == "online" and stats.peak_active_width <= 1


def test_pair_loss_loses_both_atoms_and_has_no_clifft_form():
    c = stim.Circuit("R 0 1 2 3 4 5 6\nII_ERROR[loss2](0.5) 0 1 2 3\nI_ERROR[loss_all](0.2) 4 5 6\nM 0 1 2 3 4 5 6")
    s = ellis.compile_sampler(c, seed=1)
    h = s.sample(20000).heralds
    assert s.method == "frame" and (h[:, 0] == h[:, 1]).all() and (h[:, 2] == h[:, 3]).all()
    assert (h[:, 4:] == h[:, 4:5]).all()
    rates = np.array([h[:, 0].mean(), (h[:, 0] & h[:, 2]).mean(), h[:, 4].mean()])
    assert close(rates, np.array([0.5, 0.25, 0.2]), 20000)
    for method in ("clifft",):
        with pytest.raises(ValueError, match="loss2"):
            ellis.compile_sampler(c, method=method)


def test_frame_only_instruction_without_a_proven_reference_raises():
    with pytest.raises(ValueError, match="runs only on the masked frame"):
        ellis.compile_sampler(CONTEXTUAL + stim.Circuit("II_ERROR[loss2](0.1) 0 1"))
    assert ellis.compile_sampler(CONTEXTUAL + stim.Circuit("II_ERROR[loss2](0.1) 0 1"), method="frame").method == "frame"


def test_heralded_errors_skip_lost_targets_and_match_stim_without_loss():
    c = stim.Circuit("R 0 1\nI_ERROR[loss](1) 0\nHERALDED_ERASE(1) 0 1\nHERALDED_PAULI_CHANNEL_1(0, 1, 0, 0) 0 1\nM 0 1")
    r = ellis.compile_sampler(c, seed=1).sample(2000)
    assert (r.measurements[:, :4] == [0, 1, 0, 1]).all() and (r.heralds[:, :4] == 0).all()
    n = 40000
    plain = stim.Circuit("RX 0\nR 1\nCX 0 1\nHERALDED_ERASE(0.2) 0\nHERALDED_PAULI_CHANNEL_1(0.05, 0.1, 0.15, 0.2) 1\n"
                         "DEPOLARIZE1(0.1) 0\nCX 0 1\nH 0\nM 0 1")
    a = ellis.compile_sampler(plain, seed=2).sample(n).measurements
    b = plain.compile_sampler(seed=3).sample(n)
    assert close(a.mean(0), b.mean(0), n) and close((a[:, 2] ^ a[:, 3]).mean(), (b[:, 2] ^ b[:, 3]).mean(), n)
