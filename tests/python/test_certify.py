"""certify(): frame-CSS proofs under a loss model, contradiction witnesses, exact sign constraints, ghost-equivalent
loss slots."""
from pathlib import Path

import frame_oracle as fo
import numpy as np
import pytest
import stim
from ellis.certify import (MARKED, PESSIMISTIC, LossModel, certify, check_reference, circuit_model, constraints,
                           frame_css, loss_family, loss_locations, loss_slots, representative_slots, search)
from ellis._core import MaskFrameSampler
from ellis.check_exact import mark_losses, same_distribution
from ellis.gf2 import Span, to_ints
from ellis.noise import noisy, surface_memory
from test_frame import with_loss_checks

from ellis import frame as mf

LIGHTSTIM_CIRCUITS = Path(__file__).resolve().parents[1] / "fixtures" / "lightstim"


def parity(x):
    return x.bit_count() & 1


def pattern_space(circ, losses, seed, reference):
    """(V_s span, masked-frame sample a_s, exact Stim sample b_s) of the lossy circuit C_s."""
    n = circ.num_measurements + 64
    a = MaskFrameSampler(mark_losses(circ, losses), reference=reference, seed=seed).sample(n)[0]
    b = mf.explicit_lossy_circuit(circ, losses).compile_sampler(seed=seed).sample(n)
    A, B = to_ints(a), to_ints(b)
    V = Span()
    for r in B[1:]:
        V.add(r ^ B[0])
    return V, A[0], B[0]


def rank(vectors):
    piv = {}
    for v in vectors:
        while v:
            h = v.bit_length() - 1
            if h not in piv:
                piv[h] = v; break
            v ^= piv[h]
    return len(piv)


def test_css_memory_is_proven_with_zero_reference():
    c = stim.Circuit.generated("surface_code:rotated_memory_z", distance=3, rounds=3,
                               after_clifford_depolarization=1e-3, before_measure_flip_probability=1e-3)
    cert = certify(c)
    assert (cert.verdict, cert.method) == ("proven", "frame-css")
    assert cert.reference is not None and not cert.reference.any()
    assert cert.family_size == 0


def test_cz_coupling_is_frame_css():
    # a CZ is a CNOT once qubit 1 is relabelled by H (the XZZX mechanism)
    cert = certify(stim.Circuit("RX 0\nR 1\nCZ 0 1\nMX 0\nM 1"))
    assert cert.verdict == "proven"


EVERY = LossModel(after="any", noiseless_loss_free=False, from_start=True)


@pytest.mark.parametrize("spot_check", [0, 50])
def test_every_loss_location_on_static_proofs(spot_check):
    # Static proofs cover every loss location; additional pattern checks are optional.
    cert = certify(stim.Circuit("RX 0\nR 1\nCZ 0 1\nMX 0\nM 1"), EVERY, spot_check=spot_check)
    assert (cert.verdict, cert.method, cert.family_size > 0) == ("proven", "frame-css", bool(spot_check))
    cert = certify(stim.Circuit("RX 0 1 2\nCZ 0 1 1 2 0 2\nCZ 0 1 1 2 0 2\nMX 0 1 2"), EVERY, spot_check=spot_check)
    assert (cert.verdict, cert.method, cert.family_size > 0) == ("proven", "diagonal-blocks", bool(spot_check))


def test_the_circuit_markers_choose_the_model():
    bare = stim.Circuit("R 0 1\nCX 0 1\nM 0 1")
    lossy = stim.Circuit("R 0 1\nCX 0 1\nI_ERROR[loss](0.01) 0 1\nM 0 1")
    reloaded = stim.Circuit("R 0 1\nCX 0 1\nI_ERROR[reload] 1\nM 0 1")
    assert circuit_model(bare) == PESSIMISTIC and certify(bare).model == PESSIMISTIC
    assert circuit_model(lossy) == MARKED and certify(lossy).model == MARKED
    assert circuit_model(reloaded) == MARKED
    assert loss_locations(lossy, MARKED) == [(2, 0), (2, 1)]
    assert loss_locations(reloaded, MARKED) == []


@pytest.mark.parametrize("model, reload_at_resets", [(LossModel(), False), (LossModel(after="any"), False),
                                                     (LossModel(), True), (EVERY, False), (PESSIMISTIC, False)])
def test_a_circuit_without_markers_gets_a_reference_for_every_model(model, reload_at_resets):
    c = stim.Circuit("RY 0 1 2\nS 0\nCZ 2 0\nMX 0\nM 1\nMY 2")
    cert = certify(c)
    assert cert.verdict == "proven" and cert.model == PESSIMISTIC
    lossy = fo.reload_at_resets(c)[0] if reload_at_resets else c      # same records, reloads at its resets
    fam = loss_family(lossy, slots=loss_locations(lossy, model), pairs=True)
    assert check_reference(lossy, cert.reference, fam) == []


def test_injected_loss_markers_are_the_only_loss_locations():
    # s^4 is provable from its closed S/CZ blocks when atoms are lost only where the noise model puts loss
    # (after two-qubit gates, no reload); without markers it gets the pessimistic model, reloads anywhere,
    # where the block rule does not hold
    s4 = stim.Circuit(min(LIGHTSTIM_CIRCUITS.glob("*logical_s_to_the_fourth*")).read_text())
    cert = certify(stim.Circuit(noisy(s4)), spot_check=200)
    assert (cert.verdict, cert.method, cert.model) == ("proven", "diagonal-blocks", MARKED)
    assert cert.family_size > 0
    assert certify(s4, n_random=0).method == "exact-search"


def test_benchmark_xzzx_is_proven():
    f = min(LIGHTSTIM_CIRCUITS.glob("*xzzx_surface_code_Z*"))
    assert certify(stim.Circuit(f.read_text())).verdict == "proven"


def test_kappa_differs_from_stim_reference():
    c = stim.Circuit("SQRT_Y_DAG 0\nRX 1\nS 1\nSQRT_X 2\nCX 1 2\nCZ 1 0\nMX 0\nM 1\nMY 2")
    rel = frame_css(c, EVERY)
    assert rel.verdict == "frame-css" and rel.reference is not None
    assert rel.reference.astype(int).tolist() == [1, 0, 1]
    fam = loss_family(c, slots=loss_locations(c, EVERY), n_random=0)
    assert check_reference(c, rel.reference, fam) == []
    assert check_reference(c, mf.strip_loss(c).reference_sample(), fam)   # Stim's own reference fails


def test_contradiction_found_minimal_and_real():
    c = stim.Circuit("RX 2\nCX 2 0\nCZ 0 2\nCX 2 0\nMX 1\nCX 1 2\nMX 1")
    cert = certify(c, n_random=0)
    assert cert.verdict == "contextual" and cert.witness is not None
    assert len(cert.witness) == 2
    total_y, total_v = np.zeros(c.num_measurements, int), 0
    for pattern, idx, val in cert.witness:
        # independent check with Stim sampling: the parity is fixed to `val` in that lossy circuit
        samples = mf.explicit_lossy_circuit(c, pattern).compile_sampler(seed=1).sample(300)
        assert (samples[:, idx].sum(axis=1) % 2 == val).all()
        total_y[idx] ^= 1; total_v ^= val
    assert not total_y.any() and total_v == 1                # the parities cancel, the values add to 1
    assert search(c, [w[0] for w in cert.witness])[1] is not None


def test_constraints_match_sampling():
    for name in ("rotated_surface_code_Z", "logical_s_roundtrip"):
        c = stim.Circuit(min(LIGHTSTIM_CIRCUITS.glob(f"*{name}*")).read_text()).flattened()
        m = c.num_measurements; nb = 8 * ((m + 7) // 8)
        packed = lambda y, m=m, nb=nb: sum(1 << (nb - 1 - j) for j in range(m) if (y >> j) & 1)
        for t in range(8):
            ct = fo.reload_at_resets(c)[0] if t % 2 else c
            s = loss_family(ct, "any", n_random=1, max_losses=3, seed=t)[-1]
            rows = constraints(ct, s)
            V, a0, b0 = pattern_space(ct, s, t, np.zeros(m, bool))
            assert all(parity(packed(y) & v) == 0 for y, _ in rows for v in V.piv.values())
            assert all(parity(packed(y) & (a0 ^ b0)) == val for y, val in rows)
            assert rank([y for y, _ in rows]) == m - V.dim


def test_long_records_with_nonzero_reference():
    # 70 inverted readouts: the reference is all ones, well past 64 bits
    c = stim.Circuit("R 0\n" + "M !0\n" * 70)
    rows = constraints(c, {})
    assert len(rows) == 70 and all(v == 1 for _, v in rows)
    assert check_reference(c, mf.strip_loss(c).reference_sample(), [{}]) == []
    assert check_reference(c, np.zeros(70, bool), [{}]) == [{}]


def test_ghost_equivalent_slots_collapse():
    c = stim.Circuit("R 0 1\nH 0\nS 0\nCX 0 1\nH 0\nCX 0 1\nM 0 1")
    reps = representative_slots(c, loss_slots(c, "any"))
    # qubit 0: losing it after R, H or S drops the same operations, as do losses after the first CX or H
    assert [k for k, q in reps if q == 0] == [0, 3, 5]


def test_closed_diagonal_blocks():
    s4 = stim.Circuit(min(LIGHTSTIM_CIRCUITS.glob("*logical_s_to_the_fourth*")).read_text())
    cert = certify(s4, LossModel())
    assert (cert.verdict, cert.method) == ("proven", "diagonal-blocks")
    # a CZ triangle (odd cycle: not frame-CSS) applied twice is I, and S.S = Z leaves a Z on qubit 0:
    # proven with a masked Z gauge
    c = stim.Circuit("RX 0 1 2\nCZ 0 1 1 2 0 2\nCZ 0 1 1 2 0 2\nS 0\nS 0\nMX 0 1 2")
    assert frame_css(c, LossModel()).verdict == "outside-assumptions"  # the prefix would end inside the fused CZ layer
    assert not frame_css(c, EVERY).proven  # a loss between the triangles' CZs
    cert = certify(c, EVERY)
    assert (cert.verdict, cert.method) == ("proven", "diagonal-blocks+gauge")
    # a lone S is no closed block: not provable statically, and the exact search finds no contradiction
    cert = certify(stim.Circuit("RX 0 1\nCZ 0 1\nS 0\nCZ 0 1\nMX 0 1"))
    assert (cert.verdict, cert.method) == ("consistent_on_family", "exact-search")


def test_gate_shapes_beyond_controlled_paulis():
    # CXSWAP is a permutation gate: it ties the two frames.  ISWAP is CSS in no local frame.
    assert certify(stim.Circuit("R 0 1\nRX 2\nCX 2 0\nCXSWAP 0 1\nM 0 1\nMX 2")).verdict == "proven"
    rel = frame_css(stim.Circuit("RX 0\nR 1 2\nCX 0 2\nISWAP 0 1\nM 0 1 2"), EVERY)
    assert not rel.proven and "no local frame" in rel.reasons[0]


def test_readouts_start_new_segments():
    # qubit 0 is read, rotated by H and reused with the same partner: the readout starts a new frame
    c = stim.Circuit("RX 0\nR 1\nCX 0 1\nMX 0\nH 0\nCX 0 1\nM 0 1")
    rel = frame_css(c, EVERY)
    assert rel.proven
    assert check_reference(c, rel.reference, loss_family(c, slots=loss_locations(c, EVERY), n_random=50, seed=1)) == []


def test_noiseless_prefix_is_checked_as_a_state():
    # the noiseless encoder uses ISWAP, CSS in no frame, but leaves a Bell pair; losses start after it
    c = stim.Circuit("RX 0\nR 1 2\nCX[noiseless] 0 1\nISWAP[noiseless] 0 1\nISWAP_DAG[noiseless] 0 1\n"
                     "CX 0 2\nTICK\nCX 1 2\nM 2\nMX 0 1")
    rel = frame_css(c, LossModel())                      # losses after noisy two-qubit gates
    assert rel.proven and rel.prefix_end == 5
    fam = loss_family(c, slots=loss_locations(c, LossModel()), n_random=30, seed=2)
    assert check_reference(c, rel.reference, fam) == []
    assert not frame_css(c, EVERY).proven                # the encoder itself may lose atoms


def test_failing_reload_marker_is_a_loss_location_where_the_slot_may_be_empty():
    c = stim.Circuit("R 0 1\nI_ERROR[reload](0.5) 0 1\nCX 0 1\nI_ERROR[reload](0.5) 0 1\nI_ERROR[reload] 0\nM 0 1")
    assert loss_locations(c, LossModel()) == [(2, 0), (2, 1), (3, 0), (3, 1)]


@pytest.mark.parametrize("marker", ["I_ERROR[reload] 0\n", "I_ERROR[reload](0.5) 0\n"])
def test_reload_markers(marker):
    # gates H S S H (= X) then H S S H again: identity at the CX, but X halfway through
    run = "H 0\nTICK\nS 0\nTICK\nS 0\nTICK\nH 0\nTICK\n"
    base = "R 0 1\nRX 2\nCX 2 0\n" + run + "{mid}" + run + "{late}" + "CX 0 1\nM 0 1\nMX 2"
    plain = stim.Circuit(base.format(mid="", late=""))
    assert frame_css(plain, LossModel()).proven           # no reload
    rel = frame_css(plain, LossModel(reload="anywhere"))  # a reload where the gates so far are X reads 1 at the CX
    assert not rel.proven and "reload of qubit 0" in rel.reasons[0]
    model = LossModel(after="any")
    rel = frame_css(stim.Circuit(base.format(mid=marker, late="")), model)
    assert rel.verdict == "not-frame-css"                 # the marker reloads |0> where the frame is X
    late = stim.Circuit(base.format(mid="", late=marker))  # after both runs the frame is back to I
    rel = frame_css(late, model)
    assert rel.proven
    always = stim.Circuit(base.format(mid="", late="I_ERROR[reload] 0\n"))   # family patterns fix each reload's outcome
    fam = loss_family(late, slots=loss_locations(late, model), n_random=40, max_losses=3, seed=3)
    k_marker = next(k for k, inst in enumerate(late) if mf.is_reload(inst))
    assert any(k_marker in s for s in fam) == ("(" in marker)     # failures are tested where reloads can fail
    for i, s in enumerate(fam):
        n = late.num_measurements + 100
        a = MaskFrameSampler(mark_losses(always, s), reference=rel.reference, seed=i).sample(n)[0]
        b = mf.explicit_lossy_circuit(always, s).compile_sampler(seed=i).sample(n)
        assert same_distribution(a, b), s


@pytest.mark.parametrize("text", [
    "R 0 1\nM 0\nCX rec[-1] 1\nM 1",
    "R 0 1\nCX sweep[0] 1\nM 1",
    "R 0 1\nMPP X0*X1\nM 0 1",
    "R 0 1\nMZZ 0 1\nM 0 1",
    "R 0 1\nSPP X0*Z1\nM 0 1",
])
def test_operations_outside_assumption_i_stop_early(text):
    c = stim.Circuit(text)
    assert frame_css(c, EVERY).verdict == "outside-assumptions"
    assert certify(c, EVERY).verdict == "outside-assumptions"


def test_pauli_noise_is_inside_the_assumptions():
    c = stim.Circuit("R 0 1\nPAULI_CHANNEL_1(0.1, 0, 0) 0\nE(0.1) X0 Z1\nCX 0 1\nM 0 1")
    assert frame_css(c, EVERY).verdict == "frame-css"
    heralded = stim.Circuit("R 0 1\nHERALDED_ERASE(0.1) 0\nHERALDED_PAULI_CHANNEL_1(0.1, 0, 0, 0) 1\nCX 0 1\nM 0 1")
    cert = certify(heralded, EVERY)
    assert (cert.verdict, cert.method) == ("proven", "frame-css") and not cert.reference[:2].any()


def _noiseless(c):
    out = stim.Circuit()
    for inst in c:
        out.append(stim.CircuitInstruction(inst.name, inst.targets_copy(), inst.gate_args_copy(), tag="noiseless"))
    return out


ANY = LossModel(after="any")


def test_prefix_state_sets_the_free_second_axes():
    # after the prefix both qubits use only their Z axis (CZ, M), so their second channels are free; the prefix
    # state (stabilizers ZY, YZ) is CSS only if Y carries them: frames Y->X on qubit 0 and Y->Z on qubit 1
    prep = stim.Tableau.from_stabilizers([stim.PauliString("ZY"), stim.PauliString("YZ")]).to_circuit("elimination")
    c = _noiseless(prep) + stim.Circuit("I 0 1\nCZ 0 1\nM 0 1")
    rel = frame_css(c, ANY)
    assert rel.verdict == "frame-css"
    assert check_reference(c, rel.reference, loss_family(c, slots=loss_locations(c, ANY), pairs=True)) == []


@pytest.mark.parametrize("readout", ["MX 1", "MY 1"])
def test_prefix_entangles_qubits_no_later_gate_links(readout):
    # a Bell pair whose halves are only read: two role components, and only one relative role choice works
    c = _noiseless(stim.Circuit("H 0\nCX 0 1")) + stim.Circuit(f"I 0 1\nM 0\n{readout}")
    rel = frame_css(c, ANY)
    assert rel.verdict == "frame-css"
    assert check_reference(c, rel.reference, loss_family(c, slots=loss_locations(c, ANY), pairs=True)) == []


def test_long_swap_chain_neither_recurses_nor_slows_down():
    # each SWAP ties the next segment's frame to the previous one: a union-find chain 3000 deep
    n = 3000
    c = stim.Circuit(f"R {' '.join(map(str, range(n)))}")
    for q in range(n - 1):
        c.append("TICK")
        c.append("SWAP", [q + 1, q])
    c.append("M", list(range(n)))
    rel = frame_css(c, ANY)
    assert rel.verdict == "frame-css" and not rel.reference.any()


RING5 = "H 0 1 2 3 4\nCZ 0 1 1 2 2 3 3 4 4 0\n"   # the 5-qubit ring graph state is CSS in no single-qubit frames


def _read_after_prefix(prefix, n):
    return _noiseless(stim.Circuit(prefix)) + stim.Circuit(f"I {' '.join(map(str, range(n)))}\nM {' '.join(map(str, range(n)))}")


def test_prefix_choices_tried_exhaustively_give_an_exact_no():
    rel = frame_css(_read_after_prefix(RING5, 5), ANY)
    assert rel.verdict == "not-frame-css" and "all 512" in rel.reasons[0]


def test_prefix_with_too_many_open_choices_is_outside_the_assumptions(monkeypatch):
    import sys
    monkeypatch.setattr(sys.modules["ellis.certify.frame_css"], "PREFIX_CHOICES", 256)
    ghz = "H 5\nCX " + " ".join(f"5 {q}" for q in range(6, 13)) + "\n"
    c = _read_after_prefix(RING5 + ghz, 13)
    assert frame_css(c, ANY).verdict == "outside-assumptions"
    assert certify(c, ANY).verdict == "outside-assumptions"


def test_prefix_cannot_end_inside_an_instruction_that_repeats_a_qubit():
    # Stim fuses the two SWAP lines; a loss may follow the first SWAP, so the prefix cannot hold both
    fused = stim.Circuit("RX 0 1\nS 0\nS 0\nSWAP 1 0\nSWAP 1 0\nMX 0 1")
    assert frame_css(fused, LossModel()).verdict == "outside-assumptions"
    split = stim.Circuit("RX 0 1\nS 0\nS 0\nSWAP 1 0\nTICK\nSWAP 1 0\nMX 0 1")
    assert frame_css(split, LossModel()).verdict == "not-frame-css"


def test_prefix_reset_of_an_entangled_qubit_is_a_partial_trace():
    # resetting half of a Bell pair must not pick a random branch for the other half
    c = stim.Circuit("R 0 1\nH 0\nCX[noiseless] 0 1\nR[noiseless] 1\nM[noiseless] 0\nCX 0 1\nM 0 1")
    model = LossModel()
    verdicts = {(r.verdict, tuple(r.reference.tolist())) for r in (frame_css(c, model) for _ in range(20))}
    assert len(verdicts) == 1 and next(iter(verdicts))[0] == "frame-css"
    rel = frame_css(c, model)
    assert check_reference(c, rel.reference, loss_family(c, slots=loss_locations(c, model), pairs=True)) == []


def test_prefix_generators_keep_their_signs():
    # the prefix leaves -X1 Z3 and +Z1 X3 (S S = Z flips the first); the SWAP ties both qubits into one group,
    # and frames exist only if the minus sign is seen (found by the oracle suite)
    c = stim.Circuit("H[noiseless] 1\nCX[noiseless] 1 3\nS[noiseless] 1 1\nH 3\nSQRT_Y_DAG 3\nH 1\nSQRT_Y 1\nSWAP 3 1")
    assert frame_css(c, ANY).verdict == "frame-css"


@pytest.mark.parametrize("reset", ["MR", "MRX", "MRY"])
def test_constraints_read_fused_measure_resets_in_order(reset):
    # Stim fuses two measure-resets of one qubit into `MR 0 0`; the second readout is the deterministic one
    c = stim.Circuit(f"R 0 1\nH 0\nCX 0 1\n{reset} 0\n{reset} 0")    # half a Bell pair: random in every basis
    assert len(c) == 4, "premise: Stim fused the two measure-resets"
    samples = c.compile_sampler(seed=1).sample(500)
    assert len(set(samples[:, 1])) == 1 and len(set(samples[:, 0])) == 2
    assert [(y, v) for y, v in constraints(c, {})] == [(0b10, 0)]


def test_a_reload_that_may_fail_empties_the_slot_again():
    # the certain reload fills the slot; the uncertain one may fail, a loss location, so the reloads anywhere after
    # it must hold in the frames C_NZYX, S C_NZYX, ... which no frame allows (found by the oracle sweep)
    c = stim.Circuit("XCX 1 0\nI_ERROR[reload] 0\nI_ERROR[reload](0.5) 0\nC_NZYX 0\nS 0\nC_XYNZ 0")
    assert frame_css(c, LossModel(reload="anywhere")).verdict == "not-frame-css"


def test_reloads_anywhere_land_between_fused_gates():
    # SQRT_X 0 0 0 0 is four gates (identity overall); a qubit lost after the second and reloaded in |0> reads 1
    c = stim.Circuit("R 1\nSQRT_X 0 0 0 0\nM 0 1")
    assert len(c) == 3, "premise: Stim fused the four gates into one instruction"
    assert frame_css(c, LossModel(after="any", reload="anywhere")).verdict == "not-frame-css"
    assert frame_css(c, ANY).verdict == "frame-css"


def test_prefix_choice_count_does_not_wrap(monkeypatch):
    # 70 kept qubits, each read alone: 2^139 open combinations, which wraps to 0 in int64
    import sys
    monkeypatch.setattr(sys.modules["ellis.certify.frame_css"], "PREFIX_CHOICES", 16)
    ghz = "H 5\nCX " + " ".join(f"5 {q}" for q in range(6, 70)) + "\n"
    rel = frame_css(_read_after_prefix(RING5 + ghz, 70), ANY)
    assert rel.verdict == "outside-assumptions"


def test_fused_gates_after_the_prefix_keep_a_valid_reference():
    # losses only between instructions, but a certificate does not depend on loss timing after the prefix:
    # kappa of the fused circuit also holds when a loss may fall between the two CX gates
    fused = stim.Circuit("R 0 1 2\nH 0\nCX 0 1 1 2\nH 0\nM 0 1 2")
    split = stim.Circuit("R 0 1 2\nH 0\nCX 0 1\nTICK\nCX 1 2\nH 0\nM 0 1 2")
    assert len(fused) == 5, "premise: the dependent CX gates share one instruction"
    rel = frame_css(fused, ANY)
    assert rel.verdict == frame_css(split, ANY).verdict == "frame-css"
    fam = loss_family(split, slots=loss_locations(split, ANY), pairs=True)
    assert check_reference(split, rel.reference, fam) == []


def test_circuit_without_loss_locations_is_all_prefix():
    # no two-qubit gate, so no loss can happen under 2q: the fused last instruction does not end a prefix
    c = stim.Circuit("RX 0\nMX 0\nSQRT_Y 0 0")
    assert frame_css(c, LossModel(reload="anywhere")).verdict == "frame-css"


def test_loss_checks_keep_the_reference_and_read_zero():
    c = surface_memory(5, 5, 1e-3, 1e-3)
    checked = with_loss_checks(c)
    a, b = certify(c), certify(checked)
    assert (a.verdict, b.verdict, b.method) == ("proven", "proven", "frame-css")
    slot = np.concatenate([[mf.is_loss_check(inst)] * len(inst.targets_copy()) for inst in checked
                           if inst.name == "MPAD" or stim.gate_data(inst.name).produces_measurements])
    assert slot.sum() > 0 and not b.reference[slot].any() and (b.reference[~slot] == a.reference).all()


def test_loss_checks_keep_a_contradiction():
    c = stim.Circuit("RX 2\nCX 2 0\nI_ERROR[loss](0.1) 2 0\nCZ 0 2\nI_ERROR[loss](0.1) 0 2\nCX 2 0\n"
                     "I_ERROR[loss](0.1) 2 0\nMX 1\nCX 1 2\nI_ERROR[loss](0.1) 1 2\nMX 1")
    assert certify(with_loss_checks(c)).verdict == "contextual"


def with_partner_paulis(c, p=0.01):
    """`c` with a lost-partner Pauli channel in both directions after each loss marker on a pair."""
    out = stim.Circuit()
    for inst in c.flattened():
        out.append(inst)
        if mf.is_loss(inst) and len(inst.targets_copy()) % 2 == 0:
            qs = [t.value for t in inst.targets_copy()]
            out.append("II_ERROR", [q for a, b in zip(qs[::2], qs[1::2]) for q in (a, b, b, a)], [p / 3] * 3,
                       tag="loss_interaction")
    return out


def test_partner_paulis_and_correlated_errors_keep_the_reference():
    c = surface_memory(5, 5, 1e-3, 1e-3)
    noisy_c = with_partner_paulis(c) + stim.Circuit("E(0.1) X0 Z1\nELSE_CORRELATED_ERROR(0.2) Y2")
    a, b = certify(c), certify(noisy_c)
    assert (b.verdict, b.method) == ("proven", "frame-css") and (a.reference == b.reference).all()


def test_pair_loss_keeps_the_reference():
    c = surface_memory(5, 5, 1e-3, 1e-3)
    pairs = stim.Circuit(str(c).replace("I_ERROR[loss]", "II_ERROR[loss2]"))
    a, b = certify(c), certify(pairs)
    assert (b.verdict, b.method) == ("proven", "frame-css") and (a.reference == b.reference).all()
    assert len(loss_locations(pairs, MARKED)) == len(loss_locations(c, MARKED))
