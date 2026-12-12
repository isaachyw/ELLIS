"""ellis.to_clifft / ellis.from_clifft: round trips, Clifft's own samples of the translated text, and a ValueError for
each construct ELLIS cannot sample exactly."""
from pathlib import Path

import numpy as np
import pytest
import stim
from clifft import noncomp
from ellis.noise import noisy, surface_memory
from ellis.translate import LOST, G
from test_frame import close, random_circuit, with_loss_checks

import ellis
from ellis import frame as mf

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"
COIN, DARK = ellis.Readout(), ellis.Readout((1, 0, 0))


def canonical(c: stim.Circuit) -> stim.Circuit:
    """`c` flattened, as a round trip returns it: tags dropped except on markers, `I_ERROR[reload](1)` unargued."""
    lines = []
    for inst in c.flattened():
        if mf.tag_kind(inst) is not None:
            text = str(inst)
            lines.append(text.replace("I_ERROR[reload](1) ", "I_ERROR[reload] "))
        elif inst.name != "I_ERROR":
            lines.append(str(stim.CircuitInstruction(inst.name, inst.targets_copy(), inst.gate_args_copy())))
    return stim.Circuit("\n".join(lines))


def lossy_circuits():
    rng = np.random.default_rng(5)
    out = [surface_memory(3, 3, 1e-3, 1e-2), with_loss_checks(surface_memory(3, 3, 1e-3, 1e-2))]
    for t in range(20):
        c = random_circuit(rng, reload_markers=True, loss_checks=t % 2 == 0, partner_noise=t % 3 == 0)
        out.append(stim.Circuit("\n".join(
            str(inst) + (f"\nI_ERROR[loss](0.25) {inst.targets_copy()[0].value}" if rng.random() < 0.3 and
                         inst.targets_copy() and inst.targets_copy()[0].is_qubit_target else "") for inst in c)))
    for f in sorted((FIXTURES / "lightstim").glob("*.stim")):
        c = stim.Circuit(noisy(stim.Circuit(f.read_text())))
        try:
            mf.validate(c)
        except ValueError:
            continue
        out.append(c)
    return out


@pytest.mark.parametrize("readout", [COIN, DARK, ellis.Readout((0.2, 0.3, 0.5))])
def test_round_trip(readout):
    for c in lossy_circuits():
        text, kwargs = ellis.to_clifft(c, readout)
        noncomp.Model(**kwargs)
        back, r = ellis.from_clifft(text, **kwargs)
        assert back == canonical(c) and r == readout


def test_clifft_samples_the_translated_text_like_the_backend():
    c = with_loss_checks(surface_memory(3, 3, 1e-3, 3e-2))
    text, kwargs = ellis.to_clifft(c, DARK)
    raw = noncomp.compile(text, noncomp.Model(**kwargs), execution="online").sample(3000, seed=9)
    via = ellis.compile_sampler(c, method="clifft", readout=DARK, seed=1)._backend.program.sample(3000, seed=9)
    assert (raw.measurements == via.measurements).all() and (raw.heralds == via.heralds).all()


def frame_vs_clifft(text, n, **kwargs):
    c, readout = ellis.from_clifft(text, **kwargs)
    a = ellis.compile_sampler(c, readout=readout, seed=2).sample(n)
    b = noncomp.compile(text, noncomp.Model(**kwargs), execution="online").sample(n, seed=3)
    return a, b


def lose(p):
    t = [[0.0] * 5 for _ in range(5)]
    t[LOST][G] = t[LOST][1] = p
    return t


CLASSIFY = noncomp.Classifier([[1, 0, 0, 0, 0.5], [0, 1, 0, 0, 0.5], [0, 0, 1, 1, 0]])
BELL = "RX 0\nR 1\nCX 0 1\nLOSS(0.3) 0\nHERALD_LOSS_EVENT 0\nCZ 0 1\nH 0\nMX 1\nMR 0\nM 0"


@pytest.mark.parametrize("kwargs", [
    {"classifier": CLASSIFY},
    {"classifier": CLASSIFY, "reset_restores_lost": True},
    {"classifier": CLASSIFY, "transitions": {"CZ": lose(0.2)}},
    {"classifier": CLASSIFY, "initial_state": [0.8, 0, 0, 0, 0.2]},
    {"classifier": CLASSIFY, "transitions": {"CX": lose(0.3)}, "gate_partner_effects": {"lost": noncomp.PartnerEffect(pauli=(0.1, 0.2, 0.3))},
     "interactions": [noncomp.InteractionRule(gate="CZ", source_operand=1, source_status="lost",
                                              effect=noncomp.PartnerEffect(pauli=(0.5, 0, 0)))]},
])
def test_from_clifft_samples_like_clifft(kwargs):
    n = 40000
    a, b = frame_vs_clifft(BELL, n, **kwargs)
    assert close(a.measurements.mean(0), b.measurements.mean(0), n) and close(a.heralds.mean(0), b.heralds.mean(0), n)
    pa, pb = (a.measurements[:, 1] ^ a.measurements[:, 2]), (b.measurements[:, 1] ^ b.measurements[:, 2])
    assert close(np.array(pa.mean()), np.array(pb.mean()), n)


def test_initial_state_loses_atoms_at_the_start():
    c, r = ellis.from_clifft("R 0 1 2 3\nHERALD_LOSS_EVENT 0 1 2 3", classifier=CLASSIFY, initial_state=[0.98, 0, 0, 0, 0.02])
    m = ellis.compile_sampler(c, readout=r, seed=4).sample(50000).measurements
    assert abs(m.mean() - 0.02) < 0.003


@pytest.mark.parametrize("text,kwargs,match", [
    ("T 0\nM 0", {}, "line 1"),
    ("R 0\nLEAKAGE(0.1) 0\nM 0", {}, "LEAKAGE"),
    ("R 0 1\nCZ 0 1\nLEAKAGE_INTERACTION(0.1, 0, 0, 0) 0 1\nM 0", {}, "LEAKAGE_INTERACTION"),
    ("R 0\nHERALD_LEAKAGE_EVENT 0\nM 0", {}, "HERALD_LEAKAGE_EVENT"),
    ("R 0\nM 0\nREADOUT_NOISE(0.1) rec[-1]", {}, "READOUT_NOISE"),
    ("R 0\nEXP_VAL Z0", {}, "EXP_VAL"),
    ("R 0\nLEVEL_TRANSITION[x] 0\nM 0", {"classifier": CLASSIFY, "transitions": {"x": [[0.0] * 5 for _ in range(5)]}}, "transition `x`"),
    ("R 0\nLEVEL_TRANSITION[x] 0\nM 0", {"classifier": CLASSIFY, "transitions": {"x": [[0, 0, 0, 0, 0], [0.0] * 5, [0.1, 0, 0, 0, 0], [0.0] * 5, [0.0] * 5]}}, "transition `x`"),
    ("R 0\nM 0", {"classifier": noncomp.Classifier([[0.9, 0, 0, 0, 0], [0.1, 1, 0, 0, 0], [0, 0, 1, 1, 1]])}, "readout confusion"),
    ("R 0\nM 0", {"classifier": CLASSIFY, "initial_state": [0.9, 0.1, 0, 0, 0]}, "initial_state"),
    ("R 0 1\nCZ 0 1\nM 0", {"classifier": CLASSIFY, "gate_partner_effects": {"leaked": noncomp.PartnerEffect(pauli=(0.1, 0, 0))}}, "leaked"),
    ("R 0\nLOSS(0.1) 0\nM 0", {}, "classifier"),
    ("R 0 1\nMPP X0*X1", {}, "MPP"),
    ("R 0\nHERALDED_ERASE(0.1) 0\nM 0", {}, "HERALDED_ERASE"),
])
def test_from_clifft_rejects(text, kwargs, match):
    with pytest.raises(ValueError, match=match):
        ellis.from_clifft(text, **kwargs)


def test_from_clifft_reads_comments_whitespace_and_repeat_blocks():
    clean = "R 0 1\nLOSS(0.1) 0\nCX 0 1\nHERALD_LOSS_EVENT 0\nM 0 1\nCX 0 1\nHERALD_LOSS_EVENT 0\nM 0 1"
    messy = "# setup\n  R 0 1   \nLOSS(0.1) 0  # loss\n\nREPEAT 2 {\n    CX 0 1\n    HERALD_LOSS_EVENT 0\n    M 0 1\n}\n"
    a, _ = ellis.from_clifft(clean, classifier=CLASSIFY)
    b, _ = ellis.from_clifft(messy, classifier=CLASSIFY)
    assert a == b.flattened()


def test_to_clifft_flattens_repeat_blocks():
    c = stim.Circuit("R 0 1\nREPEAT 3 {\nCX 0 1\nI_ERROR[loss](0.1) 0 1\nM 0 1\n}")
    text, kwargs = ellis.to_clifft(c)
    assert "REPEAT" not in text and stim.Circuit(text.replace("LOSS", "I_ERROR[loss]")).num_measurements == 6
    noncomp.compile(text, noncomp.Model(**kwargs), execution="online").sample(10, seed=1)


@pytest.mark.parametrize("text", ["II_ERROR[loss2](0.1) 0 1", "I_ERROR[loss_all](0.1) 0 1", "HERALDED_ERASE(0.1) 0",
                                  "HERALDED_PAULI_CHANNEL_1(0, 0.1, 0, 0) 0"])
def test_to_clifft_rejects_frame_only_instructions(text):
    with pytest.raises(ValueError, match="runs only on the masked frame"):
        ellis.to_clifft(stim.Circuit(f"R 0 1\n{text}\nM 0 1"))
