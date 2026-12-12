"""Masked Pauli-frame semantics of Clifford circuits with atom loss (gate-drop), shared by the samplers and ellis.certify.

A shot with loss runs its own Clifford circuit C_s = C_0 minus every operation on a qubit after it is lost.
The C++ engine (ellis._core.MaskFrameSampler) simulates it with a Stim frame whose gates are AND-masked by per-shot
"alive" bits, plus one reference record of C_0, which is exact whenever that record is also a valid noiseless
sample of every C_s (ellis.certify decides this).  A lost qubit is frozen: nothing touches its frame again, and its
readouts are heralded and filled with a uniformly random placeholder bit (Clifft's convention).

Loss instruction: `I_ERROR[loss](p) q...` (ppvm spelling; Stim parses and ignores it).  Correlated loss:
`II_ERROR[loss2](p) a b...` loses each pair together and `I_ERROR[loss_all](p) q...` every target together.
Loss check: `HERALDED_ERASE[herald_loss_event](0) q...` records one bit per target, 1 where q is lost and 0 where it
is present, with no herald (Clifft's `HERALD_LOSS_EVENT`).  Stim reads it as an erasure that never happens, so its
bits are 0 in Stim's reference sample; Stim's `detector_error_model()` needs `approximate_disjoint_errors=True`.
`Readout` sets what a lost qubit's readout records instead of the heralded coin.
Reload instruction: `I_ERROR[reload](p) q...` loads a fresh atom in |0> into each empty slot q with
probability p (default 1) and leaves a present atom alone; a failed reload leaves the slot empty, which is
the same as a successful reload followed by a loss right after the marker (how explicit loss patterns write
it).  It can stand anywhere; to reload at a reset, write the marker just before the reset (before R / RX /
RY, or between the readout and reset of a split MR / MRX / MRY), so the fresh atom is reset like any other.
"""
from dataclasses import dataclass

import stim

ANNOTATIONS = {"TICK", "QUBIT_COORDS", "SHIFT_COORDS", "DETECTOR", "OBSERVABLE_INCLUDE", "MPAD"}
MEAS = {"M": "Z", "MZ": "Z", "MX": "X", "MY": "Y", "MR": "Z", "MRZ": "Z", "MRX": "X", "MRY": "Y"}
RESET = {"R": "Z", "RZ": "Z", "RX": "X", "RY": "Y"}


PAULI = {"X", "Y", "Z"}
UNITARY_1Q = {n for n, g in stim.gate_data().items() if g.is_unitary and g.is_single_qubit_gate}
UNITARY_2Q = {n for n, g in stim.gate_data().items() if g.is_unitary and g.is_two_qubit_gate}
PAULI_NOISE = {"X_ERROR", "Y_ERROR", "Z_ERROR", "DEPOLARIZE1", "DEPOLARIZE2", "PAULI_CHANNEL_1", "PAULI_CHANNEL_2", "I_ERROR",
               "II_ERROR", "E", "ELSE_CORRELATED_ERROR"}
CORRELATED = {"E", "ELSE_CORRELATED_ERROR"}
HERALDED = {"HERALDED_ERASE", "HERALDED_PAULI_CHANNEL_1"}  # untagged: masked, a lost target gets no Pauli and herald 0
SUPPORTED = ANNOTATIONS | set(MEAS) | set(RESET) | UNITARY_1Q | UNITARY_2Q | PAULI_NOISE | HERALDED

# The tags ELLIS gives meaning to, by (instruction, tag).  Stim ignores every tag; on these placeholder
# instructions ELLIS rejects any other tag, so a misspelled marker cannot silently simulate nothing.
TAGS = {("I_ERROR", "loss"): "loss", ("I_ERROR", "reload"): "reload", ("HERALDED_ERASE", "herald_loss_event"): "loss_check",
        ("II_ERROR", "loss_interaction"): "loss_interaction", ("II_ERROR", "loss2"): "loss2",
        ("I_ERROR", "loss_all"): "loss_all"}
LOSS_KINDS = {"loss", "loss2", "loss_all"}
TAG_CHECKED = {"I_ERROR", "II_ERROR", "MPAD", "HERALDED_ERASE", "HERALDED_PAULI_CHANNEL_1"}


def tag_kind(inst) -> str | None:
    return TAGS.get((inst.name, inst.tag))


def is_loss(inst) -> bool:
    """A loss marker of any kind: independent, pairwise, or all targets together."""
    return tag_kind(inst) in LOSS_KINDS


def is_reload(inst) -> bool:
    return tag_kind(inst) == "reload"


def is_loss_check(inst) -> bool:
    return tag_kind(inst) == "loss_check"


def is_loss_interaction(inst) -> bool:
    return tag_kind(inst) == "loss_interaction"


def is_frame_only(inst) -> bool:
    """Runs only on the masked frame: Clifft has no correlated loss and no HERALDED_ERASE / HERALDED_PAULI_CHANNEL_1."""
    return tag_kind(inst) in ("loss2", "loss_all") or (inst.name in HERALDED and not inst.tag)


@dataclass(frozen=True)
class Readout:
    """What a lost qubit's readout records: lost = (P(0), P(1), P(herald)), summing to 1.  A heralded readout records a
    uniformly random placeholder bit and sets its herald; the others record their bit with no herald.  The default
    is the heralded coin.  It is Clifft's classifier column for the lost level."""
    lost: tuple[float, float, float] = (0.0, 0.0, 1.0)

    def __post_init__(self):
        lost = tuple(float(p) for p in self.lost)
        if len(lost) != 3 or min(lost) < 0 or abs(sum(lost) - 1) > 1e-9:
            raise ValueError(f"Readout.lost must be three probabilities (P(0), P(1), P(herald)) that sum to 1, not {self.lost}")
        object.__setattr__(self, "lost", lost)

    def placeholder(self) -> float:
        """P(record 1) of a lost readout, heralds included."""
        return self.lost[1] + self.lost[2] / 2


HERALDED_COIN = Readout()  # the default: a lost readout is a heralded uniformly random bit


def lower_heralds(circuit: stim.Circuit) -> stim.Circuit:
    """The flattened circuit with each loss check, HERALDED_ERASE and HERALDED_PAULI_CHANNEL_1 written as `MPAD 0` per
    target, one instruction for one, so loss patterns keep their instruction indices.  The masked frame writes their
    bits itself and the reference reads 0 there, so for certification each is a record slot fixed to 0 (an erasure's
    Pauli is noise, which the frame carries)."""
    flat = circuit.flattened()
    if not any(inst.name in HERALDED for inst in flat):
        return flat
    return stim.Circuit("\n".join("MPAD " + " ".join("0" * len(inst.targets_copy())) if inst.name in HERALDED else str(inst)
                                  for inst in flat))


def validate(circuit: stim.Circuit) -> None:
    """Raise ValueError if the circuit uses an operation the masked frame cannot simulate exactly."""
    for k, inst in enumerate(circuit.flattened()):
        if inst.tag and inst.name in TAG_CHECKED and tag_kind(inst) is None:
            raise ValueError(f"instruction {k} `{inst}`: unknown tag `{inst.tag}` on `{inst.name}`")
        if inst.name in ANNOTATIONS:
            continue
        if is_loss(inst) and len(inst.gate_args_copy()) != 1:
            raise ValueError(f"instruction {k} `{inst}`: `{inst.name}[{inst.tag}]` takes exactly one probability")
        if is_reload(inst) and len(inst.gate_args_copy()) > 1:
            raise ValueError(f"instruction {k} `{inst}`: `I_ERROR[reload]` takes at most one probability")
        if is_loss_interaction(inst) and not (len(args := inst.gate_args_copy()) == 3 and min(args) >= 0 and sum(args) <= 1):
            raise ValueError(f"instruction {k} `{inst}`: `II_ERROR[loss_interaction]` takes three probabilities (px, py, pz) "
                             "with sum at most 1")
        if is_loss_check(inst) and inst.gate_args_copy() != [0]:
            raise ValueError(f"instruction {k} `{inst}`: `HERALDED_ERASE[herald_loss_event]` takes the probability 0")
        if inst.name not in SUPPORTED and tag_kind(inst) is None:
            raise ValueError(f"instruction {k} `{inst}`: `{inst.name}` is not supported by the masked frame")
        for t in inst.targets_copy():
            if t.is_measurement_record_target or t.is_sweep_bit_target:
                raise ValueError(f"instruction {k} `{inst}`: classically controlled operations are not supported")


def strip_loss(circuit: stim.Circuit) -> stim.Circuit:
    """Reference circuit: loss and reload markers removed and Pauli gates removed (they live in the frame
    instead, so that a Pauli on a lost qubit is masked like any other gate)."""
    return stim.Circuit("\n".join(str(inst) for inst in circuit.flattened()
                                  if not (is_loss(inst) or is_reload(inst)) and inst.name not in PAULI))


def explicit_lossy_circuit(circuit: stim.Circuit, losses, readout: Readout = HERALDED_COIN) -> stim.Circuit:
    """C_s for one loss pattern, as an ordinary Stim circuit.
    losses = {instruction_index: [qubits lost right after that instruction]}; index -1: lost from the start.
    Operations on lost qubits are removed; a lost readout becomes an ancilla measured in Z that reads 1 with
    probability readout.placeholder() (default: a fresh |+>, the uniform placeholder bit), so the measurement record
    keeps its layout.  A reload marker on an empty slot becomes `R q`; a loss check becomes `MPAD 1` for a lost
    target and `MPAD 0` for a present one; `II_ERROR[loss_interaction](px, py, pz) src dst` becomes
    `PAULI_CHANNEL_1(px, py, pz) dst` where src is lost and dst present; a lost target of `E` or
    `ELSE_CORRELATED_ERROR` moves to an unmeasured ancilla, so the chain keeps its terms; an untagged HERALDED_ERASE or
    HERALDED_PAULI_CHANNEL_1 becomes `MPAD 0` for a lost target and stays as it is for a present one.  Loss markers of
    every kind do nothing: `losses` says what is lost."""
    # Built as text and parsed once: Stim's Circuit.append(name, targets, args) is slow where C++ unwinding is (macOS).
    anc = circuit.num_qubits
    p1 = readout.placeholder()
    lost_readout = (f"RX {anc}\nM {anc}" if p1 == 0.5 else f"MPAD {int(p1)}" if p1 in (0, 1)
                    else f"R {anc}\nX_ERROR({p1!r}) {anc}\nM {anc}")
    out: list[str] = []
    lost = set(losses.get(-1, ()))
    for k, inst in enumerate(circuit.flattened()):
        name, targets = inst.name, inst.targets_copy()
        qs = [t.value for t in targets]
        args = inst.gate_args_copy()
        head = name + (f"({','.join(map(repr, args))})" if args else "")
        if is_reload(inst):
            for q in qs:
                if q in lost:
                    lost.discard(q)
                    out.append(f"R {q}")
        elif is_loss_check(inst):
            out.append("MPAD " + " ".join("1" if q in lost else "0" for q in qs))
        elif is_loss_interaction(inst):
            dst = [b for a, b in zip(qs[::2], qs[1::2]) if a in lost and b not in lost]
            if dst:
                out.append(f"PAULI_CHANNEL_1({','.join(map(repr, args))}) {' '.join(map(str, dst))}")
        elif name in HERALDED:
            out += ["MPAD 0" if q in lost else f"{head} {q}" for q in qs]
        elif name in CORRELATED:
            terms = [text if t.value not in lost else f"{text[0]}{anc + 1}" for t, text in zip(targets, str(inst).split(" ")[1:])]
            out.append(f"{head} {' '.join(terms)}")
        elif name in ANNOTATIONS:
            out.append(str(inst))
        elif is_loss(inst):
            pass
        elif name in MEAS:
            for t, text in zip(targets, str(inst).split(" ")[1:]):
                if t.value in lost:
                    out.append(lost_readout)
                else:
                    out.append(f"{head} {text}")     # keeps an inverted target `!q`
        else:
            two = stim.gate_data(name).is_two_qubit_gate
            groups = list(zip(qs[::2], qs[1::2])) if two else [(q,) for q in qs]
            keep = [q for g in groups if not (set(g) & lost) for q in g]
            if keep:
                out.append(f"{head} {' '.join(map(str, keep))}")
        lost |= set(losses.get(k, ()))
    return stim.Circuit("\n".join(out))
