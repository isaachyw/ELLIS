"""Clifft text and models to and from ELLIS circuits.

    text, model_kwargs = ellis.to_clifft(circuit, readout)      # noncomp.Model(**model_kwargs) builds the model
    circuit, readout = ellis.from_clifft(text, **model_kwargs)  # keyword arguments named like noncomp.Model's

A built noncomp.Model keeps its transitions, classifier and initial state in C++, so both directions exchange the
Model's keyword arguments, not a Model.  Each direction is exact: to_clifft raises on an ELLIS instruction with no
Clifft form, and from_clifft raises on a Clifft construct ELLIS cannot sample exactly, naming it.

ELLIS -> Clifft: `I_ERROR[loss](p)` is `LOSS(p)`, `I_ERROR[reload](p)` a named `LEVEL_TRANSITION` from lost to g,
a loss check `HERALD_LOSS_EVENT`, the Readout the classifier's lost column, and other tags are dropped (Clifft accepts
tags only on LEVEL_TRANSITION).  Clifft -> ELLIS reads those back, and also: a transition matrix that loses g and e
at one rate (and nothing else) as a loss marker, a transition named after a gate (a hook) as markers after every
such gate, `initial_state` with weight only on g and lost as a loss marker on every qubit at the start, and
`reset_restores_lost=True` as a reload marker before every reset (MR, MRX and MRY split into readout and reset), and
`LOSS_INTERACTION` and lost-status partner effects (gate_partner_effects["lost"] and interaction rules) as
`II_ERROR[loss_interaction]` after each matching two-qubit gate.
"""
import re

import stim
from clifft import noncomp

from ellis import frame as mf

G, E, LEAK_G, LEAK_E, LOST = range(5)  # Clifft's levels
REJECTED = {"LEAKAGE", "LEAKAGE_INTERACTION", "HERALD_LEAKAGE_EVENT", "READOUT_NOISE", "EXP_VAL",
            "HERALDED_ERASE", "HERALDED_PAULI_CHANNEL_1"}  # the last two: Clifft does not run them
_LINE = re.compile(r"^(\s*)([A-Za-z_][A-Za-z0-9_]*)(?:\[([^\]]*)\])?(?:\(([^)]*)\))?(.*)$")


def reload_transition(p: float) -> list[list[float]]:
    """T[to][from]: an empty slot gets a fresh atom in |0> (level g) with probability p.  Every other entry is zero,
    i.e. no jump: a diagonal 1 would be a jump onto the same level, which collapses a present atom's state."""
    t = [[0.0] * 5 for _ in range(5)]
    t[G][LOST] = p
    return t


def classifier(readout: mf.Readout) -> list[list[float]]:
    """P[record 0, record 1, herald][level]: g and e read as themselves, leaked levels are heralded, lost follows
    the readout."""
    p0, p1, herald = readout.lost
    return [[1, 0, 0, 0, p0], [0, 1, 0, 0, p1], [0, 0, 1, 1, herald]]


def to_clifft(circuit: stim.Circuit, readout: mf.Readout = mf.HERALDED_COIN) -> tuple[str, dict]:
    """Clifft text of the flattened circuit, and the noncomp.Model keyword arguments it needs: the classifier with
    the readout as its lost column, the reload transitions, and reset_restores_lost=False."""
    mf.validate(circuit)
    lines, names = [], {}
    for inst in circuit.flattened():
        targets, args = inst.targets_copy(), inst.gate_args_copy()
        qs = " ".join(str(t.value) for t in targets)
        if mf.is_frame_only(inst):
            raise ValueError(f"`{inst}` has no Clifft form: it runs only on the masked frame")
        if mf.is_loss(inst):
            lines.append(f"LOSS({args[0]!r}) {qs}")
        elif mf.is_loss_check(inst):
            lines.append(f"HERALD_LOSS_EVENT {qs}")
        elif mf.is_loss_interaction(inst):
            lines.append(f"LOSS_INTERACTION({','.join(map(repr, args))}) {qs}")
        elif mf.is_reload(inst):
            p = args[0] if args else 1.0
            lines.append(f"LEVEL_TRANSITION[{names.setdefault(p, f'reload{len(names)}')}] {qs}")
        elif inst.name != "I_ERROR":
            lines.append(str(stim.CircuitInstruction(inst.name, targets, args)))
    model = {"classifier": noncomp.Classifier(classifier(readout)),
             "transitions": {name: reload_transition(p) for p, name in names.items()},
             "reset_restores_lost": False}
    return "\n".join(lines), model


def _marker(t, name) -> str:
    """The ELLIS marker of a transition matrix, or ValueError: only pure loss and pure reload are exact."""
    t = [[float(x) for x in row] for row in t]
    rest = [t[i][j] for i in range(5) for j in range(5) if (i, j) not in ((LOST, G), (LOST, E), (G, LOST))]
    if not any(rest):
        p, r = t[LOST][G], t[G][LOST]
        if p == t[LOST][E] and p > 0 and r == 0:
            return f"I_ERROR[loss]({p!r})"
        if r > 0 and p == t[LOST][E] == 0:
            return "I_ERROR[reload]" if r == 1 else f"I_ERROR[reload]({r!r})"
    raise ValueError(f"transition `{name}` has no exact ELLIS form: ELLIS takes only a loss of g and e at one rate "
                     f"(T[lost][g] = T[lost][e]) or a reload (T[g][lost]), with every other entry 0")


def _rewrite(text: str, markers: dict) -> str:
    """Clifft's own instructions written as tagged Stim; raises on the ones ELLIS cannot sample exactly."""
    out = []
    for n, line in enumerate(text.splitlines(), 1):
        code = line.split("#", 1)[0]
        m = _LINE.match(code)
        name = m.group(2).upper() if m else ""
        if name in REJECTED:
            raise ValueError(f"line {n} `{line.strip()}`: `{name}` has no exact ELLIS form")
        if name == "LOSS":
            code = f"{m.group(1)}I_ERROR[loss]({m.group(4)}){m.group(5)}"
        elif name == "HERALD_LOSS_EVENT":
            code = f"{m.group(1)}HERALDED_ERASE[herald_loss_event](0){m.group(5)}"
        elif name == "LOSS_INTERACTION":
            code = f"{m.group(1)}II_ERROR[loss_interaction]({m.group(4)}){m.group(5)}"
        elif name == "LEVEL_TRANSITION":
            key = m.group(3)
            if key not in markers:
                raise ValueError(f"line {n} `{line.strip()}`: transition `{key}` is not in the model")
            code = f"{m.group(1)}{markers[key]}{m.group(5)}"
        out.append(code)
    return "\n".join(out)


def _parse(text: str, original: str) -> stim.Circuit:
    try:
        return stim.Circuit(text)
    except ValueError:
        pass
    for n, (line, code) in enumerate(zip(original.splitlines(), text.splitlines()), 1):
        if code.strip() and not code.strip().startswith("}") and not code.strip().endswith("{"):
            try:
                stim.Circuit(code)
            except ValueError as e:
                raise ValueError(f"line {n} `{line.strip()}`: not a Clifford instruction ELLIS samples ({e})") from None
    raise ValueError("the text does not parse as a Stim circuit")


def from_clifft(text: str, **model_kwargs) -> tuple[stim.Circuit, mf.Readout]:
    """The ELLIS circuit and Readout of Clifft text under noncomp.Model(**model_kwargs).  Raises ValueError on
    leakage, readout noise, expectation values, non-Clifford gates, a classifier with readout confusion, a transition
    or initial state that is not pure loss or reload, and leaked-status partner effects; and TypeError or
    ValueError where noncomp.Model itself rejects the arguments."""
    noncomp.Model(**model_kwargs)
    transitions = model_kwargs.get("transitions") or {}
    hooks = {}
    markers = {}
    for key, t in transitions.items():
        markers[key] = _marker(t, key)
        try:
            hooks[stim.gate_data(key).name] = markers[key]   # a key naming a gate fires after every such gate
        except (IndexError, KeyError, ValueError):
            pass
    partners = _partner_effects(model_kwargs.get("gate_partner_effects") or {}, model_kwargs.get("interactions") or ())

    circuit = _parse(_rewrite(text, markers), text)
    initial = model_kwargs.get("initial_state")
    restore = model_kwargs.get("reset_restores_lost", False)
    if initial is not None and (initial[E] or initial[LEAK_G] or initial[LEAK_E]):
        raise ValueError(f"initial_state {list(initial)} has no exact ELLIS form: only g and lost may have weight")
    p_start = float(initial[LOST]) if initial is not None else 0.0
    if hooks or restore or p_start or partners:
        circuit = _expand(circuit.flattened(), hooks, restore, p_start, partners)

    cls = model_kwargs.get("classifier")
    if cls is None:
        if circuit.num_measurements and any(mf.is_loss(inst) for inst in circuit.flattened()):
            raise ValueError("a model that can lose qubits needs a classifier when the circuit measures, as in Clifft")
        readout = mf.HERALDED_COIN
    else:
        rows = [[float(x) for x in row] for row in cls.matrix]
        if [r[G] for r in rows] != [1, 0, 0] or [r[E] for r in rows] != [0, 1, 0]:
            raise ValueError(f"classifier {rows}: readout confusion of g or e has no exact ELLIS form")
        readout = mf.Readout(tuple(r[LOST] for r in rows))
    mf.validate(circuit)
    return circuit, readout


def _partner_effects(defaults, rules) -> dict:
    """{(gate, source operand): (px, py, pz)} of every two-qubit Clifford gate, from the lost-status default and the
    rules that override it.  Leaked-status effects, and spreading from a lost atom, have no ELLIS form."""
    for status, effect in defaults.items():
        if status != "lost" and (any(effect.pauli) or effect.spread_probability):
            raise ValueError(f"gate_partner_effects[{status!r}] has no exact ELLIS form")
    for rule in rules:
        if rule.source_status != "lost" and (any(rule.effect.pauli) or rule.effect.spread_probability):
            raise ValueError(f"an interaction rule with source status {rule.source_status!r} has no exact ELLIS form")
    for effect in [defaults.get("lost")] + [r.effect for r in rules]:
        if effect is not None and effect.spread_probability:
            raise ValueError("spreading from a lost atom has no exact ELLIS form")
    default = tuple(float(x) for x in defaults["lost"].pauli) if "lost" in defaults else (0.0, 0.0, 0.0)
    out = {(g, s): default for g in mf.UNITARY_2Q for s in (0, 1)}
    for rule in rules:
        if rule.source_status == "lost":
            out[(stim.gate_data(rule.gate).name, rule.source_operand)] = tuple(float(x) for x in rule.effect.pauli)
    return {key: pauli for key, pauli in out.items() if any(pauli)}


def _expand(flat: stim.Circuit, hooks: dict, restore: bool, p_start: float, partners: dict) -> stim.Circuit:
    """Partner effects and hooks as markers after their gates (in Clifft's order), reloads before resets, and the
    starting loss."""
    lines = [f"I_ERROR[loss]({p_start!r}) " + " ".join(map(str, range(flat.num_qubits)))] if p_start else []
    for inst in flat:
        name, text = inst.name, str(inst)
        qs = " ".join(str(t.value) for t in inst.targets_copy())
        if restore and name in mf.RESET:
            lines.append(f"I_ERROR[reload] {qs}")
        if restore and name in ("MR", "MRX", "MRY"):
            basis, args = name[2:], inst.gate_args_copy()
            head = f"M{basis}" + (f"({args[0]!r})" if args else "")
            for t, tt in zip(inst.targets_copy(), text.split(" ")[1:]):
                lines += [f"{head} {tt}", f"I_ERROR[reload] {t.value}", f"R{basis} {t.value}"]
        else:
            lines.append(text)
        for source in (0, 1):
            if (name, source) in partners:
                pairs = zip(inst.targets_copy()[source::2], inst.targets_copy()[1 - source::2])
                args = ",".join(map(repr, partners[(name, source)]))
                lines.append(f"II_ERROR[loss_interaction]({args}) " + " ".join(f"{a.value} {b.value}" for a, b in pairs))
        if name in hooks:
            lines.append(f"{hooks[name]} {qs}")
    return stim.Circuit("\n".join(lines))
