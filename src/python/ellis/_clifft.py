"""Clifft's noncomputational sampler in online mode, on ELLIS circuits: the sampling route for circuits without a
proven common reference.  Clifft simulates each shot's own lossy circuit, so it needs no reference.

Its semantics match the masked frame's: a two-qubit gate or two-qubit noise channel with a lost operand is dropped
and leaves the present partner alone (Clifft's default without gate_partner_effects), a lost readout follows the
Readout (the classifier's lost column; a heralded uniform bit by default), resets do not restore a lost atom
(reset_restores_lost=False), and only reload markers do.  ellis.translate.to_clifft writes the text and the model.
Clifft reports raw detector parities; ELLIS reports them relative to Stim's noiseless reference sample.
"""
import numpy as np
import stim
from clifft import noncomp

from ellis import frame as mf
from ellis.translate import to_clifft


def _bits(a: np.ndarray, bit_packed: bool) -> np.ndarray:
    return np.packbits(a, axis=1, bitorder="little") if bit_packed else a.astype(bool)


class Backend:
    def __init__(self, circuit: stim.Circuit, seed: int | None, readout: mf.Readout = mf.HERALDED_COIN):
        text, model_kwargs = to_clifft(circuit, readout)
        model = noncomp.Model(**model_kwargs)
        self.program = noncomp.compile(text, model, execution="online")  # fixed execution rejects named transitions
        self._seeds = np.random.default_rng(seed)
        zero = np.zeros((1, circuit.num_measurements), bool)
        dets, obs = circuit.compile_m2d_converter().convert(measurements=zero, separate_observables=True)
        self._detector_flip, self._observable_flip = dets[0].astype(np.uint8), obs[0].astype(np.uint8)

    def sample(self, shots: int, bit_packed: bool, threads: int):
        r = self.program.sample(shots, seed=int(self._seeds.integers(2**63)), threads=threads)
        return (_bits(r.measurements, bit_packed), _bits(r.detectors ^ self._detector_flip, bit_packed),
                _bits(r.observables ^ self._observable_flip, bit_packed), _bits(r.heralds, bit_packed))
