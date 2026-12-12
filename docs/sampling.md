# Sampling API reference

`ellis.compile_sampler` turns a Stim circuit with atom loss into a `Sampler`, and `Sampler.sample` returns the
measurement record, detection events, observables, and heralds of each shot. This page covers
`ellis.compile_sampler`, `ellis.Sampler`, `ellis.SampleResult`, the two sampling routes, and the C++ engine
`ellis._core.MaskFrameSampler`. The sinter adapter `ellis.sinter` is under development.

```python
import ellis
from ellis.noise import surface_memory

circuit = surface_memory(d=5, rounds=5, p=1e-3, p_loss=1e-3)
sampler = ellis.compile_sampler(circuit, seed=1)
sampler.method       # "frame"
sampler.reason       # "one reference proven exact by frame-css"
r = sampler.sample(10**6, bit_packed=True, threads=8)
r.detectors.shape    # (1000000, ceil(num_detectors / 8))
```

## Circuits

The input is a `stim.Circuit`. `compile_sampler` flattens it, so `REPEAT` blocks are allowed. Tagged
instructions add loss, correlated loss, reload, loss checks, and lost-partner noise. Stim parses them, treats the loss
check as an erasure that never happens, and treats the others as no-ops.

| Instruction | Meaning |
| --- | --- |
| `I_ERROR[loss](p) q...` | Each atom `q` is lost with probability `p`. |
| `II_ERROR[loss2](p) a b...` | Each pair `a b` is lost together with probability `p`: both atoms or neither. Frame only. |
| `I_ERROR[loss_all](p) q...` | All targets are lost together with probability `p`: every atom or none. Frame only. |
| `I_ERROR[reload](p) q...` | Each empty slot `q` gets a fresh atom in \|0> with probability `p` (default 1). A present atom is left alone. |
| `HERALDED_ERASE[herald_loss_event](0) q...` | Adds one measurement per target: 1 if `q` is lost at this point, 0 if it is present. Its herald is 0. The probability must be 0. |
| `II_ERROR[loss_interaction](px, py, pz) src dst...` | For each pair, in shots where `src` is lost and `dst` is present, applies X, Y, or Z to `dst` with probabilities `px`, `py`, `pz`. Write it after the gate whose lost operand disturbs the partner. |

A loss check is Clifft's `HERALD_LOSS_EVENT`. Stim counts its bits as measurements, so `DETECTOR` and
`OBSERVABLE_INCLUDE` can read them, and its noiseless reference sample reads them as 0. Stim's
`circuit.detector_error_model()` raises on a circuit with loss checks unless you pass
`approximate_disjoint_errors=True`. Sinter already passes it.

Both routes give a lost atom the same semantics (gate drop):

- A single-qubit gate or noise channel on a lost atom has no effect.
- A two-qubit gate, `DEPOLARIZE2`, or `PAULI_CHANNEL_2` with a lost operand is dropped. The present partner is unchanged.
- A measurement of a lost atom follows the `readout` argument of `compile_sampler`. By default it returns a uniformly random bit, and its herald is 1.
- `R`, `RX`, `RY`, and the reset part of `MR`, `MRX`, and `MRY` do not restore a lost atom. Only `I_ERROR[reload]` does.

Supported operations:

- Every unitary one- and two-qubit Clifford gate Stim knows.
- `X_ERROR`, `Y_ERROR`, `Z_ERROR`, `DEPOLARIZE1`, `DEPOLARIZE2`, `PAULI_CHANNEL_1`, `PAULI_CHANNEL_2`, `I_ERROR`, and `II_ERROR`. An untagged `I_ERROR` or `II_ERROR` does nothing.
- `HERALDED_ERASE` and `HERALDED_PAULI_CHANNEL_1`, untagged. On a lost target they apply no Pauli and record herald bit 0. Frame only.
- `E` and `ELSE_CORRELATED_ERROR`. A term on a lost target has no effect, and the other terms apply. Whether each link of the chain fires does not depend on loss. This is Clifft's rule.
- `R`, `RX`, `RY`, `M`, `MX`, `MY`, `MR`, `MRX`, and `MRY`, with an optional flip probability and inverted targets (`M !q`).
- `MPAD`, `DETECTOR`, `OBSERVABLE_INCLUDE`, `QUBIT_COORDS`, `SHIFT_COORDS`, and `TICK`.

A tag other than `I_ERROR[loss]`, `I_ERROR[loss_all]`, `I_ERROR[reload]`, `II_ERROR[loss2]`,
`II_ERROR[loss_interaction]`, or `HERALDED_ERASE[herald_loss_event]` on `I_ERROR`,
`II_ERROR`, `MPAD`, `HERALDED_ERASE`, or `HERALDED_PAULI_CHANNEL_1` raises `ValueError`, so a misspelled marker such as `I_ERROR[los]` cannot run a
loss-free simulation. Tags on other instructions, such as `CX[noiseless]`, are allowed and ignored.

"Frame only" instructions have no Clifft form, so only the masked frame samples them. With `method="auto"`, a circuit
that contains one and has no reference proven exact raises `ValueError` instead of routing to Clifft. `method="frame"`
still samples it with Stim's unverified reference, and `method="clifft"` raises.

`compile_sampler` raises `ValueError` on anything else, including `MPP`, classically controlled
gates (`CX rec[-1] q`), and sweep bits. The check is `ellis.frame.validate`.

## `ellis.compile_sampler`

```python
ellis.compile_sampler(circuit, *, method="auto", certificate=None, certify_options=None, seed=None,
                      readout=ellis.Readout()) -> Sampler
```

| Parameter | Meaning |
| --- | --- |
| `circuit` | A `stim.Circuit` that passes `ellis.frame.validate`. |
| `method` | `"auto"`, `"frame"`, or `"clifft"`. Any other value raises `ValueError`. |
| `certificate` | A `Certificate` from `ellis.certify.certify`. With `method="auto"`, it replaces the certify step. |
| `certify_options` | Keyword arguments for `certify` when `method="auto"` and `certificate` is `None`. `model` defaults to `MARKED`. |
| `seed` | Seed of the sampler's random stream. `None` draws one from the OS. |
| `readout` | An `ellis.Readout`: what a measurement of a lost atom records. |

### `ellis.Readout`

```python
ellis.Readout(lost=(0.0, 0.0, 1.0))
```

A frozen dataclass. `lost` holds three probabilities that sum to 1: the readout of a lost atom records 0, records
1, or is heralded. A heralded readout records a uniformly random bit and sets its herald. The other two set no
herald. Any other triple raises `ValueError`. The default is the heralded coin. For example,
`Readout(lost=(1, 0, 0))` reads every lost atom as 0 with no herald, so only a loss check can tell the loss apart.
`lost` is the classifier column of Clifft's `lost` level.

The readout does not change certification: a lost readout's bit never depends on the circuit's state.

### Routing

| `method` | Certify | Route |
| --- | --- | --- |
| `"auto"` | `certificate`, or `certify(circuit, model=MARKED, **certify_options)` | The C++ masked frame with `certificate.reference` when the verdict is `"proven"` and no gauge Paulis are needed. Clifft online otherwise. |
| `"frame"` | None | The C++ masked frame. It uses `certificate.reference` when `certificate` is proven without gauge Paulis, and otherwise Stim's reference sample of the loss-free circuit, which is not verified to be exact. |
| `"clifft"` | None | Clifft online. |

`MARKED` places losses and reloads only at the circuit's own markers, which is where sampling puts them. A circuit
without markers is therefore proven with any reference that is exact without loss.

`certify` returns one of four verdicts: `"proven"`, `"contextual"` (no single reference is exact; the certificate
carries a witness), `"consistent_on_family"` (no proof, but no counterexample on the loss patterns tried), and
`"outside-assumptions"`. Only `"proven"` without gauge Paulis routes to the masked frame. A `"proven"` certificate
from the `"diagonal-blocks+gauge"` method needs gauge Paulis, which the C++ engine does not apply, so it routes to
Clifft.

`certify` can take long on circuits that need its exact search. To compile one circuit more than once, certify it
once and pass the certificate:

```python
from ellis.certify import MARKED, certify

cert = certify(circuit, model=MARKED)
a = ellis.compile_sampler(circuit, certificate=cert, seed=1)
b = ellis.compile_sampler(circuit, certificate=cert, seed=2)
```

### Errors

| Exception | When |
| --- | --- |
| `ValueError` | `circuit` uses an unsupported operation or an unknown tag on a noise placeholder, a frame-only instruction would route to Clifft, or `method` is not one of the three values. |

## `ellis.Sampler`

| Member | Meaning |
| --- | --- |
| `method` | `"frame"` or `"clifft"`. |
| `reason` | Why `compile_sampler` chose the route, for example `"one reference proven exact by frame-css"` or `"certify verdict 'contextual' (exact-search): no reference is proven exact"`. |
| `certificate` | The `Certificate` used for routing, or `None` when `method` was `"frame"` or `"clifft"`. |
| `readout` | The `Readout` the sampler uses. |
| `num_qubits`, `num_measurements`, `num_detectors`, `num_observables` | Sizes of the flattened circuit. |
| `sample(shots, *, bit_packed=False, threads=1)` | Returns a `SampleResult` for `shots` shots. |

`sample` runs one simulation pass per call and fills all four fields of the result from it. `threads` spreads shots
across threads. Results for a given seed do not depend on `threads`. Each call continues the sampler's random stream,
so two calls return different shots.

## `ellis.SampleResult`

A frozen dataclass with four NumPy arrays. Row `s` of each array belongs to shot `s`.

| Field | Columns | Value |
| --- | --- | --- |
| `measurements` | one per measurement, in record order | The measured bit. A lost readout follows the `Readout`. A loss check is 1 where its atom is lost. |
| `detectors` | one per `DETECTOR` | 1 when the detector's parity differs from its value in Stim's noiseless reference sample, as in Stim's detector sampler. |
| `observables` | one per observable index | 1 when the observable differs from its value in Stim's noiseless reference sample. |
| `heralds` | one per measurement, same as `measurements` | 1 when that measurement read a lost atom and the `Readout` heralded it. |

Array layout:

| `bit_packed` | dtype | Shape |
| --- | --- | --- |
| `False` (default, as in Stim) | `bool` | `(shots, n)` |
| `True` | `uint8` | `(shots, ceil(n / 8))`, 8 bits per byte in little-endian bit order, as in Stim |

Facts about `heralds`:

- A herald marks a measurement, not a loss event. An atom that is lost and never measured again sets no herald. An atom measured three times while lost sets three.
- After a successful reload, later measurements of the atom have herald 0.
- `MPAD` and loss-check columns always have herald 0.
- `measurements[heralds]` is the set of placeholder bits.
- With a `Readout` that does not always herald, some lost readouts have herald 0. A loss check right before the readout tells them apart.

## Routes

### C++ masked frame

`ellis._core.MaskFrameSampler` is a Pauli-frame simulator built on Stim's `FrameSimulator`. It keeps one alive bit per
atom and shot, and every gate is masked by it. All shots share one reference record, the certified one when the route
comes from `"auto"`. It simulates 256 shots per AVX2 word (128 per SSE2 word, 64 on arm64), in batches of up to 2048 shots, and runs Stim's
`STORE_EVERYTHING_TO_MEMORY` mode, so detectors are computed during the simulation.

### Clifft online

The Clifft route uses `clifft.noncomp` 0.13.0 in `execution="online"` mode, which simulates each shot's own lossy
circuit one shot at a time, so it needs no reference. `ellis-qec` depends on `clifft>=0.13,<0.14`, so Clifft is
installed with ELLIS.

`ellis._clifft` translates the circuit with `ellis.to_clifft` before handing it to Clifft:

- `I_ERROR[loss](p)` becomes `LOSS(p)`.
- `HERALDED_ERASE[herald_loss_event](0)` becomes `HERALD_LOSS_EVENT`.
- `II_ERROR[loss_interaction](px, py, pz)` becomes `LOSS_INTERACTION(px, py, pz)`.
- `I_ERROR[reload](p)` becomes a named `LEVEL_TRANSITION` that moves the `lost` level to `g` with probability `p`. All other entries of the transition matrix are 0. In Clifft a diagonal 1 is a jump onto the same level, which would collapse a present atom.
- Tags are removed from other instructions, because Clifft accepts tags only on `LEVEL_TRANSITION`.
- The model uses the classifier `[[1,0,0,0,p0], [0,1,0,0,p1], [0,0,1,1,herald]]`, with `(p0, p1, herald)` from the `Readout`. The third row heralds a readout of a leaked level. The model sets `reset_restores_lost=False`.

Clifft reports raw detector and observable parities. `ellis._clifft` XORs them with constants computed once from
Stim, so both routes report the same convention.

## `ellis.to_clifft` and `ellis.from_clifft`

```python
text, model_kwargs = ellis.to_clifft(circuit, readout=ellis.Readout())
circuit, readout = ellis.from_clifft(text, **model_kwargs)
```

`to_clifft` returns Clifft text and the keyword arguments of `clifft.noncomp.Model`, so
`noncomp.Model(**model_kwargs)` builds the model. `from_clifft` takes the same keyword arguments. Both directions
exchange keyword arguments rather than a `Model`, because a built `Model` keeps its transitions, classifier, and
initial state in C++, where Python cannot read them back.

`to_clifft` writes the same text and model as the Clifft route above. It flattens `REPEAT` blocks and drops tags
other than ELLIS's markers. It raises `ValueError` on frame-only instructions.

`from_clifft` reads Clifft text that ELLIS can sample exactly:

| Clifft | ELLIS |
| --- | --- |
| `LOSS(p) q` | `I_ERROR[loss](p) q` |
| `HERALD_LOSS_EVENT q` | `HERALDED_ERASE[herald_loss_event](0) q` |
| `LOSS_INTERACTION(px, py, pz) src dst` | `II_ERROR[loss_interaction](px, py, pz) src dst` |
| `gate_partner_effects={"lost": PartnerEffect(pauli=...)}`, and `interactions` rules with `source_status="lost"` | `II_ERROR[loss_interaction]` after every two-qubit Clifford gate, in each direction, with the rule's Pauli where a rule matches the gate and source operand, before any hooked transition |
| `LEVEL_TRANSITION[name] q`, with `T[lost][g] = T[lost][e] = p` and every other entry 0 | `I_ERROR[loss](p) q` |
| `LEVEL_TRANSITION[name] q`, with `T[g][lost] = p` and every other entry 0 | `I_ERROR[reload](p) q` |
| a transition whose key names a gate, such as `"CZ"` | the marker after every such gate, on its targets |
| `initial_state` with weight only on `g` and `lost` | `I_ERROR[loss](p_lost)` on every qubit at the start |
| `reset_restores_lost=True` | `I_ERROR[reload]` before every reset; `MR`, `MRX`, and `MRY` split into readout, reload, and reset |
| the classifier's `lost` column | the returned `Readout` |

`from_clifft` raises `ValueError`, naming the construct and its line where it has one, on:

- `LEAKAGE`, `LEAKAGE_INTERACTION`, `HERALD_LEAKAGE_EVENT`, `READOUT_NOISE`, and `EXP_VAL`.
- `HERALDED_ERASE` and `HERALDED_PAULI_CHANNEL_1`, which Clifft does not run.
- Non-Clifford gates, and anything else Stim cannot parse.
- A transition matrix of any other shape, a transition the model does not define, and an `initial_state` with weight on `e` or a leaked level.
- A classifier whose `g` or `e` column is not the identity (readout confusion).
- A nonzero `"leaked"` partner effect or rule, and spreading from a lost atom.
- Loss in a circuit with readouts but no classifier, as Clifft itself does.
- Anything `ellis.frame.validate` rejects, such as `MPP` or classically controlled gates.

It also raises wherever `noncomp.Model(**model_kwargs)` raises, because it builds the model first.

`ellis.from_clifft(*ellis.to_clifft(circuit, readout))` returns the flattened circuit and the readout. The circuit
loses tags other than ELLIS's markers, and `I_ERROR[reload](1)` comes back as `I_ERROR[reload]`.

## Performance

Measured on one AMD EPYC 7V13 core with `surface_memory(d, rounds=d, p=1e-3, p_loss=1e-3)`, best of three runs:

| Route | Circuit | Shots | `bit_packed=True` | `bit_packed=False` |
| --- | --- | --- | --- | --- |
| frame | d=7 (385 measurements) | 200,000 | 0.049 s | 0.090 s |
| frame | d=15 (3585 measurements) | 50,000 | 0.120 s | 0.198 s |
| clifft | d=5 | 12,000 | 0.638 s | 0.633 s |
| clifft | d=7 | 4,000 | 0.756 s | 0.764 s |

On the frame route, packed output is faster because the simulation is the same and the output is 8 times smaller.
Unpacked output spends the difference expanding bits into bytes and writing them. On the Clifft route, the per-shot
simulation dominates and packing makes no difference. At d=7, Clifft samples about 5 kshots/s and the masked frame
about 4000 kshots/s.

## `ellis._core.MaskFrameSampler`

The C++ engine without certify or routing. The tests and `tools/bench/bench_frame.py` use it directly.

```python
ellis._core.MaskFrameSampler(circuit, *, reference=None, seed=None, batch_size=0, simd_width=0,
                             lost_readout=(0, 0, 1))
```

| Member | Meaning |
| --- | --- |
| `reference` (argument) | The shared reference record, `num_measurements` bits. `None` uses Stim's reference sample of the circuit without loss markers and without Pauli gates. |
| `batch_size` (argument) | Shots per batch, a power of two at least the SIMD width. 0 picks the largest batch, up to 2048, whose frame fits in 512 KB. |
| `lost_readout` (argument) | `Readout.lost`: the probabilities that a lost readout records 0, records 1, or is heralded. |
| `simd_width` (argument) | A width in `ellis._core.SIMD_WIDTHS`: 256, 128 and 64 with AVX2, 128 and 64 with SSE2, 64 on arm64. 0 picks the widest. |
| `sample(shots, *, bit_packed=False, threads=1)` | Returns `(measurements, detectors, observables, heralds)`. |
| `batch_size` (property) | The batch size in use. |
| `reference`, `lost_readout`, `num_qubits`, `num_measurements`, `num_detectors`, `num_observables`, `num_instructions`, `simd_width` | Read-only properties. |

Results depend on `seed`, `batch_size`, and `simd_width`, and not on `threads`.

`ellis._core` loads one build of the module: `ellis._core_avx2`, `ellis._core_sse2`, or `ellis._core_polyfill`. Each
build is compiled with its own machine flags and its own copy of Stim, because Stim fixes its SIMD word width at compile
time. `ellis._core.VARIANT` names the build that was loaded, which is the fastest installed build that this CPU runs.
x86-64 wheels contain `avx2` and `sse2`, arm64 wheels contain `polyfill`, and a source build contains the best build for
the machine that compiled it. To force a build, set `ELLIS_SIMD=avx2`, `sse2`, or `polyfill` before you import ELLIS.
If that build is not installed or this CPU cannot run it, the import raises `ImportError`.

## Removed from main

The NumPy reference sampler `ellis.frame.sample` and its research options (`gauge`, `canonical`, `ref_table`,
`reference_blocks`, `reference_provider`, `return_losses`, `software_feedforward`, `lost_partner_idle_p`, and
`forced_losses`) are on branch `frame-css-worst-case`. To force a loss in every shot, insert `I_ERROR[loss](1)` markers.
`ellis.check_exact.mark_losses(circuit, losses)` does this.
