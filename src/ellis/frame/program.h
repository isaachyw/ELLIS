// A Stim circuit prepared for the masked frame: flattened, validated, and each instruction tagged with
// how the masked frame executes it (unchanged by stim::FrameSimulator, or masked).
#pragma once

#include <cstdint>
#include <vector>

#include "stim/circuit/circuit.h"

namespace maskframe {

enum class Kind : uint8_t {
    SKIP,             // annotations, identities, untagged I_ERROR
    STIM,             // stim::FrameSimulator::do_gate unchanged: single-qubit Cliffords and noise, resets,
                      // detectors, observables.  A lost qubit's frame is never read again, so these need no mask.
    PAULI,            // X / Y / Z gates flip the frame (the reference is computed without them)
    TWO_QUBIT,        // two-qubit Clifford, dropped where either operand is lost
    MEASURE,          // M, MX, MY, MR, MRX, MRY: a lost qubit reads as a heralded uniformly random bit
    MPAD,
    DEPOLARIZE2,      // dropped where either operand is lost, like the gate it follows
    PAULI_CHANNEL_2,  // likewise
    LOSS,             // I_ERROR[loss](p): each target is lost with probability p
    RELOAD,           // I_ERROR[reload](p): each empty target slot gets a fresh atom in |0> with probability p (default 1)
    LOSS_CHECK,       // HERALDED_ERASE[herald_loss_event](0): records 1 where the target is lost, 0 where present
    LOSS_INTERACTION, // II_ERROR[loss_interaction](px, py, pz) src dst: the Pauli channel on dst where src is lost
    LOSS2,            // II_ERROR[loss2](p) a b: each pair is lost together with probability p
    LOSS_ALL,         // I_ERROR[loss_all](p) q...: every target is lost together with probability p
    HERALDED,         // HERALDED_ERASE / HERALDED_PAULI_CHANNEL_1 with lost targets masked (no Pauli, herald bit 0)
};

/// What a lost atom's readout records: 0 with probability p0, 1 with p1, and with probability herald a heralded
/// uniformly random placeholder bit.  The three sum to 1; the default is the heralded coin.
struct LostReadout {
    double p0 = 0, p1 = 0, herald = 1;
};

struct Program {
    stim::Circuit circuit;           // flattened
    stim::CircuitStats stats;
    std::vector<Kind> kinds;         // one per instruction of `circuit`
    std::vector<uint8_t> reference;  // the reference record (0/1 per measurement)
    std::vector<uint8_t> detector_flip;    // XORed into detectors / observables, so that detection events keep
    std::vector<uint8_t> observable_flip;  // Stim's convention (relative to Stim's own reference sample)
    LostReadout lost_readout;
};

/// Flattens and validates `circuit`.  `reference` (num_measurements bytes, or null) overrides the default
/// reference: Stim's reference sample of the circuit without loss instructions and without Pauli gates.
Program compile(const stim::Circuit &circuit, const uint8_t *reference, LostReadout lost_readout = {});

}  // namespace maskframe
