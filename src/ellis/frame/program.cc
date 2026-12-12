#include "ellis/frame/program.h"

#include <cmath>
#include <stdexcept>
#include <string>

#include "stim/gates/gates.h"
#include "stim/simulators/tableau_simulator.h"

namespace maskframe {
namespace {

using stim::GateType;

bool is_loss(const stim::CircuitInstruction &inst) {
    return inst.gate_type == GateType::I_ERROR && inst.tag == "loss";
}

bool is_reload(const stim::CircuitInstruction &inst) {
    return inst.gate_type == GateType::I_ERROR && inst.tag == "reload";
}

bool is_loss_check(const stim::CircuitInstruction &inst) {
    return inst.gate_type == GateType::HERALDED_ERASE && inst.tag == "herald_loss_event";
}

bool is_loss_interaction(const stim::CircuitInstruction &inst) {
    return inst.gate_type == GateType::II_ERROR && inst.tag == "loss_interaction";
}

bool is_loss2(const stim::CircuitInstruction &inst) {
    return inst.gate_type == GateType::II_ERROR && inst.tag == "loss2";
}

bool is_loss_all(const stim::CircuitInstruction &inst) {
    return inst.gate_type == GateType::I_ERROR && inst.tag == "loss_all";
}

/// Loss markers: removed from the default reference circuit.
bool is_loss_marker(const stim::CircuitInstruction &inst) {
    return is_loss(inst) || is_loss2(inst) || is_loss_all(inst) || is_reload(inst);
}

bool is_marker(const stim::CircuitInstruction &inst) {
    return is_loss_marker(inst) || is_loss_check(inst) || is_loss_interaction(inst);
}

/// The placeholder instructions on which only ELLIS's own tags are allowed (ellis.frame.TAG_CHECKED).
bool is_tag_checked(GateType g) {
    return g == GateType::I_ERROR || g == GateType::II_ERROR || g == GateType::MPAD ||
           g == GateType::HERALDED_ERASE || g == GateType::HERALDED_PAULI_CHANNEL_1;
}

bool is_pauli_gate(GateType g) {
    return g == GateType::X || g == GateType::Y || g == GateType::Z;
}

[[noreturn]] void reject(size_t k, const stim::CircuitInstruction &inst, const std::string &why) {
    throw std::invalid_argument("instruction " + std::to_string(k) + " `" + inst.str() + "`: " + why);
}

/// How the masked frame runs an instruction; UNSUPPORTED is returned as nullopt-like `false`.
bool classify(const stim::CircuitInstruction &inst, Kind &kind) {
    switch (inst.gate_type) {
        case GateType::TICK:
        case GateType::QUBIT_COORDS:
        case GateType::SHIFT_COORDS:
        case GateType::I:
        case GateType::II:
            kind = Kind::SKIP;
            return true;
        case GateType::II_ERROR:
            kind = is_loss_interaction(inst) ? Kind::LOSS_INTERACTION : is_loss2(inst) ? Kind::LOSS2 : Kind::SKIP;
            return true;
        case GateType::I_ERROR:
            kind = is_loss(inst)       ? Kind::LOSS
                   : is_loss_all(inst) ? Kind::LOSS_ALL
                   : is_reload(inst)   ? Kind::RELOAD
                                       : Kind::SKIP;
            return true;
        case GateType::DETECTOR:
        case GateType::OBSERVABLE_INCLUDE:
        // Single-qubit Cliffords: the frame update ignores signs, exactly as in stim::FrameSimulator.
        case GateType::H:
        case GateType::H_XY:
        case GateType::H_YZ:
        case GateType::H_NXY:
        case GateType::H_NXZ:
        case GateType::H_NYZ:
        case GateType::S:
        case GateType::S_DAG:
        case GateType::SQRT_X:
        case GateType::SQRT_X_DAG:
        case GateType::SQRT_Y:
        case GateType::SQRT_Y_DAG:
        case GateType::C_XYZ:
        case GateType::C_NXYZ:
        case GateType::C_XNYZ:
        case GateType::C_XYNZ:
        case GateType::C_ZYX:
        case GateType::C_NZYX:
        case GateType::C_ZNYX:
        case GateType::C_ZYNX:
        // Single-qubit noise: applying it to a lost qubit's (never read) frame changes nothing.
        case GateType::X_ERROR:
        case GateType::Y_ERROR:
        case GateType::Z_ERROR:
        case GateType::DEPOLARIZE1:
        case GateType::PAULI_CHANNEL_1:
        // Correlated errors: a term on a lost target flips a frame nothing reads again (a reload overwrites it),
        // so the terms apply to present targets only and the chain's decisions do not depend on loss (Clifft's rule).
        case GateType::E:
        case GateType::ELSE_CORRELATED_ERROR:
            kind = Kind::STIM;
            return true;
        case GateType::X:
        case GateType::Y:
        case GateType::Z:
            kind = Kind::PAULI;
            return true;
        case GateType::CX:
        case GateType::CY:
        case GateType::CZ:
        case GateType::XCX:
        case GateType::XCY:
        case GateType::XCZ:
        case GateType::YCX:
        case GateType::YCY:
        case GateType::YCZ:
        case GateType::SWAP:
        case GateType::ISWAP:
        case GateType::ISWAP_DAG:
        case GateType::CXSWAP:
        case GateType::SWAPCX:
        case GateType::CZSWAP:
        case GateType::SQRT_XX:
        case GateType::SQRT_XX_DAG:
        case GateType::SQRT_YY:
        case GateType::SQRT_YY_DAG:
        case GateType::SQRT_ZZ:
        case GateType::SQRT_ZZ_DAG:
            kind = Kind::TWO_QUBIT;
            return true;
        case GateType::M:
        case GateType::MX:
        case GateType::MY:
        case GateType::MR:
        case GateType::MRX:
        case GateType::MRY:
            kind = Kind::MEASURE;
            return true;
        case GateType::R:
        case GateType::RX:
        case GateType::RY:
            kind = Kind::STIM;
            return true;
        case GateType::MPAD:
            kind = Kind::MPAD;
            return true;
        case GateType::HERALDED_ERASE:
            kind = is_loss_check(inst) ? Kind::LOSS_CHECK : Kind::HERALDED;
            return true;
        case GateType::HERALDED_PAULI_CHANNEL_1:
            kind = Kind::HERALDED;
            return true;
        case GateType::DEPOLARIZE2:
            kind = Kind::DEPOLARIZE2;
            return true;
        case GateType::PAULI_CHANNEL_2:
            kind = Kind::PAULI_CHANNEL_2;
            return true;
        default:  // MPP, SPP, pair measurements, correlated and heralded errors, ...
            return false;
    }
}

}  // namespace

Program compile(const stim::Circuit &circuit, const uint8_t *reference, LostReadout lost_readout) {
    const auto &r = lost_readout;
    if (!(r.p0 >= 0 && r.p1 >= 0 && r.herald >= 0) || std::abs(r.p0 + r.p1 + r.herald - 1) > 1e-9) {
        throw std::invalid_argument("the lost readout (p0, p1, herald) must be probabilities that sum to 1");
    }
    Program prog;
    prog.lost_readout = lost_readout;
    prog.circuit = circuit.flattened();
    prog.stats = prog.circuit.compute_stats();
    const auto &ops = prog.circuit.operations;

    // Validate, classify, and remember which measurements each detector / observable reads.
    std::vector<std::vector<uint64_t>> detector_records, observable_records(prog.stats.num_observables);
    uint64_t m = 0;
    bool has_pauli_gates = false;
    prog.kinds.reserve(ops.size());
    for (size_t k = 0; k < ops.size(); k++) {
        const auto &inst = ops[k];
        if (!inst.tag.empty() && is_tag_checked(inst.gate_type) && !is_marker(inst)) {
            reject(k, inst, "unknown tag `" + std::string(inst.tag) + "` on `" +
                                std::string(stim::GATE_DATA[inst.gate_type].name) + "`");
        }
        Kind kind;
        if (!classify(inst, kind)) {
            reject(k, inst, "`" + std::string(stim::GATE_DATA[inst.gate_type].name) + "` is not supported by the masked frame");
        }
        if ((kind == Kind::LOSS || kind == Kind::LOSS2 || kind == Kind::LOSS_ALL) && inst.args.size() != 1) {
            reject(k, inst, "`" + std::string(stim::GATE_DATA[inst.gate_type].name) + "[" + std::string(inst.tag) +
                                "]` takes exactly one probability");
        }
        if (kind == Kind::RELOAD && inst.args.size() > 1) {
            reject(k, inst, "`I_ERROR[reload]` takes at most one probability");
        }
        if (kind == Kind::LOSS_INTERACTION &&
            !(inst.args.size() == 3 && inst.args[0] >= 0 && inst.args[1] >= 0 && inst.args[2] >= 0 &&
              inst.args[0] + inst.args[1] + inst.args[2] <= 1)) {
            reject(k, inst, "`II_ERROR[loss_interaction]` takes three probabilities (px, py, pz) with sum at most 1");
        }
        if (kind == Kind::LOSS_CHECK && !(inst.args.size() == 1 && inst.args[0] == 0)) {
            reject(k, inst, "`HERALDED_ERASE[herald_loss_event]` takes the probability 0");
        }
        const bool annotation = inst.gate_type == GateType::DETECTOR || inst.gate_type == GateType::OBSERVABLE_INCLUDE;
        std::vector<uint64_t> records;
        for (const auto &t : inst.targets) {
            if (annotation && t.is_measurement_record_target()) {
                records.push_back(m - (t.data & stim::TARGET_VALUE_MASK));
            } else if (annotation) {
                reject(k, inst, "observables with Pauli targets are not supported");
            } else if (t.is_measurement_record_target() || t.is_sweep_bit_target()) {
                reject(k, inst, "classically controlled operations are not supported");
            }
        }
        if (inst.gate_type == GateType::DETECTOR) {
            detector_records.push_back(std::move(records));
        } else if (inst.gate_type == GateType::OBSERVABLE_INCLUDE) {
            auto &dst = observable_records[(size_t)inst.args[0]];
            dst.insert(dst.end(), records.begin(), records.end());
        }
        m += inst.count_measurement_results();
        has_pauli_gates |= is_pauli_gate(inst.gate_type);
        prog.kinds.push_back(kind);
    }

    prog.reference.assign(m, 0);
    if (reference != nullptr) {
        for (uint64_t i = 0; i < m; i++) {
            prog.reference[i] = reference[i] != 0;
        }
    } else {
        // Loss and reload markers and Pauli gates removed (Pauli gates live in the frame instead).  A loss check
        // stays: Stim's reference reads its slots as 0, the value the engine XORs with the lost bit.
        stim::Circuit stripped;
        for (const auto &inst : ops) {
            if (!is_loss_marker(inst) && !is_pauli_gate(inst.gate_type)) {
                stripped.safe_append(inst);
            }
        }
        const auto bits = stim::TableauSimulator<stim::MAX_BITWORD_WIDTH>::reference_sample_circuit(stripped);
        for (uint64_t i = 0; i < m; i++) {
            prog.reference[i] = bits[i];
        }
    }

    // Detection events are relative to Stim's reference sample, which keeps Pauli gates.  With no Pauli
    // gates and the default reference the two coincide and every constant is 0.
    prog.detector_flip.assign(detector_records.size(), 0);
    prog.observable_flip.assign(observable_records.size(), 0);
    if (reference != nullptr || has_pauli_gates) {
        const auto stim_ref = stim::TableauSimulator<stim::MAX_BITWORD_WIDTH>::reference_sample_circuit(prog.circuit);
        auto parity = [&](const std::vector<uint64_t> &records) {
            uint8_t p = 0;
            for (uint64_t r : records) {
                p ^= prog.reference[r] ^ (uint8_t)stim_ref[r];
            }
            return p;
        };
        for (size_t d = 0; d < detector_records.size(); d++) {
            prog.detector_flip[d] = parity(detector_records[d]);
        }
        for (size_t o = 0; o < observable_records.size(); o++) {
            prog.observable_flip[o] = parity(observable_records[o]);
        }
    }
    return prog;
}

}  // namespace maskframe
