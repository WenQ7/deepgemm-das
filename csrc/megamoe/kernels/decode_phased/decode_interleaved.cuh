// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT

#pragma once

#include <cstdint>

namespace deep_gemm::mega::hcu::decode_pair32 {

constexpr bool eplb_topology(int topk, int experts, int ranks) {
    return ranks == 8 && ((topk == 6 && experts == 52) || (topk == 3 && experts == 20));
}

// A fallback to 8-bit may be local to just one rank. Choose the count
// exchange protocol from shared shape and capacity, never local weights,
// batch length, or the selected tile height. The direct grid uses one
// expert per lane, including when the count is a runtime argument.
__host__ __device__ constexpr bool direct_topology(int topk, int experts, int ranks) {
    return ranks == 8 && (topk == 6 || topk == 3) && experts > 0 && experts <= 64;
}

__host__ __device__ constexpr bool direct_capacity(int capacity) {
    return capacity == 32 || capacity == 4096;
}

struct RawGrid {
    uint32_t blocks;
    uint32_t waves;
};

// The two 64-CU schedules issue the same total wave count. Top-k 6
// groups eight waves per CTA for the larger expert set.
constexpr RawGrid small_raw_grid(uint32_t topk, uint32_t cus) {
    if (cus != 64) return {3 * cus, 4};
    return topk == 6 ? RawGrid{62, 8} : RawGrid{124, 4};
}

// A packet holds 32 columns x 128 K, split into 4 raw or 3 compact
// planes. Group 256 panels by K stage, then store each plane separately.
// Every offset below counts 16-byte vectors. The packer, compact encoder
// and both GEMMs use exactly the same permutation.
template <int N, bool Compact, int StaticExperts = 0>
struct InterleavedLayout {
    static_assert(N == 4608 || N == 5120 || N == 3072 || N == 4096);
    static constexpr int panels = N / 32;
    static constexpr bool gate_up = N == 4608 || N == 3072;
    static constexpr int hidden = N == 3072 || N == 4096 ? 4096 : 5120;
    static constexpr int intermediate = hidden == 4096 ? 1536 : 2304;
    static constexpr int stages = (gate_up ? hidden : intermediate) / 128;
    static constexpr int slab = 256;
    static constexpr int planes = Compact ? 3 : 4;
    // One descriptor addresses a whole number of slabs, even for matrices
    // larger than 4 GiB. A window boundary never splits a plane or a slab.
    static constexpr int window = 64;
    static constexpr int full_width = N == 4608 && !Compact ? 512 : 256;
    static_assert(window * panels % slab == 0 && window * panels * stages % full_width == 0);
    static_assert(int64_t(window) * panels * stages * planes * 1024 <= INT32_MAX);

    // Keep the wide planes for aligned counts (including both EPLB shapes).
    // Otherwise use a power of two dividing the packet count of one expert,
    // so the last plane fits in the original storage without padding.
    __host__ __device__ static constexpr int plane_width(int experts) {
        constexpr int packets = panels * stages;
        constexpr int narrow = packets % full_width == 0 ? full_width : (packets & -packets);
        static_assert(narrow >= 16 && narrow <= full_width);
        return (StaticExperts ? StaticExperts : experts) * packets % full_width == 0 ? full_width : narrow;
    }

    __device__ static int first(int experts, int expert, int stage, int panel) {
        if constexpr (gate_up) {
            // G1 reads two gate panels and the matching up panels per group.
            constexpr int half = panels / 2;
            panel = (panel % half / 2) * 4 + (panel / half) * 2 + panel % 2;
        }
        const int col = expert * panels + panel;
        const int start = col & -slab;
        const int rest = experts * panels - start;
        // The last partial group spans multiple K stages without padding.
        const int q = start * stages + stage * (rest < slab ? rest : slab) + (col & (slab - 1));
        const int width = plane_width(experts);
        const int packet = (q & -width) * planes + (q & (width - 1));
        if constexpr (Compact) return packet * 64;
        // Stripe the two 512-byte halves across 16 raw packets.
        return (packet & -16) * 64 + (packet & 15) * 32;
    }

    __device__ static constexpr int lane_offset(int lane) {
        if constexpr (Compact) return lane;
        return (lane / 32) * (16 * 32) + lane % 32;
    }

    __device__ static constexpr int offset(int plane, int experts) {
        return plane * plane_width(experts) * 64;
    }
};

// Lossless variable storage. A packet holds 64 lanes x four fragments
// of 16 FP8 bytes. A fragment needs eight signed index bytes and one
// 4-bit table selector. Both GEMMs read the same representation.
template <int N>
struct GroupedFP8 {
    static_assert(N == 4608 || N == 5120);
    static constexpr int panels = N / 32;
    static constexpr int stages = (N == 4608 ? 5120 : 2304) / 128;
    static constexpr int slab = 512;
    static constexpr int codes_per_stage = 2 * 64;  // 16-byte vectors
    static constexpr int bytes_per_stage = 2048 + 128;
    // Each descriptor window has its own selectors after its indices.
    static constexpr int window = InterleavedLayout<N, false>::window;
    static constexpr int bytes_per_expert = panels * stages * bytes_per_stage;
    static_assert(int64_t(window) * bytes_per_expert <= INT32_MAX);
    static_assert(bytes_per_expert == N * stages * 128 / 32 * 17);
    static_assert(stages % 8 == 0 || stages % 8 == 2);

    // Magnitudes of the two source grids at successive powers of two.
    // Only an exact match can select an entry. In particular, byte 130
    // in the unshifted second grid can never match a 7-bit magnitude.
    __host__ __device__ static constexpr uint64_t table(int id) {
        const uint64_t base = (id & 1) ? 0x827e7a76726e6600ull : 0x7e7976716e696100ull;
        return base - (id / 2) * 0x0808080808080800ull;
    }

    __host__ __device__ static constexpr int width(int experts, int col) {
        const int left = experts * panels - (col & -slab);
        return left < slab ? left : slab;
    }

    // Four planes cover two K128 stages. Interleave 128-byte lines
    // from eight waves and rotate the planes by lane group. Every
    // possible tail is a multiple of eight panels. No dummy experts.
    __host__ __device__ static constexpr int stripe(int col, int lane, int plane, int count) {
        const int row = col % slab;
        const int f = (plane + lane / 16) % 4;
        const int line = (row % 8) * 8 + (lane / 8) * 64 + lane % 8;
        if (count != slab)
            return (row & -8) * 64 + line + f * count * 64;
        const int page = row / 8 % 4;
        return line + (row / 32) * 1024 + (page / 2) * 512 +
               (page % 2) * 16384 + f * 32768;
    }

    __host__ __device__ static constexpr int first(int col, int lane, int plane, int count) {
        return (col & -slab) * stages * codes_per_stage + stripe(col, lane, plane, count);
    }

    // Table selectors follow the codes. Full groups pack eight stages
    // per lane into one vector. G2 ends in two stages (one dword).
    __host__ __device__ static constexpr int selector_base(int experts) {
        return experts * panels * stages * codes_per_stage * 16;
    }

    __host__ __device__ static constexpr int selector_page(int experts) {
        return experts * panels * 64 * 16;
    }
};

constexpr int kGroupedActivationBytes = 4 * 16 * 128;
constexpr int kGroupedScratchBytes = kGroupedActivationBytes + 16 * 256 * 2;
constexpr RawGrid grouped_grid(uint32_t cus) {
    return {2 * cus, 8};
}

} // namespace deep_gemm::mega::hcu::decode_pair32
