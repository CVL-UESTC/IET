#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>
#if defined(__AVX512F__)
#include <immintrin.h>
#endif

// ID -1 occupies bit zero, so it sorts first before tail padding.
// Each thread reuses one bitmap, clearing only the populated words as it reads.
static void propagate(const int* direct, const int* ranked, int* y,
                          int rows, int n, int k, int k1, int k2, int kout, int threads) {
    if (rows <= 0 || n <= 0 || kout <= 0) return;
#if defined(__AVX512F__)
    using Word = std::uint32_t;
#else
    using Word = std::uint64_t;
#endif
    constexpr int width = sizeof(Word) * 8;
    const int nwords = n / width + 1;
    const int nblocks = (nwords + 63) / 64;
    #pragma omp parallel num_threads(threads)
    {
        std::vector<Word> words(nwords);
        std::vector<std::uint64_t> blocks(nblocks);
        std::vector<int> sorted(k + std::size_t(k1) * k2);
        auto mark = [&](int id) {
            const unsigned pos = static_cast<unsigned>(id) + 1;
            if (pos > static_cast<unsigned>(n)) return;
            const unsigned word = pos / width;
            words[word] |= Word{1} << (pos % width);
            blocks[word >> 6] |= std::uint64_t{1} << (word & 63);
        };
        #pragma omp for schedule(static)
        for (int row = 0; row < rows; ++row) {
            const std::size_t r = row;
            const int* group = ranked + (r - r % n) * k1;
            for (int j = 0; j < k; ++j) mark(direct[r * k + j]);
            for (int j = 0; j < k1; ++j) {
                const int neighbor = ranked[r * k1 + j];
                if (neighbor < 0 || neighbor >= n) continue;
                const int* next = group + std::size_t(neighbor) * k1;
                for (int t = 0; t < k2; ++t) mark(next[t]);
            }

            int used = 0;
            for (int b = 0; b < nblocks; ++b) {
                std::uint64_t active = blocks[b];
                blocks[b] = 0;
                for (; active; active &= active - 1) {
                    const int word = b * 64 + __builtin_ctzll(active);
                    Word bits = words[word];
                    words[word] = 0;
#if defined(__AVX512F__)
                    // Compress consecutive IDs directly with the bitmap as mask.
                    const auto lanes = _mm512_setr_epi32(
                        0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
                    for (int offset = 0; offset < width; offset += 16) {
                        const auto mask = static_cast<__mmask16>(bits >> offset);
                        const auto base = _mm512_set1_epi32(word * width + offset - 1);
                        _mm512_mask_compressstoreu_epi32(sorted.data() + used, mask,
                                                         _mm512_add_epi32(base, lanes));
                        used += __builtin_popcount(mask);
                    }
#else
                    do {
                        sorted[used++] = word * width + __builtin_ctzll(bits) - 1;
                        bits &= bits - 1;
                    } while (bits);
#endif
                }
            }
            int* out = y + r * kout;
            used = std::min(used, kout);
            std::copy_n(sorted.data(), used, out);
            std::fill(out + used, out + kout, -1);
        }
    }
}
