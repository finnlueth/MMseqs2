#include "Parameters.h"
#include "ProfileProfile.h"
#include "ProfileProfileSimd.h"

const char *binary_name = "test_profileprofile";
DEFAULT_PARAMETER_SINGLETON_INIT

int main() {
    ProfileProfile::Scratch scratch;
    // Opposite gaps can open consecutively from the best cell.
    auto corners = [](size_t i, size_t j) { return (i == j && i != 1) ? 20.0 : -100.0; };
    if (ProfileProfile::align(3, 3, 5, .5, scratch, corners) != 30) return 1;
    auto wide = [](size_t i, size_t j) { return (i == j * 4) ? 20.0 : -100.0; };
    if (ProfileProfile::align(5, 2, 5, .5, scratch, wide) != 34) return 2;
    if (ProfileProfile::align(0, 2, 5, .5, scratch, wide) != 0) return 3;
    auto negative = [](size_t, size_t) { return -0.125; };
    if (ProfileProfile::align(9, 12, 5, .5, scratch, negative) != 0) return 4;
    auto single = [](size_t i, size_t j) { return (i * 2 == j) ? 20.0 : -100.0; };
    if (ProfileProfile::align(2, 3, 5, .5, scratch, single) != 35) return 5;
    auto positive = [](size_t, size_t) { return 32.0; };
    if (ProfileProfile::align(2049, 2049, 5, .5, scratch, positive) != 65568) return 6;
    // Both gaps tie the diagonal in the center, at zero or above it.
    for (double first : {5.0, 10.0}) {
        auto tie = [first](size_t i, size_t j) {
            if (i + j <= 1) return first;
            if (i == 1 && j == 1) return -5.0;
            return (i == 2 && j == 2) ? 20.0 : -100.0;
        };
        if (ProfileProfile::align(3, 3, 5, .5, scratch, tie) != first - 5 + 20) return 9;
    }
#ifdef MMSEQS_PROFILE_AVX2
    // A one-hot query makes the expected-score dot select one target
    // value exactly. Cover opposite gaps, a tile boundary and zero padding.
    namespace simd = ProfileProfile::Simd;
    simd::Features query, target;
    simd::Workspace workspace;
    query.reset(67, 40, 1);
    target.reset(16, 40, 1);
    for (size_t i = 0; i < 67; ++i) {
        query.mask[i] = 1;
        query.channel[0][40 * i + (i % 4)] = 1;
    }
    for (size_t lane = 0; lane < 4; ++lane) {
        for (size_t j = 0; j <= lane; ++j) {
            target.mask[4 * j + lane] = 1;
            for (size_t a = 0; a < 4; ++a) {
                target.channel[0][16 * a + 4 * j + lane] = 2 * corners(a, j);
            }
        }
    }
    auto result = simd::align<40, 1>(query, target, {{1, 0}}, 5, .5, .125, false, workspace);
    for (size_t lane = 0; lane < 4; ++lane) {
        auto match = [&](size_t i, size_t j) { return corners(i % 4, j) + .125; };
        if (result[lane] != ProfileProfile::align(67, lane + 1, 5, .5, scratch, match)) return 7;
    }
    // Positive matches force the optimum to span both 30-row boundaries.
    // Exercise every remainder of a six-row block and reuse the workspace.
    target.reset(64 * simd::lanes, 40, 2);
    for (size_t j = 0; j < target.mask.size(); ++j) {
        target.mask[j] = 3;
        target.channel[0][j] = 2;
        target.channel[1][j] = 2 * (j % simd::lanes + 1);
    }
    for (size_t n = 29; n <= 61; ++n) {
        query.reset(n, 40, 2);
        for (size_t i = 0; i < n; ++i) {
            query.mask[i] = 3;
            query.channel[0][40 * i] = query.channel[1][40 * i] = 1;
        }
        result = simd::align<40, 2>(query, target, {{1, 1}}, 5, .5, 0, false, workspace);
        for (size_t lane = 0; lane < simd::lanes; ++lane) {
            if (result[lane] != n * (lane + 2)) return 8;
        }
    }
#endif
    return 0;
}
