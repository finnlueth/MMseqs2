#include "Parameters.h"
#include "ProfileProfile.h"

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
    return 0;
}
