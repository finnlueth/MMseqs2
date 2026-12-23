#ifndef MMSEQS_PROFILEPROFILE_H
#define MMSEQS_PROFILEPROFILE_H

#include <algorithm>
#include <cstddef>
#include <limits>
#include <string>
#include <vector>

class Parameters;

namespace ProfileProfile {

struct Channel {
    std::string suffix;
    std::string matrix;
    double weight;
};

// Each channel describes matching profiles on both sides, in the same key space
// as the respective primary database. All channels share one alignment path.
int run(const Parameters &par, const std::vector<Channel> &channels);

struct Scratch {
    std::vector<double> best;
    std::vector<double> vertical;
};

// Exact local alignment. A length-one gap costs open, and gaps may open
// from either gap state through H. Only the previous row survives.
template<class Match>
double align(size_t rows, size_t cols, double open, double extend, Scratch &scratch, Match match) {
    const double impossible = -std::numeric_limits<double>::infinity();
    scratch.best.assign(cols + 1, 0.0);
    scratch.vertical.assign(cols + 1, impossible);
    double maximum = 0;
    for (size_t i = 0; i < rows; ++i) {
        double diagonal = 0, horizontal = impossible;
        for (size_t j = 1; j <= cols; ++j) {
            double &h = scratch.best[j];
            double &v = scratch.vertical[j];
            v = std::max(h - open, v - extend);
            horizontal = std::max(scratch.best[j-1] - open, horizontal - extend);
            const double m = diagonal + match(i, j-1);
            diagonal = h;
            // Gaps first keeps this score-only maximum branchless on GCC 15.2 x86-64.
            h = std::max(std::max(v, horizontal), std::max(0.0, m));
            maximum = std::max(maximum, h);
        }
    }
    return maximum;
}

}
#endif
