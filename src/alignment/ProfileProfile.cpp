#include "ProfileProfile.h"
#include "ProfileProfileSimd.h"

#include "CommandDeclarations.h"
#include "DBReader.h"
#include "DBWriter.h"
#include "Debug.h"
#include "FileUtil.h"
#include "Util.h"
#include "Parameters.h"
#include "Sequence.h"
#include "SubstitutionMatrix.h"

#include <array>
#include <cmath>
#include <cstring>
#include <iomanip>
#include <locale>
#include <memory>
#include <numeric>
#include <sstream>
#ifdef OPENMP
#include <omp.h>
#endif

namespace ProfileProfile {
namespace {

using Reader = DBReader<DBKeyType>;
constexpr size_t states = Sequence::PROFILE_AA_SIZE;
using Scores = std::array<int8_t, states>;
using Distribution = std::array<double, states>;

enum Method { Forward, Reverse, Reciprocal, Half, Legacy, Overlap, Expected,
              NormalizedReciprocal, NormalizedExpected };

struct Profile {
    std::vector<unsigned char> consensus;
    std::vector<Scores> scores;
    std::vector<Distribution> probabilities;
    std::vector<double> logZ;
};

using Entry = std::vector<Profile>;

struct Alphabet {
    double weight;
    Distribution background;
};

bool normalized(Method method) {
    return method == NormalizedReciprocal || method == NormalizedExpected;
}

bool probabilities(Method method) {
    return method == Overlap || method == Expected || method == NormalizedExpected;
}

// Sequence::mapProfile must run with k-mer size zero. Its sorted k-mer rows
// lose alphabet order and getAlignmentProfile() loses two bits of precision.
void prepare(Profile &out, Sequence &seq, const Alphabet &alphabet, Method method) {
    const size_t length = seq.L;
    out.consensus.resize(length);
    if (method != Overlap) out.scores.resize(length);
    if (probabilities(method)) out.probabilities.resize(length);
    if (normalized(method)) out.logZ.resize(length);

    for (size_t i = 0; i < length; ++i) {
        const short *row = seq.profile_score + i * seq.profile_row_size;
        const unsigned char c = seq.numConsensusSequence[i];
        if (c > states || seq.numSequence[i] > states) {
            Debug(Debug::ERROR) << "Invalid profile symbol at key " << seq.getDbKey() << ", column " << i << "\n";
            EXIT(EXIT_FAILURE);
        }
        // An all -1 mask can still have a known consensus. Suppress both directions.
        out.consensus[i] = std::all_of(row, row + states, [](short s) { return s == -1; }) ? states : c;
        if (method != Overlap) std::copy(row, row + states, out.scores[i].begin());
        if ((!probabilities(method) && !normalized(method)) || out.consensus[i] == states) continue;

        Distribution p;
        double z = 0;
        for (size_t a = 0; a < states; ++a) {
            p[a] = alphabet.background[a] * std::exp2(row[a] / 8.0);
            z += p[a];
        }
        if (!(z > 0 && std::isfinite(z))) {
            Debug(Debug::ERROR) << "Invalid profile normalizer at key " << seq.getDbKey() << "\n";
            EXIT(EXIT_FAILURE);
        }
        if (normalized(method)) out.logZ[i] = std::log2(z);
        if (probabilities(method)) {
            for (size_t a = 0; a < states; ++a) out.probabilities[i][a] = p[a] / z;
        }
    }
}

#ifdef MMSEQS_PROFILE_AVX2
// Pack one prepared query or one lane of an initially zeroed target group.
// Missing channels and padded suffixes retain zero features and no mask bit.
void pack(const Entry &entry, const std::vector<Alphabet> &alphabets, Method method,
          Simd::Features &out, bool query, size_t lane = 0) {
    const size_t dimensions = method == Overlap ? states : 2 * states;
    const size_t step = query ? 1 : out.mask.size();
    for (size_t k = 0; k < entry.size(); ++k) {
        const Profile &p = entry[k];
        for (size_t i = 0; i < p.consensus.size(); ++i) {
            if (p.consensus[i] == states) continue;
            const size_t index = query ? i : i * Simd::lanes + lane;
            out.mask[index] |= 1 << k;
            float *dst = out.channel[k].data() + (query ? i * dimensions : index);
            for (size_t a = 0; a < states; ++a) {
                const double probability = p.probabilities[i][a];
                if (method == Overlap) {
                    dst[a * step] = probability / std::sqrt(alphabets[k].background[a]);
                } else {
                    // [score, p] dot [p, score], with scores in bits.
                    dst[(a + (query ? 0 : states)) * step] = p.scores[i][a] / 8.f;
                    dst[(a + (query ? states : 0)) * step] = probability;
                }
            }
        }
    }
}
#endif

template<Method method>
double term(const Profile &q, size_t i, const Profile &t, size_t j, const Alphabet &alphabet) {
    if (method == Overlap) {
        double sum = 0;
        for (size_t a = 0; a < states; ++a) {
            sum += q.probabilities[i][a] * t.probabilities[j][a] / alphabet.background[a];
        }
        return std::log2(sum);
    }
    double value;
    if (method == Expected || method == NormalizedExpected) {
        double sum = 0;
        for (size_t a = 0; a < states; ++a) {
            sum += q.scores[i][a] * t.probabilities[j][a] + t.scores[j][a] * q.probabilities[i][a];
        }
        value = sum / 16.0;
    } else {
        int x = q.scores[i][t.consensus[j]], y = t.scores[j][q.consensus[i]];
        if (method == Forward) return x / 8.0;
        if (method == Reverse) return y / 8.0;
        // Truncate each signed input toward zero before the historical ceiling.
        if (method == Half || method == Legacy) {
            int sum = x / 4 + y / 4;
            return method == Half ? sum / 4.0 : std::ceil(sum / 2.0) / 2.0;
        }
        value = (x + y) / 16.0;
    }
    if (normalized(method)) value -= (q.logZ[i] + t.logZ[j]) / 2;
    return value;
}

template<Method method>
double score(const Entry &q, const Entry &t, const std::vector<Alphabet> &alphabets,
             const Parameters &par, Scratch &scratch) {
    return align(q[0].consensus.size(), t[0].consensus.size(), par.profileGapOpen,
                 par.profileGapExtend, scratch, [&](size_t i, size_t j) {
        double sum = 0;
        bool active = false;
        for (size_t k = 0; k < alphabets.size(); ++k) {
            if (q[k].consensus[i] == states || t[k].consensus[j] == states) continue;
            active = true;
            sum += alphabets[k].weight * term<method>(q[k], i, t[k], j, alphabets[k]);
        }
        return active ? sum + par.profileOffset : 0.0;
    });
}

struct Scorer {
    const char *name;
    Method method;
    decltype(&score<Forward>) compute;
};

const Scorer methods[] = {
    {"reciprocal", Reciprocal, score<Reciprocal>},
    {"overlap", Overlap, score<Overlap>},
    {"expected", Expected, score<Expected>},
    {"forward", Forward, score<Forward>},
    {"reverse", Reverse, score<Reverse>},
    {"half", Half, score<Half>},
    {"legacy", Legacy, score<Legacy>},
    {"normalized-reciprocal", NormalizedReciprocal, score<NormalizedReciprocal>},
    {"normalized-expected", NormalizedExpected, score<NormalizedExpected>}
};

void require(bool ok, const std::string &message) {
    if (!ok) {
        Debug(Debug::ERROR) << message << "\n";
        EXIT(EXIT_FAILURE);
    }
}

// The compressed index stores decoded sizes. The on-disk frame starts with
// its encoded size and ends with either a zero or a raw-payload marker.
bool fits(Reader &db, size_t id, size_t available) {
    if (!db.isCompressed()) return db.getEntryLen(id) <= available;
    unsigned int bytes;
    if (available <= sizeof(bytes)) return false;
    const char *data = db.getDataUncompressed(id);
    std::memcpy(&bytes, data, sizeof(bytes));
    if (bytes >= available - sizeof(bytes)) return false;
    unsigned char marker = data[sizeof(bytes) + bytes];
    return marker == 0 || marker == 0xff;
}

struct Database {
    std::vector<std::unique_ptr<Reader>> readers;
    size_t columns = 0;

    Database(const std::string &prefix, const Parameters &par, const std::vector<Channel> &channels) {
        int mode = Reader::USE_INDEX | Reader::USE_DATA;
        if (par.preloadMode == Parameters::PRELOAD_MODE_FREAD) mode |= Reader::USE_FREAD;
        for (const auto &channel : channels) {
            if (!channel.weight) continue;
            std::string path = prefix + channel.suffix;
            readers.emplace_back(new Reader(path.c_str(), (path + ".index").c_str(), par.threads, mode));
            Reader &db = *readers.back();
            db.open(Reader::SORT_BY_ID);
            int type = db.getDbtype();
            require(Parameters::isEqualDbtype(type, Parameters::DBTYPE_HMM_PROFILE) &&
                    !(Reader::getExtendedDbtype(type) & (Parameters::DBTYPE_EXTENDED_GPU | Parameters::DBTYPE_EXTENDED_AUX_SEQ)),
                    "Expected a native profile database: " + path);
            require(db.getSize() && db.getSize() == size(), "Empty or mismatched profile database: " + path);
            std::vector<size_t> ends;
            size_t end = 0;
            for (size_t f = 0; f < db.getDataFileCnt(); ++f) {
                end += db.getDataSizeForFile(f);
                ends.push_back(end);
            }
            for (size_t i = 0; i < size(); ++i) {
                size_t bytes = db.getEntryLen(i);
                size_t offset = db.getOffset(i);
                auto limit = std::upper_bound(ends.begin(), ends.end(), offset);
                if (bytes <= 1 || (bytes - 1) % Sequence::PROFILE_READIN_SIZE ||
                    limit == ends.end() || !fits(db, i, *limit - offset) ||
                    (i && db.getDbKey(i-1) >= db.getDbKey(i)) || db.getDbKey(i) != key(i) ||
                    bytes != readers.front()->getEntryLen(i)) {
                    Debug(Debug::ERROR) << "Invalid or mismatched profile record in " << path << " at key " << db.getDbKey(i) << "\n";
                    EXIT(EXIT_FAILURE);
                }
                columns += db.getSeqLen(i);
            }
            if (par.preloadMode == Parameters::PRELOAD_MODE_MMAP_TOUCH) db.readMmapedDataInMemory();
        }
        // Even a secondary-only run must preserve the primary DB's identity.
        if (!channels.front().weight) {
            Reader primary(prefix.c_str(), (prefix + ".index").c_str(), par.threads, Reader::USE_INDEX);
            primary.open(Reader::SORT_BY_ID);
            require(primary.getSize() == size(), "Mismatched primary profile count");
            for (size_t i = 0; i < size(); ++i) {
                require(primary.getDbKey(i) == key(i) && primary.getEntryLen(i) == readers.front()->getEntryLen(i),
                        "Mismatched primary profile key or length");
            }
            primary.close();
        }
    }

    ~Database() {
        for (auto &reader : readers) reader->close();
    }

    size_t size() const { return readers.front()->getSize(); }
    DBKeyType key(size_t i) const { return readers.front()->getDbKey(i); }

    void read(Entry &entry, size_t i, int thread, Sequence &seq,
              const std::vector<Alphabet> &alphabets, Method method) const {
        entry.resize(readers.size());
        for (size_t k = 0; k < readers.size(); ++k) {
            Reader &db = *readers[k];
            const char *data = db.isCompressed() ? db.getDataCompressed(i, thread, db.getEntryLen(i))
                                                 : db.getData(i, thread);
            require(data[db.getEntryLen(i)-1] == '\0', "Missing profile terminator");
            seq.mapSequence(i, key(i), data, db.getSeqLen(i));
            prepare(entry[k], seq, alphabets[k], method);
        }
    }
};

#ifdef MMSEQS_PROFILE_AVX2
struct BatchWorker {
    Simd::Features query, target;
    Simd::Workspace workspace;
    std::vector<double> results;
};

// Exhaustive scoring reuses the same four-target groups for every query.
// Sort only the indirection array. Results are scattered back to DB order.
struct Batches {
    const Database &db;
    const std::vector<Alphabet> &alphabets;
    Method method;
    size_t dimensions;
    std::array<double, 2> weights = {};
    std::vector<size_t> order;
    std::vector<Simd::Features> cached;
    decltype(&Simd::align<20, 1>) kernel;

    Batches(const Database &target, const std::vector<Alphabet> &channels, Method m, bool allowCache)
        : db(target), alphabets(channels), method(m), dimensions(m == Overlap ? states : 2 * states),
          order(db.size()) {
        static_assert(states == 20, "Unexpected profile alphabet size");
        for (size_t k = 0; k < alphabets.size(); ++k) weights[k] = alphabets[k].weight;
        kernel = method == Overlap
            ? (alphabets.size() == 1 ? Simd::align<20, 1> : Simd::align<20, 2>)
            : (alphabets.size() == 1 ? Simd::align<40, 1> : Simd::align<40, 2>);
        std::iota(order.begin(), order.end(), size_t(0));
        std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) {
            return db.readers.front()->getSeqLen(a) < db.readers.front()->getSeqLen(b);
        });
        if (allowCache) {
            size_t bytes = 0;
            for (size_t j = 0; j < order.size(); j += Simd::lanes) {
                bytes += sizeof(Simd::Features) + stride(j) *
                         (sizeof(int32_t) + dimensions * alphabets.size() * sizeof(float));
            }
            if (bytes < Util::getTotalSystemMemory() / 4) {
                cached.resize((order.size() + Simd::lanes - 1) / Simd::lanes);
            }
        }
    }

    size_t stride(size_t start) const {
        const size_t last = std::min(start + Simd::lanes, order.size()) - 1;
        const size_t length = db.readers.front()->getSeqLen(order[last]);
        return (length * Simd::lanes + 15) / 16 * 16;
    }

    void prepareGroup(Simd::Features &group, size_t start, Entry &tmp, int thread, Sequence &seq) const {
        group.reset(stride(start), dimensions, alphabets.size());
        for (size_t l = 0; l < Simd::lanes && start + l < order.size(); ++l) {
            db.read(tmp, order[start + l], thread, seq, alphabets, method);
            pack(tmp, alphabets, method, group, false, l);
        }
    }

    void compute(BatchWorker &w, const Entry &q, Entry &tmp, int thread,
                 Sequence &seq, const Parameters &par) const {
        w.query.reset(q.front().consensus.size(), dimensions, alphabets.size());
        pack(q, alphabets, method, w.query, true);
        w.results.resize(order.size());
        const bool vectorLog = par.profileBackend == "avx2-vlog";
        for (size_t j = 0; j < order.size(); j += Simd::lanes) {
            if (cached.empty()) prepareGroup(w.target, j, tmp, thread, seq);
            const auto &group = cached.empty() ? w.target : cached[j / Simd::lanes];
            const auto raw = kernel(w.query, group, weights, par.profileGapOpen, par.profileGapExtend,
                                    par.profileOffset, vectorLog, w.workspace);
            for (size_t l = 0; l < Simd::lanes && j + l < order.size(); ++l) {
                w.results[order[j + l]] = raw[l];
            }
        }
    }
};
#endif

} // namespace

int run(const Parameters &par, const std::vector<Channel> &channels) {
    const auto scorer = std::find_if(std::begin(methods), std::end(methods),
                                     [&](const Scorer &s) { return par.profileScore == s.name; });
    require(scorer != std::end(methods), "Specify a valid --profile-score method");
    const bool batched = par.profileBackend != "reference";
    if (batched) {
        const bool vectorLog = par.profileBackend == "avx2-vlog";
        require(vectorLog || par.profileBackend == "avx2", "Unknown --profile-backend: " + par.profileBackend);
        require(scorer->method == Overlap || (!vectorLog && scorer->method == Expected),
                "avx2 supports overlap and expected, avx2-vlog supports overlap only");
#ifndef MMSEQS_PROFILE_AVX2
        require(false, "Requested profile backend requires a build targeting AVX2 and FMA");
#elif !defined(MMSEQS_PROFILE_MVEC)
        require(!vectorLog, "avx2-vlog requires a build with libmvec vector log2 support");
#endif
    }
    require(std::isfinite(par.profileGapOpen) && par.profileGapOpen >= par.profileGapExtend &&
            par.profileGapExtend > 0 && std::isfinite(par.profileOffset), "Require finite offset and gap open >= extension > 0");
    require(!FileUtil::fileExists(par.db3.c_str()) && !FileUtil::fileExists(par.db3Index.c_str()) &&
            !FileUtil::fileExists((par.db3 + ".dbtype").c_str()), "Score database already exists");

    for (int i = 0; i < par.threads; ++i) {
        const std::string suffix = "." + std::to_string(i);
        require(!FileUtil::fileExists((par.db3 + suffix).c_str()) &&
                !FileUtil::fileExists((par.db3Index + suffix).c_str()), "Score database shard already exists");
    }

    std::vector<Alphabet> alphabets;
    std::unique_ptr<SubstitutionMatrix> matrix;
    for (const auto &channel : channels) {
        require(std::isfinite(channel.weight) && channel.weight >= 0, "Invalid profile channel weight");
        if (!channel.weight) continue;
        const auto &matrices = par.substitutionMatrices;
        auto m = std::find_if(matrices.begin(), matrices.end(), [&](const Parameters::PredefinedSubstitutionMatrix &x) {
            return channel.matrix == x.name;
        });
        require(m != matrices.end(), "Unknown background matrix: " + channel.matrix);
        std::string serialized = channel.matrix + ":" + std::string(reinterpret_cast<const char *>(m->subMatData), m->subMatDataLen);
        matrix.reset(new SubstitutionMatrix(serialized.c_str(), 2.0, 0.0));
        require(matrix->alphabetSize == states + 1 && std::string(matrix->num2aa, states + 1) == "ACDEFGHIKLMNPQRSTVWYX",
                "Unexpected profile alphabet: " + channel.matrix);
        Alphabet alphabet;
        alphabet.weight = channel.weight;
        double total = 0;
        for (size_t a = 0; a < states; ++a) {
            double b = matrix->pBack[a];
            require(b > 0 && std::isfinite(b), "Invalid background probability");
            total += b;
        }
        for (size_t a = 0; a < states; ++a) alphabet.background[a] = matrix->pBack[a] / total;
        alphabets.push_back(alphabet);
    }
    require(!alphabets.empty(), "At least one profile channel weight must be positive");
    Database query(par.db1, par, channels), target(par.db2, par, channels);
    const size_t maxLen = std::max(query.readers.front()->getMaxSeqLen(), target.readers.front()->getMaxSeqLen());
    // Explicit mmap mode decodes only the current target or group per worker.
    const bool allowCache = par.preloadMode != Parameters::PRELOAD_MODE_MMAP;
#ifdef MMSEQS_PROFILE_AVX2
    std::unique_ptr<Batches> batches;
    if (batched) {
        require(alphabets.size() <= 2, "AVX2 supports at most two active channels");
        batches.reset(new Batches(target, alphabets, scorer->method, allowCache));
    }
#endif
    size_t bytes = target.columns * (1 + sizeof(Scores) + sizeof(double) +
                   (probabilities(scorer->method) ? sizeof(Distribution) : 0)) +
                   target.size() * (sizeof(Entry) + alphabets.size() * sizeof(Profile));
    const bool cache = !batched && allowCache && bytes < Util::getTotalSystemMemory() / 4;
    std::vector<Entry> targets(cache ? target.size() : 0);
    DBWriter writer(par.db3.c_str(), par.db3Index.c_str(), par.threads, 0, Parameters::DBTYPE_GENERIC_DB);
    writer.open();
#pragma omp parallel
    {
        int thread = 0;
#ifdef OPENMP
        thread = omp_get_thread_num();
#endif
        // mapProfile only needs the alphabet layout, identical across channels.
        Sequence seq(maxLen + 1, Parameters::DBTYPE_HMM_PROFILE, matrix.get(), 0, false, false, false);
        Scratch scratch;
        Entry q, t;
#ifdef MMSEQS_PROFILE_AVX2
        BatchWorker worker;
        if (batched) {
#pragma omp for
            for (size_t b = 0; b < batches->cached.size(); ++b) {
                batches->prepareGroup(batches->cached[b], b * Simd::lanes, t, thread, seq);
            }
        }
#endif
#pragma omp for
        for (size_t i = 0; i < targets.size(); ++i) {
            target.read(targets[i], i, thread, seq, alphabets, scorer->method);
        }
#pragma omp for schedule(dynamic, 1)
        for (size_t i = 0; i < query.size(); ++i) {
            query.read(q, i, thread, seq, alphabets, scorer->method);
            const double *precomputed = nullptr;
#ifdef MMSEQS_PROFILE_AVX2
            if (batched) {
                batches->compute(worker, q, t, thread, seq, par);
                precomputed = worker.results.data();
            }
#endif
            std::ostringstream rows;
            rows.imbue(std::locale::classic());
            rows << std::setprecision(std::numeric_limits<double>::max_digits10);
            for (size_t j = 0; j < target.size(); ++j) {
                double raw;
                if (precomputed) {
                    raw = precomputed[j];
                } else {
                    if (!cache) target.read(t, j, thread, seq, alphabets, scorer->method);
                    raw = scorer->compute(q, cache ? targets[j] : t, alphabets, par, scratch);
                }
                require(std::isfinite(raw), "Non-finite profile score");
                rows << target.key(j) << '\t' << raw << '\n';
            }
            const std::string data = rows.str();
            writer.writeData(data.data(), data.size(), query.key(i), thread);
        }
    }
    writer.close(true);
    return EXIT_SUCCESS;
}

} // namespace ProfileProfile

int profileprofilescore(int argc, const char **argv, const Command &command) {
    Parameters &par = Parameters::getInstance();
    par.parseParameters(argc, argv, command, true, 0, 0);
    return ProfileProfile::run(par, {{"", "blosum62.out", 1.0}});
}
