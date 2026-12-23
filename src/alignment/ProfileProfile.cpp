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
#include <fstream>
#include <iomanip>
#include <iterator>
#include <locale>
#include <memory>
#include <numeric>
#include <sstream>
#include <unordered_map>
#include <unordered_set>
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

[[noreturn]] void fail(const std::string &message) {
    Debug(Debug::ERROR) << message << "\n";
    EXIT(EXIT_FAILURE);
}

void require(bool ok, const std::string &message) {
    if (!ok) fail(message);
}

std::vector<size_t> fileEnds(Reader &db) {
    std::vector<size_t> ends;
    size_t end = 0;
    for (size_t f = 0; f < db.getDataFileCnt(); ++f) {
        end += db.getDataSizeForFile(f);
        ends.push_back(end);
    }
    return ends;
}

// The compressed index stores decoded sizes. The on-disk frame starts with
// its encoded size and ends with either a zero or a raw-payload marker.
bool fits(Reader &db, size_t id, const std::vector<size_t> &ends) {
    const size_t offset = db.getOffset(id);
    auto limit = std::upper_bound(ends.begin(), ends.end(), offset);
    if (limit == ends.end()) return false;
    const size_t available = *limit - offset;
    if (!db.isCompressed()) return db.getEntryLen(id) <= available;
    unsigned int bytes;
    if (available <= sizeof(bytes)) return false;
    const char *data = db.getDataUncompressed(id);
    std::memcpy(&bytes, data, sizeof(bytes));
    if (bytes >= available - sizeof(bytes)) return false;
    unsigned char marker = data[sizeof(bytes) + bytes];
    return marker == 0 || marker == 0xff;
}

const char *record(Reader &db, size_t id, int thread) {
    const size_t length = db.getEntryLen(id);
    const char *data = db.isCompressed() ? db.getDataCompressed(id, thread, length)
                                         : db.getDataUncompressed(id);
    require(length && data[length - 1] == '\0', "Missing database record terminator");
    return data;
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
            const auto ends = fileEnds(db);
            for (size_t i = 0; i < size(); ++i) {
                size_t bytes = db.getEntryLen(i);
                if (bytes <= 1 || (bytes - 1) % Sequence::PROFILE_READIN_SIZE ||
                    !fits(db, i, ends) ||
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
            const char *data = record(db, i, thread);
            seq.mapSequence(i, key(i), data, db.getSeqLen(i));
            prepare(entry[k], seq, alphabets[k], method);
        }
    }
};

// A prefilter has no information about the target key space. Never infer
// identity from numeric overlap, or from an accession or lookup source field.
struct Candidates {
    Reader pref;
    Reader &target;
    std::unordered_map<DBKeyType, size_t> mapping;

    static bool number(const char *&p, const char *end, DBKeyType &value) {
        const char *start = p;
        value = 0;
        while (p != end && *p >= '0' && *p <= '9') {
            const unsigned int digit = *p++ - '0';
            if (value > (std::numeric_limits<DBKeyType>::max() - digit) / 10) return false;
            value = value * 10 + digit;
        }
        return p != start;
    }

    static bool keyPair(const std::string &line, DBKeyType &first, DBKeyType &second) {
        const char *p = line.data(), *end = p + line.size();
        return number(p, end, first) && p != end && *p++ == '\t' && number(p, end, second) && p == end;
    }

    // Native prefilter rows also contain a signed score and diagonal.
    static bool skipInteger(const char *&p, const char *end, char delimiter) {
        if (p != end && *p == '-') ++p;
        DBKeyType unused;
        return number(p, end, unused) && p != end && *p++ == delimiter;
    }

    Candidates(const Parameters &par, const Database &queries, const Database &targets)
        : pref(par.profileCandidates.c_str(), (par.profileCandidates + ".index").c_str(), par.threads,
               Reader::USE_DATA | Reader::USE_INDEX), target(*targets.readers.front()) {
        pref.open(Reader::SORT_BY_ID);
        require(Parameters::isEqualDbtype(pref.getDbtype(), Parameters::DBTYPE_PREFILTER_RES),
                "Expected a prefilter result DB for --profile-candidates");
        const auto ends = fileEnds(pref);
        for (size_t i = 0; i < pref.getSize(); ++i) {
            if ((i && pref.getDbKey(i - 1) >= pref.getDbKey(i)) || !pref.getEntryLen(i) || !fits(pref, i, ends)) {
                fail("Invalid or duplicate prefilter record at key " + std::to_string(pref.getDbKey(i)));
            }
        }
        for (size_t i = 0; i < queries.size(); ++i) {
            if (pref.getId(queries.key(i)) == DB_ENTRY_NOT_FOUND) {
                fail("Missing prefilter query key " + std::to_string(queries.key(i)));
            }
        }
        if (par.profileTargetMap == "native") return;
        std::ifstream input(par.profileTargetMap);
        require(input.is_open(), "Cannot open profile target map " + par.profileTargetMap);
        mapping.reserve(targets.size());
        std::vector<bool> seen(targets.size());
        std::string line;
        while (std::getline(input, line)) {
            DBKeyType from, to;
            if (!keyPair(line, from, to)) {
                fail("Expected two tab-separated keys at target map line " + std::to_string(mapping.size() + 1));
            }
            const size_t id = target.getId(to);
            if (id == DB_ENTRY_NOT_FOUND || seen[id] || !mapping.emplace(from, id).second) {
                fail("Unknown or duplicate key at target map line " + line);
            }
            seen[id] = true;
        }
        require(input.eof() && !input.bad() && mapping.size() == targets.size(),
                "Target map must cover the complete target profile DB exactly once");
    }

    ~Candidates() { pref.close(); }

    void read(DBKeyType key, int thread, std::vector<size_t> &ids) {
        const size_t row = pref.getId(key);
        const char *p = record(pref, row, thread);
        const char *end = p + pref.getEntryLen(row) - 1;
        ids.clear();
        while (p != end) {
            DBKeyType hit;
            if (!number(p, end, hit) || p == end || *p++ != '\t' ||
                !skipInteger(p, end, '\t') || !skipInteger(p, end, '\n')) {
                fail("Malformed prefilter row for query " + std::to_string(key));
            }
            size_t id;
            if (mapping.empty()) {
                id = target.getId(hit);
            } else {
                const auto it = mapping.find(hit);
                id = it == mapping.end() ? DB_ENTRY_NOT_FOUND : it->second;
            }
            if (id == DB_ENTRY_NOT_FOUND) {
                fail("Unknown prefilter target " + std::to_string(hit) + " for query " + std::to_string(key));
            }
            ids.push_back(id);
        }
        std::sort(ids.begin(), ids.end());
        if (std::adjacent_find(ids.begin(), ids.end()) != ids.end()) {
            fail("Duplicate prefilter target for query " + std::to_string(key));
        }
    }
};

// The panel is always in native key space. The producer excludes self by
// full identity, since query and target databases can use unrelated keys.
using Panel = std::vector<size_t>;
constexpr size_t panelSize = 512;

std::vector<Panel> readPanels(const Parameters &par, const Database &query, const Database &target) {
    std::ifstream input(par.profileReferences);
    require(input.is_open(), "Cannot open profile references " + par.profileReferences);
    const bool sameDB = FileUtil::getRealPathFromSymLink(par.db1Index) ==
                        FileUtil::getRealPathFromSymLink(par.db2Index);
    std::vector<Panel> panels(query.size());
    std::string line;
    size_t n = 0;
    while (std::getline(input, line)) {
        ++n;
        DBKeyType q, t;
        if (!Candidates::keyPair(line, q, t)) {
            fail("Expected two tab-separated keys at reference line " + std::to_string(n));
        }
        const size_t i = query.readers.front()->getId(q), j = target.readers.front()->getId(t);
        if (i == DB_ENTRY_NOT_FOUND || j == DB_ENTRY_NOT_FOUND || (sameDB && q == t)) {
            fail("Unknown profile key or self reference at line " + std::to_string(n));
        }
        if (panels[i].size() == panelSize) fail("More than 512 references for query " + std::to_string(q));
        panels[i].push_back(j);
    }
    require(input.eof() && !input.bad(), "Cannot read profile references");
    for (size_t i = 0; i < panels.size(); ++i) {
        Panel &p = panels[i];
        std::sort(p.begin(), p.end());
        if (p.size() != panelSize || std::adjacent_find(p.begin(), p.end()) != p.end()) {
            fail("Expected 512 distinct reference targets for query " + std::to_string(query.key(i)));
        }
    }
    return panels;
}

struct Background {
    double median, spread;

    Background(DBKeyType key, const Panel &panel, const std::vector<size_t> &merged, const double *scores) {
        std::array<double, panelSize> sample;
        for (size_t i = 0; i < panel.size(); ++i) {
            // Exhaustive scores are already indexed by target ID.
            const size_t slot = merged.empty() ? panel[i] :
                std::lower_bound(merged.begin(), merged.end(), panel[i]) - merged.begin();
            sample[i] = scores[slot];
            if (!std::isfinite(sample[i])) fail("Non-finite reference score for query " + std::to_string(key));
        }
        std::sort(sample.begin(), sample.end());
        // Linear quantiles, interpolated from the nearer endpoint as in NumPy.
        auto quantile = [&](double p) {
            const double x = (panelSize - 1) * p;
            const size_t i = static_cast<size_t>(x);
            const double t = x - i;
            // Round the product separately even in FMA-enabled builds.
            volatile double delta = (sample[i + 1] - sample[i]) * (t < .5 ? t : 1 - t);
            return t < .5 ? sample[i] + delta : sample[i + 1] - delta;
        };
        median = quantile(.5);
        spread = quantile(.9) - median;
        if (!(spread > 0)) fail("Zero reference spread for query " + std::to_string(key));
    }
};

// Both DB writers create temporary per-thread files before merging.
void checkOutputs(const Parameters &par, bool scale) {
    std::unordered_set<std::string> paths;
    auto check = [&](const std::string &prefix) {
        const auto dir = FileUtil::dirName(prefix);
        const auto base = FileUtil::getRealPathFromSymLink(dir.empty() ? "/" : dir) + "/" + FileUtil::baseName(prefix);
        auto fresh = [&](const std::string &path) {
            require(paths.insert(path).second, "Overlapping score databases: " + path);
            require(!FileUtil::fileExists(path.c_str()), "Score database already exists: " + path);
        };
        fresh(base);
        fresh(base + ".index");
        fresh(base + ".dbtype");
        for (int i = 0; i < par.threads; ++i) {
            fresh(base + "." + std::to_string(i));
            fresh(base + ".index." + std::to_string(i));
        }
    };
    check(par.db3);
    if (scale) check(par.profileNormalizedOut);
}

// Positions in the output row are always in native key order. A null
// index selects the complete target database without allocating a list.
struct TargetList {
    size_t size;
    const size_t *ids;
    size_t operator[](size_t i) const { return ids ? ids[i] : i; }
};

#ifdef MMSEQS_PROFILE_AVX2
struct BatchWorker {
    Simd::Features query, target;
    Simd::Workspace workspace;
    std::vector<double> results;
    std::vector<size_t> order;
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
    std::vector<Simd::Features> cachedGroups, overlapTargets;
    decltype(&Simd::align<20, 1>) kernel;

    Batches(const Database &target, const std::vector<Alphabet> &channels, Method m, bool allowCache, bool filtered)
        : db(target), alphabets(channels), method(m), dimensions(m == Overlap ? states : 2 * states) {
        static_assert(states == 20, "Unexpected profile alphabet size");
        for (size_t k = 0; k < alphabets.size(); ++k) weights[k] = alphabets[k].weight;
        kernel = method == Overlap
            ? (alphabets.size() == 1 ? Simd::align<20, 1> : Simd::align<20, 2>)
            : (alphabets.size() == 1 ? Simd::align<40, 1> : Simd::align<40, 2>);
        const size_t bytesPerPosition = sizeof(int32_t) + dimensions * alphabets.size() * sizeof(float);
        if (filtered) {
            // Each list forms different groups. Overlap has identical query and
            // target features, so cache each target once in position-major order.
            if (allowCache && method == Overlap) {
                // Database::columns counts every active channel. Masks are shared.
                const size_t positions = db.columns / alphabets.size();
                const size_t budget = Util::getTotalSystemMemory() / 4;
                if (budget && db.size() <= (budget - 1) / sizeof(Simd::Features) &&
                    positions <= (budget - 1 - db.size() * sizeof(Simd::Features)) / bytesPerPosition) {
                    overlapTargets.resize(db.size());
                }
            }
            return;
        }
        const TargetList all{db.size(), nullptr};
        sortByLength(all, order);
        if (allowCache) {
            size_t bytes = 0;
            for (size_t j = 0; j < order.size(); j += Simd::lanes) {
                bytes += sizeof(Simd::Features) + stride(all, order, j) * bytesPerPosition;
            }
            if (bytes < Util::getTotalSystemMemory() / 4) {
                cachedGroups.resize((order.size() + Simd::lanes - 1) / Simd::lanes);
            }
        }
    }

    void sortByLength(TargetList list, std::vector<size_t> &slots) const {
        slots.resize(list.size);
        std::iota(slots.begin(), slots.end(), size_t(0));
        std::stable_sort(slots.begin(), slots.end(), [&](size_t a, size_t b) {
            return db.readers.front()->getSeqLen(list[a]) < db.readers.front()->getSeqLen(list[b]);
        });
    }

    size_t stride(TargetList list, const std::vector<size_t> &slots, size_t start) const {
        const size_t last = std::min(start + Simd::lanes, slots.size()) - 1;
        const size_t length = db.readers.front()->getSeqLen(list[slots[last]]);
        return (length * Simd::lanes + 15) / 16 * 16;
    }

    void packSingle(Simd::Features &out, const Entry &entry) const {
        out.reset(entry.front().consensus.size(), dimensions, alphabets.size());
        pack(entry, alphabets, method, out, true);
    }

    void interleave(const Simd::Features &src, Simd::Features &group, size_t lane) const {
        for (size_t i = 0; i < src.mask.size(); ++i)
            group.mask[i * Simd::lanes + lane] = src.mask[i];
        for (size_t k = 0; k < alphabets.size(); ++k) {
            for (size_t i = 0; i < src.mask.size(); ++i) {
                if (!(src.mask[i] & (1 << k))) continue;
                const float *row = src.channel[k].data() + i * states;
                float *dst = group.channel[k].data() + i * Simd::lanes + lane;
                for (size_t a = 0; a < states; ++a) dst[a * group.mask.size()] = row[a];
            }
        }
    }

    void prepareGroup(Simd::Features &group, size_t start, Entry &tmp, int thread, Sequence &seq,
                      TargetList list, const std::vector<size_t> &slots, const std::vector<Entry> &targets) const {
        group.reset(stride(list, slots, start), dimensions, alphabets.size());
        for (size_t l = 0; l < Simd::lanes && start + l < slots.size(); ++l) {
            const size_t id = list[slots[start + l]];
            if (!overlapTargets.empty()) {
                interleave(overlapTargets[id], group, l);
                continue;
            }
            if (targets.empty()) db.read(tmp, id, thread, seq, alphabets, method);
            pack(targets.empty() ? tmp : targets[id], alphabets, method, group, false, l);
        }
    }

    void compute(BatchWorker &w, const Entry &q, Entry &tmp, int thread,
                 Sequence &seq, const Parameters &par, TargetList list, const std::vector<Entry> &targets) const {
        if (list.ids) sortByLength(list, w.order);
        const auto &slots = list.ids ? w.order : order;
        packSingle(w.query, q);
        w.results.resize(slots.size());
        const bool vectorLog = par.profileBackend == "avx2-vlog";
        for (size_t j = 0; j < slots.size(); j += Simd::lanes) {
            if (cachedGroups.empty()) prepareGroup(w.target, j, tmp, thread, seq, list, slots, targets);
            const auto &group = cachedGroups.empty() ? w.target : cachedGroups[j / Simd::lanes];
            const auto raw = kernel(w.query, group, weights, par.profileGapOpen, par.profileGapExtend,
                                    par.profileOffset, vectorLog, w.workspace);
            for (size_t l = 0; l < Simd::lanes && j + l < slots.size(); ++l) {
                w.results[slots[j + l]] = raw[l];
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
    const bool filtered = par.PARAM_PROFILE_CANDIDATES.wasSet;
    require(filtered == par.PARAM_PROFILE_TARGET_MAP.wasSet &&
            (!filtered || (!par.profileCandidates.empty() && !par.profileTargetMap.empty())),
            "Specify --profile-candidates PREF and --profile-target-map native|FILE together");
    const bool batched = par.profileBackend != "reference";
    if (batched) {
        const bool vectorLog = par.profileBackend == "avx2-vlog";
        require(vectorLog || par.profileBackend == "avx2", "Unknown --profile-backend: " + par.profileBackend);
        require(scorer->method == Overlap || (!vectorLog && scorer->method == Expected),
                "avx2 supports overlap and expected, avx2-vlog supports overlap only");
#ifndef MMSEQS_PROFILE_AVX2
        fail("Requested profile backend requires a build targeting AVX2 and FMA");
#elif !defined(MMSEQS_PROFILE_MVEC)
        require(!vectorLog, "avx2-vlog requires a build with libmvec vector log2 support");
#endif
    }
    require(std::isfinite(par.profileGapOpen) && par.profileGapOpen >= par.profileGapExtend &&
            par.profileGapExtend > 0 && std::isfinite(par.profileOffset), "Require finite offset and gap open >= extension > 0");
    const bool scale = par.PARAM_PROFILE_REFERENCES.wasSet;
    require(scale == par.PARAM_PROFILE_NORMALIZED_OUT.wasSet &&
            (!scale || (!par.profileReferences.empty() && !par.profileNormalizedOut.empty())),
            "Specify --profile-references FILE and --profile-normalized-out DB together");
    require(!scale || scorer->method == Expected, "Reference panels require --profile-score expected");
    checkOutputs(par, scale);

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
    const auto panels = scale ? readPanels(par, query, target) : std::vector<Panel>();
    std::unique_ptr<Candidates> candidates;
    if (filtered) candidates.reset(new Candidates(par, query, target));
    const size_t maxLen = std::max(query.readers.front()->getMaxSeqLen(), target.readers.front()->getMaxSeqLen());
    // Explicit mmap mode decodes only the current target or group per worker.
    const bool allowCache = par.preloadMode != Parameters::PRELOAD_MODE_MMAP;
#ifdef MMSEQS_PROFILE_AVX2
    std::unique_ptr<Batches> batches;
    if (batched) {
        require(alphabets.size() <= 2, "AVX2 supports at most two active channels");
        batches.reset(new Batches(target, alphabets, scorer->method, allowCache, filtered));
    }
#endif
    size_t bytes = target.columns * (1 + sizeof(Scores) + sizeof(double) +
                   (probabilities(scorer->method) ? sizeof(Distribution) : 0)) +
                   target.size() * (sizeof(Entry) + alphabets.size() * sizeof(Profile));
    // Only scalar scoring and filtered SIMD expected scoring retain full entries.
    const bool cache = (!batched || (filtered && scorer->method == Expected)) &&
                       allowCache && bytes < Util::getTotalSystemMemory() / 4;
    std::vector<Entry> targets(cache ? target.size() : 0);
    DBWriter writer(par.db3.c_str(), par.db3Index.c_str(), par.threads, 0, Parameters::DBTYPE_GENERIC_DB);
    std::unique_ptr<DBWriter> scaled;
    if (scale) {
        scaled.reset(new DBWriter(par.profileNormalizedOut.c_str(), (par.profileNormalizedOut + ".index").c_str(),
                                  par.threads, 0, Parameters::DBTYPE_GENERIC_DB));
        scaled->open();
    }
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
        std::vector<size_t> selected, merged;
        std::vector<double> scalar;
        const TargetList all{target.size(), nullptr};
#ifdef MMSEQS_PROFILE_AVX2
        BatchWorker worker;
        if (batched && !batches->overlapTargets.empty()) {
#pragma omp for
            for (size_t i = 0; i < batches->overlapTargets.size(); ++i) {
                target.read(t, i, thread, seq, alphabets, scorer->method);
                batches->packSingle(batches->overlapTargets[i], t);
            }
        } else if (batched) {
#pragma omp for
            for (size_t b = 0; b < batches->cachedGroups.size(); ++b) {
                batches->prepareGroup(batches->cachedGroups[b], b * Simd::lanes, t, thread, seq,
                                      all, batches->order, targets);
            }
        }
#endif
#pragma omp for
        for (size_t i = 0; i < targets.size(); ++i) {
            target.read(targets[i], i, thread, seq, alphabets, scorer->method);
        }
#pragma omp for schedule(dynamic, 1)
        for (size_t i = 0; i < query.size(); ++i) {
            TargetList list = all;
            if (filtered) {
                candidates->read(query.key(i), thread, selected);
                list = {selected.size(), selected.data()};
                if (scale) {
                    merged.clear();
                    std::set_union(selected.begin(), selected.end(), panels[i].begin(), panels[i].end(),
                                   std::back_inserter(merged));
                    list = {merged.size(), merged.data()};
                }
            }
            query.read(q, i, thread, seq, alphabets, scorer->method);
            const double *precomputed = nullptr;
#ifdef MMSEQS_PROFILE_AVX2
            if (batched && list.size) {
                batches->compute(worker, q, t, thread, seq, par, list, targets);
                precomputed = worker.results.data();
            }
#endif
            auto scalarScore = [&](size_t j) {
                if (!cache) target.read(t, j, thread, seq, alphabets, scorer->method);
                return scorer->compute(q, cache ? targets[j] : t, alphabets, par, scratch);
            };
            if (scale && !precomputed) {
                scalar.resize(list.size);
                for (size_t slot = 0; slot < list.size; ++slot) scalar[slot] = scalarScore(list[slot]);
                precomputed = scalar.data();
            }
            auto write = [&](DBWriter &out, const Background *background) {
                std::ostringstream rows;
                rows.imbue(std::locale::classic());
                rows << std::setprecision(std::numeric_limits<double>::max_digits10);
                size_t next = 0;
                for (size_t slot = 0; slot < list.size; ++slot) {
                    const size_t j = list[slot];
                    if (filtered && scale) {
                        if (next == selected.size() || selected[next] != j) continue;
                        ++next;
                    }
                    const double raw = precomputed ? precomputed[slot] : scalarScore(j);
                    const double value = background ? (raw - background->median) / background->spread : raw;
                    require(std::isfinite(value), "Non-finite profile score");
                    rows << target.key(j) << '\t' << value << '\n';
                }
                const std::string data = rows.str();
                out.writeData(data.data(), data.size(), query.key(i), thread);
            };
            if (scale) {
                const Background background(query.key(i), panels[i], merged, precomputed);
                write(*scaled, &background);
            }
            write(writer, nullptr);
        }
    }
    writer.close(true);
    if (scaled) scaled->close(true);
    return EXIT_SUCCESS;
}

} // namespace ProfileProfile

int profileprofilescore(int argc, const char **argv, const Command &command) {
    Parameters &par = Parameters::getInstance();
    par.parseParameters(argc, argv, command, true, 0, 0);
    return ProfileProfile::run(par, {{"", "blosum62.out", 1.0}});
}
