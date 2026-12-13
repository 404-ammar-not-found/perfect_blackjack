// Exact composition-dependent blackjack solver: the C++ port of
// CompositionDependentStrategy and DealerSolver.
//
// This mirrors the Python in strategy_play.py and dealer.py deliberately, so the
// two stay diffable. Three things differ, and they are the whole speedup:
//
//   1. The composition is mutated in place around each recursive call instead of
//      being rebuilt (the Python allocates three tuples per branch).
//   2. The bust/stand test for a child is inlined into the expansion loop, so a
//      leaf costs an add rather than a call. ~78% of nodes are leaves.
//   3. Both memos are scoped to a single decision and the dealer memo is keyed on
//      the cards removed since that decision's root, packed into one uint64_t.
//      Keeping the table small enough to stay in cache is worth 6x on its own,
//      and it bounds memory as a side effect.

#include <array>
#include <cstdint>
#include <cstring>
#include <limits>
#include <type_traits>
#include <span>
#include <unordered_map>

namespace {

// int16_t, not int8_t: an 8-deck shoe holds 128 tens, one past a signed byte.
using Comp = std::array<int16_t, 10>;
using Dist = std::array<double, 6>;  // P(17), P(18), P(19), P(20), P(21), P(bust)

constexpr Dist BUST{0.0, 0.0, 0.0, 0.0, 0.0, 1.0};

consteval std::array<Dist, 5> make_stand_table() {
    std::array<Dist, 5> table{};
    for (int total = 17; total <= 21; ++total) table[total - 17][total - 17] = 1.0;
    return table;
}
// STAND[total - 17] is the distribution for a dealer standing on `total`.
constexpr std::array<Dist, 5> STAND = make_stand_table();

// Player hard totals stay under 32, so 5 bits per rank covers every removal a
// single decision can make. Anything past that declines to memoise rather than
// aliasing two different states onto one key.
constexpr int DELTA_BITS = 5;
constexpr int MAX_DELTA = (1 << DELTA_BITS) - 1;

struct PlayKey {
    int16_t hard;
    int8_t ace;
    int8_t upcard;
    Comp comp;

    bool operator==(const PlayKey&) const = default;
};
// The hash reads raw bytes, so there must be no padding bytes in the key.
static_assert(std::has_unique_object_representations_v<PlayKey>);

struct PlayKeyHash {
    std::size_t operator()(const PlayKey& key) const noexcept {
        std::size_t hash = 1469598103934665603ULL;  // FNV-1a
        const auto* bytes = reinterpret_cast<const uint8_t*>(&key);
        for (std::size_t i = 0; i < sizeof(PlayKey); ++i) {
            hash ^= bytes[i];
            hash *= 1099511628211ULL;
        }
        return hash;
    }
};

class Engine {
public:
    Engine(bool hits_soft_17, bool double_after_split, int max_split_depth)
        : hits_soft_17_(hits_soft_17),
          double_after_split_(double_after_split),
          max_split_depth_(max_split_depth) {}

    // Owns two memo tables and a mutable working composition; a copy would
    // silently share neither correctly nor cheaply.
    Engine(const Engine&) = delete("Engine holds per-decision solver state");
    Engine& operator=(const Engine&) = delete("Engine holds per-decision solver state");

    // Writes the EV of stand, hit, double, split, surrender into `out`, in that
    // order, with NaN for an action that is not allowed.
    void evaluate(std::span<const int32_t, 10> composition, int hard, bool ace,
                  int upcard, int pair_rank, bool can_double, bool can_split,
                  bool can_surrender, std::span<double, 5> out) {
        for (int i = 0; i < 10; ++i) {
            comp_[i] = static_cast<int16_t>(composition[i]);
            root_[i] = comp_[i];
        }
        // Both memos key off this decision's root, so they must not outlive it.
        dealer_memo_.clear();
        play_memo_.clear();

        const double illegal = std::numeric_limits<double>::quiet_NaN();
        out[0] = ev_stand(hard, ace, upcard);
        out[1] = ev_hit(hard, ace, upcard);
        out[2] = can_double ? ev_double(hard, ace, upcard) : illegal;
        // Each split hand is valued independently against the same
        // composition; exact joint depletion is deliberately not modelled.
        out[3] = can_split ? 2.0 * split_hand(pair_rank, upcard, 1) : illegal;
        out[4] = can_surrender ? -0.5 : illegal;
    }

    // Returns 0 stand, 1 hit, 2 double, 3 split, 4 surrender: the first action
    // with the highest EV, matching Python's max() over the same list.
    int decide(std::span<const int32_t, 10> composition, int hard, bool ace,
               int upcard, int pair_rank, bool can_double, bool can_split,
               bool can_surrender) {
        std::array<double, 5> evs;
        evaluate(composition, hard, ace, upcard, pair_rank, can_double, can_split,
                 can_surrender, evs);
        int best_action = 0;
        for (int action = 1; action < 5; ++action) {
            if (evs[action] > evs[best_action]) best_action = action;  // NaN never wins
        }
        return best_action;
    }

private:
    bool hits_soft_17_;
    bool double_after_split_;
    int max_split_depth_;
    Comp comp_{};  // working composition, mutated in place during recursion
    Comp root_{};  // composition at the top of the current decision
    std::unordered_map<uint64_t, Dist> dealer_memo_;
    std::unordered_map<PlayKey, double, PlayKeyHash> play_memo_;

    // Packs (hard, soft, cards removed since root) into one key. Returns 0 to
    // mean "do not memoise" when a removal count will not fit, which costs time
    // but never correctness.
    uint64_t dealer_key(int hard, bool soft) const noexcept {
        uint64_t key = (static_cast<uint64_t>(hard) << 1) | static_cast<uint64_t>(soft);
        for (int i = 0; i < 10; ++i) {
            const auto delta = static_cast<uint64_t>(root_[i] - comp_[i]);
            if (delta > MAX_DELTA) return 0;
            key |= delta << (7 + DELTA_BITS * i);
        }
        return key ? key : 1;
    }

    int cards_left() const noexcept {
        int total = 0;
        for (int i = 0; i < 10; ++i) total += comp_[i];
        return total;
    }

    // Exact P(dealer final total), conditioned on the dealer not holding a
    // natural when the upcard could make one.
    void dealer_distribution(int upcard, Dist& out) {
        const bool soft = upcard == 1;
        const int partner = upcard == 1 ? 10 : (upcard == 10 ? 1 : 0);

        int total = cards_left();
        if (!partner || (total - comp_[partner - 1]) <= 0) {
            resolve(upcard, soft, out);
            return;
        }

        // Drop the hole card that would make a natural, renormalise over the rest.
        total -= comp_[partner - 1];
        out.fill(0.0);
        Dist child;
        for (int rank = 1; rank <= 10; ++rank) {
            const int count = comp_[rank - 1];
            if (!count || rank == partner) continue;
            const double weight = static_cast<double>(count) / total;
            comp_[rank - 1] = static_cast<int16_t>(count - 1);
            resolve(upcard + rank, soft || rank == 1, child);
            comp_[rank - 1] = static_cast<int16_t>(count);
            for (int i = 0; i < 6; ++i) out[i] += weight * child[i];
        }
    }

    void resolve(int hard, bool soft, Dist& out) {
        const bool usable_ace = soft && hard <= 11;
        const int total = usable_ace ? hard + 10 : hard;

        if (total > 21) {
            out = BUST;
            return;
        }
        if (total > 17 || (total == 17 && !(usable_ace && hits_soft_17_))) {
            out = STAND[total - 17];
            return;
        }

        const uint64_t key = dealer_key(hard, soft);
        if (key) {
            if (auto it = dealer_memo_.find(key); it != dealer_memo_.end()) {
                out = it->second;
                return;
            }
        }

        const int remaining = cards_left();
        if (!remaining) {
            out = BUST;
            return;
        }

        out.fill(0.0);
        Dist child;
        for (int rank = 1; rank <= 10; ++rank) {
            const int count = comp_[rank - 1];
            if (!count) continue;
            const double weight = static_cast<double>(count) / remaining;

            // Inline the child's terminal test. Recursing just to hit the
            // returns above is what made the Python slow.
            const int next_hard = hard + rank;
            const bool next_soft = soft || rank == 1;
            const bool next_usable = next_soft && next_hard <= 11;
            const int next_total = next_usable ? next_hard + 10 : next_hard;

            if (next_total > 21) {
                out[5] += weight;
                continue;
            }
            if (next_total > 17 ||
                (next_total == 17 && !(next_usable && hits_soft_17_))) {
                out[next_total - 17] += weight;
                continue;
            }

            comp_[rank - 1] = static_cast<int16_t>(count - 1);
            resolve(next_hard, next_soft, child);
            comp_[rank - 1] = static_cast<int16_t>(count);
            for (int i = 0; i < 6; ++i) out[i] += weight * child[i];
        }

        if (key) dealer_memo_[key] = out;
    }

    double ev_stand(int hard, bool ace, int upcard) {
        const int total = (ace && hard + 10 <= 21) ? hard + 10 : hard;
        if (total > 21) return -1.0;

        Dist dealer;
        dealer_distribution(upcard, dealer);
        double ev = dealer[5];
        for (int i = 0; i < 5; ++i) {
            const int dealer_total = 17 + i;
            if (total > dealer_total) ev += dealer[i];
            else if (total < dealer_total) ev -= dealer[i];
        }
        return ev;
    }

    double ev_hit(int hard, bool ace, int upcard) {
        const int remaining = cards_left();
        if (!remaining) return -1.0;

        double ev = 0.0;
        for (int rank = 1; rank <= 10; ++rank) {
            const int count = comp_[rank - 1];
            if (!count) continue;
            comp_[rank - 1] = static_cast<int16_t>(count - 1);
            const double value = best(hard + rank, ace || rank == 1, upcard);
            comp_[rank - 1] = static_cast<int16_t>(count);
            ev += (static_cast<double>(count) / remaining) * value;
        }
        return ev;
    }

    double ev_double(int hard, bool ace, int upcard) {
        const int remaining = cards_left();
        if (!remaining) return -2.0;

        double ev = 0.0;
        for (int rank = 1; rank <= 10; ++rank) {
            const int count = comp_[rank - 1];
            if (!count) continue;
            comp_[rank - 1] = static_cast<int16_t>(count - 1);
            const double value = ev_stand(hard + rank, ace || rank == 1, upcard);
            comp_[rank - 1] = static_cast<int16_t>(count);
            ev += (static_cast<double>(count) / remaining) * value;
        }
        return 2.0 * ev;
    }

    double best(int hard, bool ace, int upcard) {
        const int total = (ace && hard + 10 <= 21) ? hard + 10 : hard;
        if (total > 21) return -1.0;

        const PlayKey key{static_cast<int16_t>(hard), static_cast<int8_t>(ace),
                          static_cast<int8_t>(upcard), comp_};
        if (auto it = play_memo_.find(key); it != play_memo_.end()) return it->second;

        const double stand = ev_stand(hard, ace, upcard);
        const double hit = ev_hit(hard, ace, upcard);
        const double value = hit > stand ? hit : stand;  // ties keep stand, as max() does
        play_memo_[key] = value;
        return value;
    }

    double split_hand(int pair, int upcard, int depth) {
        const int remaining = cards_left();
        if (!remaining) return -1.0;

        double ev = 0.0;
        for (int rank = 1; rank <= 10; ++rank) {
            const int count = comp_[rank - 1];
            if (!count) continue;
            const double weight = static_cast<double>(count) / remaining;
            const int hard = pair + rank;
            const bool ace = pair == 1 || rank == 1;

            comp_[rank - 1] = static_cast<int16_t>(count - 1);
            double value;
            if (rank == pair && depth < max_split_depth_) {
                value = 2.0 * split_hand(pair, upcard, depth + 1);
            } else if (pair == 1) {
                // Split aces receive exactly one card and are then closed out.
                value = ev_stand(hard, ace, upcard);
            } else {
                value = best(hard, ace, upcard);
                if (double_after_split_) {
                    const double doubled = ev_double(hard, ace, upcard);
                    if (doubled > value) value = doubled;
                }
            }
            comp_[rank - 1] = static_cast<int16_t>(count);
            ev += weight * value;
        }
        return ev;
    }
};

}  // namespace

extern "C" {

Engine* cd_new(int hits_soft_17, int double_after_split, int max_split_depth) {
    return new Engine(hits_soft_17 != 0, double_after_split != 0, max_split_depth);
}

void cd_free(Engine* engine) { delete engine; }

int cd_decide(Engine* engine, const int32_t* composition, int hard, int ace,
              int upcard, int pair_rank, int can_double, int can_split,
              int can_surrender) {
    return engine->decide(std::span<const int32_t, 10>(composition, 10), hard,
                          ace != 0, upcard, pair_rank, can_double != 0,
                          can_split != 0, can_surrender != 0);
}

void cd_evaluate(Engine* engine, const int32_t* composition, int hard, int ace,
                 int upcard, int pair_rank, int can_double, int can_split,
                 int can_surrender, double* out) {
    engine->evaluate(std::span<const int32_t, 10>(composition, 10), hard, ace != 0,
                     upcard, pair_rank, can_double != 0, can_split != 0,
                     can_surrender != 0, std::span<double, 5>(out, 5));
}

}  // extern "C"
