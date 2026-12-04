// SPDX-License-Identifier: Apache-2.0
// ============================================================================
// The options of the local search of members added by task 34.3
// (member_search.hpp MLS-4 weighted, MLS-6 ls_accept; embed.hpp's
// LocalSearchWeighted, Session::local_weights); test_member_search.cpp has the
// layer itself.
//
//   (1) the settings text: ls_pick = weighted and ls_accept = nondominated
//       written and read back, the defaults not written, other words refused;
//   (2) ls_pick = weighted: the picks and their weight vectors are those of
//       the rule written out here (Ishibuchi and Murata 1998, Eq. 7; a
//       tournament of 5 with replacement, Ishibuchi, Yoshida and Murata 2003,
//       Step 5a-b), bit for bit; the weights are >= 0 and sum to 1; members
//       are picked again within a time;
//   (3) a hook of the weighted form receives each pick's weights (M values)
//       and, with the other picks, none; the run is the same twice; a hook of
//       the plain form runs with weighted; a Session's local_weights() are
//       the weights the run's hook gets, and the Session is the run;
//   (4) ls_accept: a hook that trades f1 for f2 (a point the member neither
//       dominates nor is dominated by) is never taken with dominates and is
//       taken with nondominated, every answer row f = f(x);
//   (5) the budget with weighted and nondominated: every call made with the
//       spending below the budget, at most ceil(budget / c) calls;
//   (7) the calls of run of 991ae09 (task 34.1) compile and run as before:
//       a hook as a lambda, a generic lambda, a function, with and without a
//       seed population, nullptr; the hook with weights goes by its own name,
//       run_weighted;
//   (6) every algorithm of the dispatch on DTLZ2 at 2 and 3 objectives with
//       lamarck and baldwin, weighted and nondominated, a hook of the
//       weighted form: the cores of member_search::refusal() refused, the
//       others run without failing, the weights reach the hook, every answer
//       row a pair of the problem's.
// ============================================================================

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "mootation/embed.hpp"

#include "harness.hpp"

namespace {

using mootation::testing::check;
using Vec = std::vector<double>;
using Rows = std::vector<std::vector<double>>;

// ZDT4 (Zitzler, Deb and Thiele, Evol. Comput. 8(2), 2000): x1 in [0, 1],
// x2..x10 in [-5, 5]; f1 = x1, f2 = g (1 - sqrt(x1 / g)), g = 1 + 10 (n - 1) +
// sum (x_i^2 - 10 cos(4 pi x_i)).
Vec zdt4(const Vec& x)
{
    const double pi = 3.141592653589793;
    double g = 1.0 + 10.0 * static_cast<double>(x.size() - 1);
    for (std::size_t i = 1; i < x.size(); ++i) g += x[i] * x[i] - 10.0 * std::cos(4.0 * pi * x[i]);
    return {x[0], g * (1.0 - std::sqrt(x[0] / g))};
}

mootation::Evaluate zdt4_batch(std::shared_ptr<long long> count = nullptr)
{
    return [count](const Rows& X, Rows& F, Rows&) {
        for (std::size_t i = 0; i < X.size(); ++i) F[i] = zdt4(X[i]);
        if (count) *count += static_cast<long long>(X.size());
    };
}

mootation::Settings zdt4_settings(const std::string& algorithm, int budget, unsigned seed)
{
    mootation::Settings s;
    s.algorithm = algorithm;
    s.pop_size = 40;
    s.max_evaluations = budget;
    s.n_objs = 2;
    s.seed = seed;
    s.lower.assign(10, -5.0);
    s.upper.assign(10, 5.0);
    s.lower[0] = 0.0;
    s.upper[0] = 1.0;
    return s;
}

// a compass search of x2..x10 (steps of 0.25 halved, at most 60 evaluations,
// declared as the cost): at the same x1 a lower f2, a Pareto improvement
mootation::LocalStep compass(const Vec& x0, const Vec& f0)
{
    mootation::LocalStep out;
    out.x = x0;
    out.f = f0;
    int used = 0;
    for (double step = 0.25; step >= 1e-3 && used < 60; step *= 0.5) {
        bool better = true;
        while (better && used < 60) {
            better = false;
            for (std::size_t i = 1; i < out.x.size() && used < 60; ++i)
                for (double s : {step, -step}) {
                    Vec y = out.x;
                    y[i] = (std::min)(5.0, (std::max)(-5.0, y[i] + s));
                    const Vec fy = zdt4(y);
                    ++used;
                    if (fy[1] < out.f[1]) { out.x = y; out.f = fy; better = true; break; }
                }
        }
    }
    out.cost = used;
    return out;
}

// (4): x1 lowered by 0.01, the rest as it was: f1 lower, f2 higher
mootation::LocalStep trade(const Vec& x0, const Vec&, const Vec&)
{
    mootation::LocalStep out;
    out.x = x0;
    out.x[0] = (std::max)(0.0, x0[0] - 0.01);
    out.f = zdt4(out.x);
    out.cost = 1.0;
    return out;
}

// DTLZ2 with m objectives over m + 9 variables in [0, 1] (Deb et al. 2005)
Vec dtlz2_of(const Vec& x, int m)
{
    const double half_pi = 1.5707963267948966;
    double g = 0.0;
    for (std::size_t j = static_cast<std::size_t>(m) - 1; j < x.size(); ++j) g += (x[j] - 0.5) * (x[j] - 0.5);
    Vec f(static_cast<std::size_t>(m));
    for (int k = 0; k < m; ++k) {
        double v = 1.0 + g;
        for (int j = 0; j < m - 1 - k; ++j) v *= std::cos(x[static_cast<std::size_t>(j)] * half_pi);
        if (k > 0) v *= std::sin(x[static_cast<std::size_t>(m - 1 - k)] * half_pi);
        f[static_cast<std::size_t>(k)] = v;
    }
    return f;
}

std::string setting(const mootation::Result& r, const std::string& key)
{
    for (const auto& kv : r.settings)
        if (kv.first == key) return kv.second;
    return "";
}

bool same_run(const mootation::Result& a, const mootation::Result& b)
{
    return a.objectives == b.objectives && a.variables == b.variables && a.cv == b.cv &&
           a.evaluations == b.evaluations && a.generations == b.generations && a.settings == b.settings;
}

template <typename Fn>
bool honest(const mootation::Result& r, const Fn& f_of)
{
    for (std::size_t i = 0; i < r.size(); ++i)
        if (f_of(r.variables[i]) != r.objectives[i]) return false;
    return true;
}

void test_settings_text()
{
    using mootation::Settings;
    Settings s = zdt4_settings("nsga2", 1000, 1);
    s.local_search = "lamarck";
    const std::string plain = s.to_string();
    check(plain.find("ls_pick") == std::string::npos && plain.find("ls_accept") == std::string::npos,
          "(1) the defaults spread and dominates are not written");
    s.ls_pick = "weighted";
    s.ls_accept = "nondominated";
    const Settings back = Settings::from_string(s.to_string());
    check(back.ls_pick == "weighted" && back.ls_accept == "nondominated",
          "(1) ls_pick = weighted and ls_accept = nondominated written and read back");
    check(Settings::from_string("lower = 0\nupper = 1\n").ls_accept == "dominates", "(1) not given: dominates");
    for (const char* bad : {"ls_accept = pareto", "ls_pick = weights"}) {
        bool threw = false;
        try {
            (void)Settings::from_string(std::string(bad) + "\nlower = 0\nupper = 1\n");
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        check(threw, std::string("(1) refused: ") + bad);
    }
}

// (2): the rule of weighted written out (member_search.hpp MLS-4)
std::vector<std::pair<std::size_t, Vec>> weighted_by_rule(const Rows& F, const std::vector<double>& cv,
                                                          std::size_t k, std::mt19937& rng)
{
    std::vector<std::pair<std::size_t, Vec>> out;
    for (std::size_t c = 0; c < k; ++c) {
        Vec w(F[0].size());
        double sum = 0.0;
        for (auto& v : w) { v = mootation::rnd::uniform01(rng); sum += v; }
        for (auto& v : w) v /= sum;
        std::size_t best = 0;
        for (int t = 0; t < 5; ++t) {
            const std::size_t i = static_cast<std::size_t>(mootation::rnd::below(rng, F.size()));
            double si = 0.0, sb = 0.0;
            for (std::size_t j = 0; j < w.size(); ++j) {
                si += w[j] * F[i][j];
                sb += w[j] * F[best][j];
            }
            if (t == 0 || cv[i] < cv[best] || (cv[i] == cv[best] && si < sb)) best = i;
        }
        out.emplace_back(best, w);
    }
    return out;
}

void test_pick_rule()
{
    std::mt19937 gen(17);
    Rows F;
    std::vector<double> cv;
    for (int i = 0; i < 10; ++i) {
        F.push_back({mootation::rnd::uniform01(gen), mootation::rnd::uniform01(gen), mootation::rnd::uniform01(gen)});
        cv.push_back(i % 4 == 0 ? 0.5 * mootation::rnd::uniform01(gen) : 0.0);
    }
    std::vector<mootation::member_search::Member> P(F.size());
    for (std::size_t i = 0; i < F.size(); ++i) P[i] = {i, &F[i], cv[i]};
    std::mt19937 a(5), b(5);
    const auto got = mootation::member_search::pick_weighted(P, 200, a);
    const auto want = weighted_by_rule(F, cv, 200, b);
    bool sums = true, repeats = false;
    std::vector<int> seen(F.size(), 0);
    for (const auto& g : got) {
        double sum = 0.0;
        for (double v : g.second) { sums = sums && v >= 0.0; sum += v; }
        sums = sums && std::abs(sum - 1.0) < 1e-12;
        repeats = repeats || ++seen[g.first] > 1;
    }
    check(got == want, "(2) weighted: the picks and weights of the rule (IM98 Eq. 7, a tournament of 5 with "
                       "replacement), bit for bit");
    check(sums, "(2) weighted: every weight >= 0, their sum 1");
    check(repeats, "(2) weighted: members picked again (with replacement)");
}

void test_weights_to_hook()
{
    for (const char* pick : {"weighted", "spread"}) {
        mootation::Settings s = zdt4_settings("nsga2", 3000, 9);
        s.local_search = "lamarck";
        s.ls_pick = pick;
        std::vector<Vec> ws;
        mootation::LocalSearchWeighted hook = [&ws](const Vec& x, const Vec& f, const Vec&, const Vec& w) {
            ws.push_back(w);
            return compass(x, f);
        };
        const mootation::Result r1 = mootation::run_weighted(s, zdt4_batch(), hook);
        const std::vector<Vec> first = ws;
        ws.clear();
        const mootation::Result r2 = mootation::run_weighted(s, zdt4_batch(), hook);
        const bool weighted = std::string(pick) == "weighted";
        bool ok = !first.empty();
        for (const auto& w : first) {
            double sum = 0.0;
            for (double v : w) sum += v;
            ok = ok && (weighted ? w.size() == 2 && std::abs(sum - 1.0) < 1e-12 : w.empty());
        }
        check(ok, std::string("(3) ") + pick + ": the hook of the weighted form gets " +
                      (weighted ? "each pick's 2 weights" : "no weights"));
        check(same_run(r1, r2) && first == ws, std::string("(3) ") + pick + ": the same run twice, the same weights");
    }
    mootation::Settings s = zdt4_settings("nsga2", 3000, 9);
    s.local_search = "baldwin";
    s.ls_pick = "weighted";
    const mootation::Result plain =
        mootation::run(s, zdt4_batch(), [](const Vec& x, const Vec& f, const Vec&) { return compass(x, f); });
    check(honest(plain, zdt4) && std::atoll(setting(plain, "ls_calls").c_str()) > 0,
          "(3) weighted with a hook of the plain form: runs, every answer row f(x)");

    s.local_search = "lamarck";
    std::vector<Vec> ws;
    const mootation::Result a1 = mootation::run_weighted(
        s, zdt4_batch(), mootation::LocalSearchWeighted([&ws](const Vec& x, const Vec& f, const Vec&, const Vec& w) {
            ws.push_back(w);
            return compass(x, f);
        }));
    mootation::Session session(s);
    const auto eval = zdt4_batch();
    std::vector<Vec> wsession;
    for (auto X = session.ask(); !X.empty();) {
        if (session.asks_local()) {
            wsession.push_back(session.local_weights());
            X = session.tell_local(compass(X[0], session.local_objectives()));
        } else {
            Rows F2(X.size(), Vec(2)), G;
            eval(X, F2, G);
            X = session.tell(F2);
        }
    }
    check(same_run(a1, session.result()) && ws == wsession,
          "(3) weighted: the Session is the run of run(), its local_weights() the hook's weights");
}

void test_accept()
{
    for (const char* accept : {"dominates", "nondominated"}) {
        mootation::Settings s = zdt4_settings("nsga2", 3000, 11);
        s.local_search = "lamarck";
        s.ls_accept = accept;
        const mootation::Result r = mootation::run(s, zdt4_batch(), trade);
        const long long calls = std::atoll(setting(r, "ls_calls").c_str());
        const long long taken = std::atoll(setting(r, "ls_accepted").c_str());
        const bool nd = std::string(accept) == "nondominated";
        check(calls > 0 && (nd ? taken > 0 && taken <= calls : taken == 0) && honest(r, zdt4),
              std::string("(4) ") + accept + ": the trade is " + (nd ? "taken" : "never taken") + " (" +
                  std::to_string(taken) + " of " + std::to_string(calls) + "), every answer row f(x)");
    }
}

void test_budget()
{
    for (double c : {1.0, 7.5, 333.0, 5000.0}) {
        const int budget = 4000;
        mootation::Settings s = zdt4_settings("nsga2", budget, 4);
        s.local_search = "lamarck";
        s.ls_share = 1.0;
        s.ls_pick = "weighted";
        s.ls_accept = "nondominated";
        const auto evals = std::make_shared<long long>(0);
        long long calls = 0;
        double declared = 0.0;
        bool below = true;
        const mootation::Result r = mootation::run_weighted(
            s, zdt4_batch(evals), mootation::LocalSearchWeighted([&](const Vec& x, const Vec& f, const Vec&, const Vec&) {
                below = below && *evals + static_cast<long long>(std::ceil(declared)) < budget;
                ++calls;
                declared += c;
                mootation::LocalStep out;
                out.x = x;                     // nothing moves: the cost alone
                out.f = f;
                out.cost = c;
                return out;
            }));
        const long long cap = static_cast<long long>(std::ceil(budget / c));
        const std::string at = "(5) cost " + mootation::member_search::number(c) + ": ";
        check(below, at + "every call made with the spending below the budget");
        check(calls >= 1 && calls <= cap, at + std::to_string(calls) + " calls, at most ceil(budget / c) = " +
                                              std::to_string(cap));
        check(setting(r, "ls_calls") == std::to_string(calls) && setting(r, "ls_accepted") == "0" &&
                  setting(r, "ls_cost") == mootation::member_search::number(declared),
              at + "ls_calls, ls_cost in the settings; nothing taken (the same point is not taken)");
    }
}

// (7): a hook of 34.1's form as a function
mootation::LocalStep plain_hook(const Vec& x, const Vec& f, const Vec&)
{
    return compass(x, f);
}

void test_old_calls()
{
    mootation::Settings s = zdt4_settings("nsga2", 2000, 12);
    s.local_search = "lamarck";
    const mootation::Result a = mootation::run(s, zdt4_batch(), [](const Vec& x, const Vec& f, const Vec&) {
        return compass(x, f);
    });
    const mootation::Result b = mootation::run(s, zdt4_batch(), [](const auto& x, const auto& f, const auto&) {
        return compass(x, f);
    });
    const mootation::Result c = mootation::run(s, zdt4_batch(), plain_hook);
    const mootation::Result d = mootation::run_weighted(
        s, zdt4_batch(), [](const Vec& x, const Vec& f, const Vec&, const Vec&) { return compass(x, f); });
    check(same_run(a, b) && same_run(a, c) && same_run(a, d),
          "(7) a lambda, a generic lambda, a function and run_weighted: the same run");
    mootation::Settings o = s;
    o.local_search = "off";
    check(same_run(mootation::run(o, zdt4_batch(), nullptr), mootation::run(o, zdt4_batch())),
          "(7) run(s, eval, nullptr): as run(s, eval)");
    mootation::Settings first = o;
    first.max_evaluations = 200;
    const mootation::io::Population seed = mootation::as_population(mootation::run(first, zdt4_batch()));
    const mootation::Result e = mootation::run(s, zdt4_batch(), seed, [](const Vec& x, const Vec& f, const Vec&) {
        return compass(x, f);
    });
    const mootation::Result g = mootation::run(s, zdt4_batch(), seed, plain_hook);
    check(same_run(e, g) && std::atoll(setting(e, "ls_calls").c_str()) > 0,
          "(7) with a seed population: a lambda and a function, the same run");
}

void test_every_algorithm()
{
    std::printf("\n(6) every algorithm on DTLZ2, pop_size 100 (nearest), budget 3000, weighted, nondominated\n");
    int runs = 0, failures = 0, refusals = 0;
    for (const std::string& name : mootation::algorithm_names()) {
        for (int m : {2, 3}) {
            for (const char* mode : {"lamarck", "baldwin"}) {
                mootation::Settings s;
                s.algorithm = name;
                s.pop_size = 100;
                s.pop_size_mode = "nearest";
                s.max_evaluations = 3000;
                s.n_objs = m;
                s.seed = 8;
                s.set_box(m + 9, 0.0, 1.0);
                s.local_search = mode;
                s.ls_pick = "weighted";
                s.ls_accept = "nondominated";
                const std::size_t first = static_cast<std::size_t>(m) - 1;
                long long calls = 0;
                bool weights_ok = true;
                auto eval = [m](const Rows& X, Rows& F, Rows&) {
                    for (std::size_t i = 0; i < X.size(); ++i) F[i] = dtlz2_of(X[i], m);
                };
                mootation::LocalSearchWeighted hook = [m, first, &calls, &weights_ok](const Vec& x, const Vec&,
                                                                                       const Vec&, const Vec& w) {
                    ++calls;
                    weights_ok = weights_ok && static_cast<int>(w.size()) == m;
                    mootation::LocalStep o;
                    o.x = x;
                    for (std::size_t j = first; j < o.x.size(); ++j) o.x[j] = 0.5;
                    o.f = dtlz2_of(o.x, m);
                    o.cost = 1.0;
                    return o;
                };
                std::string what = "ok";
                ++runs;
                const bool to_refuse = mootation::member_search::refusal(name) != nullptr;
                try {
                    const mootation::Result r = mootation::run_weighted(s, eval, hook);
                    if (!honest(r, [m](const Vec& x) { return dtlz2_of(x, m); }))
                        what = "FAILED: an answer row is not f(x)";
                    if (setting(r, "ls_calls") != std::to_string(calls)) what = "FAILED: ls_calls";
                    if (!weights_ok) what = "FAILED: the weights";
                    if (to_refuse) what = "FAILED: not refused";
                } catch (const std::invalid_argument& e) {
                    what = std::string("refused: ") + e.what();
                    ++refusals;
                    if (!to_refuse) what = "FAILED: " + what;
                } catch (const std::exception& e) {
                    what = std::string("FAILED: ") + e.what();
                }
                if (what.rfind("FAILED", 0) == 0) {
                    ++failures;
                    std::printf("%-14s %2d  %-8s %s\n", name.c_str(), m, mode, what.c_str());
                }
                check(what.rfind("FAILED", 0) != 0, "(6) " + name + ", m = " + std::to_string(m) + ", " + mode +
                                                        ": " + what);
            }
        }
    }
    std::printf("(6) %d runs, %d refused, %d failed\n", runs, refusals, failures);
}

} // namespace

int main()
{
    std::printf("local search of members: weighted, ls_accept (task 34.3)\n");
    test_settings_text();
    test_pick_rule();
    test_weights_to_hook();
    test_accept();
    test_budget();
    test_old_calls();
    test_every_algorithm();
    return mootation::testing::report("test_member_search_options");
}
