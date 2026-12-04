#pragma once
// SPDX-License-Identifier: Apache-2.0
// ============================================================================
// Settings — a plain struct describing one optimization run, plus a plain
// `key = value` text format for it.
//
// There is no builder, no registry and no inheritance here on purpose: the
// struct IS the configuration. Fill it in code, or load it from a file, or
// load it from a file and then override two fields in code. All three are the
// same struct.
//
// FILE FORMAT
//   One `key = value` per line. `#` and `;` start a comment. Blank lines are
//   ignored. Keys are case-sensitive. Lists are comma-separated.
//   Unknown keys are an error, not a silent no-op — a typo in a config file
//   must not quietly give you a different run than you asked for.
//
//   # ---- the run --------------------------------------------------------
//   algorithm   = nsga3        # any name from algorithm_names()
//   pop_size    = 92
//   # pop_size_mode = exact    # exact | nearest: a size the algorithm takes
//   max_gen     = 300
//   # max_evaluations = 30000  # instead of max_gen: stop on evaluations spent
//   # local_search = off       # off | lamarck | baldwin: the hook of run() or
//   # ls_every = 1             #   Session, on ceil(ls_share x pop_size) members
//   # ls_share = 0.1           #   after every ls_every-th step, picked by
//   # ls_pick  = spread        #   ls_pick: spread | random | objective | feasible | weighted
//   # ls_accept = dominates    #   the point taken: dominates | nondominated
//   seed        = 42
//
//   # ---- the problem ----------------------------------------------------
//   n_vars      = 7            # only needed when lower/upper are scalars
//   n_objs      = 3
//   n_cons      = 0            # constraint values per individual (0 = none)
//   lower       = 0            # one value broadcasts to all n_vars ...
//   upper       = 1
//   # lower     = 0, 0, -5     # ... or one value per variable
//   constraints = none         # none | feasibility | cdp | eps_constraint
//
//   # ---- warm start (optional) -----------------------------------------
//   # seed_population  = pop.csv   # a file written by io::save_population
//   # on_size_mismatch = error     # error | truncate | pad
//
//   # ---- optional algorithm knobs ---------------------------------------
//   # Anything not listed keeps the algorithm's own paper default.
//   # eta_c eta_m pc pm T delta nr kappa K n_clusters theta alpha F CR div
//   # normalize (0 or 1: the objective normalization a few cores switch)
//   eta_c       = 30
//
// A knob an algorithm does not have is REPORTED (Result::ignored), not
// dropped: a run configured with an ignored parameter is not the run the
// caller asked for.
// ============================================================================

#include <algorithm>
#include <cctype>
#include <fstream>
#include <map>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "constraint_mode.hpp"
#include "size_mismatch.hpp"

namespace mootation {

// The optional per-algorithm knobs, in one place. Anything here may be set;
// whether a given algorithm HAS it is discovered at compile time and reported
// at run time. Keep this list in sync with embed.hpp's setter table.
inline const std::vector<std::string>& knob_names() {
    static const std::vector<std::string> v = {
        "eta_c", "eta_m", "pc", "pm", "T", "delta", "nr", "kappa",
        "K", "n_clusters", "theta", "alpha", "F", "CR", "div", "normalize",
        "mutation_scale", "mixture_q", "blx_alpha", "sbx_var_prob",
        "step_share", "F_spread",
        // task 7 of 2026-10-10: handed to a core's set_param (below)
        "ref_delta", "de_p", "de_memory",
        "p_de", "sa_chains", "sa_reseed", "sa_t_ratio", "sa_s0", "sa_s_end",
        "sa_archive_cap", "sa_psa_alpha", "sa_adapt_window",
        "coords_warmup", "coords_update",
        "spu_frac", "inner_archive_cap", "archive_reuse_p",
        "dn_cf",
        // task 9 of 2026-10-18: smpso (algorithms/smpso.hpp)
        "vmax_frac", "vel_on_bound_low", "vel_on_bound_up", "w_min", "w_max", "c_min", "c_max",
        "turbulence_k", "turbulence_p", "archive_size", "eps_archive_eta",
        // task 9: r2_emoa (algorithms/r2_emoa.hpp)
        "r2_weights", "r2_offset",
        // task 9: bc_spx, bc_rex (algorithms/bc_spx.hpp, bc_rex.hpp); paes (algorithms/paes.hpp)
        "bc_lambda", "paes_depth",
        // task 9: dmulti_mads (algorithms/dmulti_mads.hpp)
        "mads_tau", "mads_delta0",
        // task 9: multiglods (algorithms/multiglods.hpp)
        "glods_search_every", "glods_local_tol",
        // task 9: rm_meda (algorithms/rm_meda.hpp)
        "rm_extension",
        // task 9: the scalarization methods (python/mootation/scalar) and the
        // polishing every algorithm takes (minimize.py); no core has them
        "n_sub", "sub_budget", "fd_step", "local_tol", "cma_sigma0", "eps_objective",
        "polish_share", "polish_points", "mosqp_tau", "mosqp_mu", "mosqp_beta", "mosqp_spread",
        // task 10 of 2026-10-18, §7
        "n_samples",
        // task 13 of 2026-10-19, §3
        "hv_exact_max_m",
        // task 14 of 2026-10-20, §11
        "race_eps", "race_delta", "race_max_samples", "race_abs_tol",
        // task 14, supplement 3, Д8.3
        "hv_incremental",
        // task 15, §2 and §6
        "n_offspring", "n_ref_points", "ada",
        // task 18, stage 1: the single-objective algorithms (scalar/scalar.hpp)
        "grad_cost", "lm_ftol", "lm_xtol", "lm_gtol", "lm_f_scale", "max_seconds", "lm_block_size", "lm_resample_every", "lbfgsb_m", "lbfgsb_pgtol", "lbfgsb_ftol",
        // task 18, stage 4: the population methods (scalar/scalar.hpp, run_population)
        "np", "jade_p", "jade_c", "shade_h", "shade_p_max", "lshade_p", "lshade_r_arc", "lshade_n_min", "lshade_max_nfe", "ga_tournament", "g3_mu", "g3_lambda", "g3_sigma", "chc_divergence", "chc_bits", "pso_phi", "spso_k",
        // VERIFY2 of 2026-11-02: MaOEA-IAMD's KPCM noise (MaOEA-IAMD-N)
        "noise_frac",
        // VERIFY2 of 2026-11-06: DEA-GNG's epsilon for every M (GNG-11)
        "gng_eps",
        // task 19, §19.4.1: eki (scalar/scalar.hpp, run_local)
        "eki_ensemble", "eki_sigma0", "eki_gamma", "eki_noise", "eki_tau",
        // task 25, §24.3.5: lm's short polish and Transtrum & Sethna's acceleration (scalar.hpp LOCAL-8)
        "lm_max_iter", "lm_geodesic_alpha", "lm_geodesic_h",
        // task 25, §24.3.1 and §24.3.4: cmaes's lazy decomposition and its margin (scalar.hpp SINGLE-6)
        "cma_eigen_every", "cma_margin_alpha",
        // task 18, stage 3: the strategies (scalar/strategy.hpp)
        "n_starts", "threads", "min_dist", "min_df", "start_share", "bipop_large",
        "mlsl_n", "mlsl_sigma", "mlsl_gamma", "mlsl_tau", "mlsl_nu", "start_budget", "bh_temperature", "bh_step", "bh_accept_rate", "bh_interval", "ils_step", "ils_restart", "ils_temperature", "memetic_every", "memetic_points", "local_share",
        // task 19, §19.2.3: ga's block operators (scalar/ga.hpp)
        "ga_block_uniform", "ga_block_mutation",
        // task 19, §19.6: tiktak (scalar/tiktak.hpp)
        "tiktak_n", "tiktak_share", "dc_share", "pap_interval", "pap_size"
    };
    return v;
}

// The knobs that came after the per-knob setters (task 7 of 2026-10-10): a
// core takes them through bool set_param(name, value) and bool set_word(name,
// word), and one without the method, or answering false, reports them
// ignored, as any knob it lacks.
//   ref_delta      sms_emoa, hype: the reference point nad + δ (nad − ideal)
//                  instead of their papers' absolute offsets
//   de_p, de_memory, de_adapt, de_adapt_weight, de_archive
//                  crossover = de / de_pbest (operators/de_crossover.hpp)
//   portfolio, portfolio_credit
//                  crossover = portfolio (operators/real_crossover.hpp)
//   p_de, sa_*     mosa (algorithms/mosa.hpp)
//   coords, coords_warmup, coords_update
//                  the switchable algorithms and mosa's sbx step: the variation
//                  in learned coordinates (operators/learned_coords.hpp)
//   survival, spu_frac
//                  sms_emoa, nsga2, nsga3: the stochastic population update
//   inner_archive, inner_archive_cap, archive_reuse_p
//                  sms_emoa, nsga2, nsga3, ibea_eplus: an archive the
//                  algorithm sees and draws parents from
//                  (operators/inner_archive.hpp)
//   bin_crossover  sms_emoa, nsga2: uniform or none for the binary genome
//   mating         nsga2: tournament, or each member a parent once
//   dn_cf          dn_nsga2: the crowding factor of its niching mating pool
//   vmax_frac, vel_on_bound_low, vel_on_bound_up, w_min, w_max, c_min, c_max,
//   turbulence_k, turbulence_p, archive_size, eps_archive_eta
//                  smpso: the velocity bound and the velocity at the box, the
//                  inertia and acceleration ranges, the turbulence, the
//                  leaders' bound and omopso's ε (algorithms/smpso.hpp)
//   r2_weights, r2_offset
//                  r2_emoa: the number of weights and the utopian point's
//                  offset (algorithms/r2_emoa.hpp)
//   bc_lambda      bc_spx, bc_rex: the children of one step, 0: 10n (bc_spx.hpp)
//   paes_depth     paes: the grid's recursive halvings per objective (paes.hpp)
//   mads_tau, mads_delta0
//                  dmulti_mads: the frame size's factor and its start
//   glods_search_every, glods_local_tol
//                  multiglods: the failures before a search, and α of a
//                  local point
//   rm_extension   rm_meda: how far each model extends past its points
//   n_samples      sms_emoa, mo_cma_es, hype: the Monte-Carlo sample points a
//                  step from four objectives (10 000); sms_emoa and mo_cma_es:
//                  given, it decides from M = 4 (0 exact at every M, N > 0
//                  Monte-Carlo with N), not given hv_exact_max_m does
//   hv_exact_max_m sms_emoa: the exact contributions up to that many
//                  objectives, the race (or Monte-Carlo) above (5;
//                  hv_contribution.hpp, hv::ContribChoice); mo_cma_es is
//                  exact at every M and does not take it (nor race_*)
//   ada            nsga3, theta_dea, rvea: 1 runs ADA in place of the
//                  generation (operators/ada.hpp; task 15, §6), 0 (default) not
//   n_offspring, n_ref_points
//                  nsga3, a_nsga3, theta_dea, srv_nsga3: the children a
//                  generation (λ) and the reference points (H) apart from
//                  pop_size (μ; task 15, §2); not set, λ = μ, H = μ's lattice
//   race_eps, race_delta, race_max_samples, race_abs_tol
//                  sms_emoa: the race for the least contributor
//                  above hv_exact_max_m (Bringmann & Friedrich 2012): the
//                  answer within (1 + eps) of the least with probability
//                  1 - delta, or within abs_tol * prod(r - ideal) of it;
//                  0.01, 1e-6, 10^6 samples a step at most, 1e-12
//   noise_frac     maoea_iamd: the KPCM noise's sigma as a share of each
//                  variable's range (0.01; the paper's letter is 0.316,
//                  MaOEA-IAMD-N)
//   gng_eps        dea_gng: the epsilon of Eq.8 for every M (by default the
//                  paper's 0.05 pi below five objectives, 0.15 pi from five;
//                  PlatEMO's 0.314; GNG-11)
inline bool is_core_param(const std::string& name)
{
    for (const char* k : {"ref_delta", "de_p", "de_memory", "p_de", "sa_chains", "sa_reseed",
                          "sa_t_ratio", "sa_s0", "sa_s_end", "sa_archive_cap", "sa_psa_alpha",
                          "sa_adapt_window", "coords_warmup", "coords_update", "spu_frac",
                          "inner_archive_cap", "archive_reuse_p", "dn_cf", "vmax_frac",
                          "vel_on_bound_low", "vel_on_bound_up", "w_min", "w_max", "c_min",
                          "c_max", "turbulence_k", "turbulence_p", "archive_size",
                          "eps_archive_eta", "r2_weights", "r2_offset", "bc_lambda", "paes_depth",
                          "mads_tau", "mads_delta0", "glods_search_every",
                          "glods_local_tol", "rm_extension", "n_sub",
                          "sub_budget", "fd_step", "local_tol",
                          "cma_sigma0", "eps_objective", "polish_share", "polish_points",
                          "mosqp_tau", "mosqp_mu", "mosqp_beta", "mosqp_spread",
                          "n_samples", "hv_exact_max_m", "race_eps", "race_delta",
                          "race_max_samples", "race_abs_tol", "hv_incremental",
                          "n_offspring", "n_ref_points", "ada", "grad_cost", "lm_ftol", "lm_xtol", "lm_gtol", "lm_f_scale", "max_seconds", "lm_block_size", "lm_resample_every", "lbfgsb_m", "lbfgsb_pgtol", "lbfgsb_ftol",
                          "np", "jade_p", "jade_c", "shade_h", "shade_p_max", "lshade_p", "lshade_r_arc", "lshade_n_min", "lshade_max_nfe", "ga_tournament", "g3_mu", "g3_lambda", "g3_sigma", "chc_divergence", "chc_bits", "pso_phi", "spso_k",
                          "noise_frac", "eki_ensemble", "eki_sigma0", "eki_gamma", "eki_noise", "eki_tau",
                          "lm_max_iter", "lm_geodesic_alpha", "lm_geodesic_h", "cma_eigen_every", "cma_margin_alpha",
                          "n_starts", "threads", "min_dist", "min_df", "start_share", "bipop_large", "mlsl_n",
                          "mlsl_sigma", "mlsl_gamma", "mlsl_tau", "mlsl_nu", "start_budget", "bh_temperature",
                          "bh_step", "bh_accept_rate", "bh_interval", "ils_step", "ils_restart",
                          "ils_temperature", "memetic_every", "memetic_points", "local_share",
                          "ga_block_uniform", "ga_block_mutation", "tiktak_n", "tiktak_share", "dc_share", "pap_interval", "pap_size", "gng_eps"})
        if (name == k) return true;
    return false;
}

// Knobs whose value is a word, each with the words it takes. Same rule as
// knob_names(): the list is the authority (python/mootation/run/knobs.py reads
// it out of this file), an algorithm without the knob reports it as ignored.
//   bound_repair  what an operator that can leave the box does with the
//                 variables it put outside (operators/bound_repair.hpp)
//   de_base, de_index
//                 moead_de, moead_dra: the DE mutation's strategy and index
//                 selection (operators/de_mutation.hpp; task 15, §1);
//                 lis_lcs: de_base current1 or rand1 (LIS-1)
//   k_share       lis_lcs: K of Eq.9 by PP's share of the enhancement (pp,
//                 the default) or DP's, the letter of Eq.9 (dp; LIS-2)
//   crossover     nsga2, nsga2_sdr, ibea_eplus, spea2_sde, agemoea, sms_emoa
//                 (operators/real_crossover.hpp, multi_parent.hpp)
//   mutation      the same six and moead_de (operators/real_mutation.hpp)
//   sbx_bounds    any core using SBX: Deb's bounded SBX (bounded, the default)
//                 or PlatEMO's unbounded one and then the clip (clip;
//                 operators/sbx.hpp), for the run
//   crowding_space nsga2: its crowding distance over the objectives or the
//                 decision variables
//   dms_init      dms: the initial list, n points on the diagonal, one, or n
//                 drawn from the seed
//   dms_poll      dms: the next poll centre, the first still worth polling or
//                 one of them at random
//   dms_cache, paes_cache
//                 dms, paes: a point evaluated before taken from the run's
//                 cache (on; dms's default since task 17, supplement 2) or
//                 evaluated again (off; paes's default, as its paper); on a
//                 stochastic problem (problem.hpp, is_stochastic) "on" reads
//                 as off, "force" keeps the cache there too (§1.3)
//   cache_check   dms, paes, dmulti_mads: every point taken from the cache
//                 evaluated again and compared bit for bit, an error where
//                 they differ (on; off, the default) — a check, which spends
//                 an evaluation on every hit (task 17, supplement 2, §1.2)
//   smpso_preset, chi_mode, turbulence, r_per_dim, archive_prune, leader_select,
//   leader_offer  smpso: the preset and the readings it fixes (smpso.hpp)
//   r2_mode, r2_space
//                 r2_emoa: the exact or the discrete R2, weights uniform in
//                 weight or in angle space (r2_emoa.hpp)
//   bc_selection  bc_spx, bc_rex: BC (default), or the paper's BF and BA
//   mads_select, mads_poll, mads_search, mads_cache
//                 dmulti_mads: the incumbent by spread or first, the poll
//                 complete or opportunistic, the speculative search or none,
//                 the cache of evaluated points on (the default) or off
//                 (task 15, §8), or force: on a stochastic problem as well
//   constraint_mode
//                 minimize()'s, for a campaign's algorithm entry: none lets the
//                 core rank by the objectives only (task 15, §5); no core has it
//   scalarization, local, sub_plan, tch_weights, sqp_line_search,
//   boost_scalarization, polish
//                 the methods of task 9 (include/mootation/scalar/):
//                 no core has them, every core reports them ignored
//   theta_ties    theta_dea: equal F_j in one cluster ordered by slot (slot, the
//                 default: TDEA-1) or both theta-optimal, the letter of
//                 Definition 7 (letter)
//   hv_algo       sms_emoa, mo_cma_es: the exact contributions' hypervolumes by
//                 WFG (auto, the default, and wfg) or by box decomposition
//                 (box; hv_box.hpp)
//   hv_contrib    sms_emoa, mo_cma_es: the exact contributions at 3 and 4
//                 objectives by HVC3D / HVC4D (hvc, the default; hvc.hpp) or by
//                 WFG (wfg); above hv_exact_max_m the race (race, the default)
//                 or Monte-Carlo shared out equally (mc)
//   pm_literal    edv: p_m = 1/pop_size, the paper's letter (on, the
//                 default) or 1/n_vars (off; EDV-1)
//   flag1, flag2  naemo: polynomial mutation after SBX (flag1) or after DE
//                 (flag2), off by default; the paper sets flag1 on for DTLZ3
//                 and flag2 on for DTLZ1 (NAEMO-9)
//   fitness_reading
//                 irea: Eq.7 with its arguments swapped and the smallest F
//                 kept (swap, the default) or IBEA's form, the largest kept
//                 (ibea; IREA-1)
//   extreme_weights
//                 moead_ds: the ASF weights of Eq.9's extreme points, as in
//                 NSGA-III (nsga3, the default; DDS-6) or the letter
//                 (literal; DDS-8)
//   slot_exclusive aprd: a subregion's slots may repeat an individual (off,
//                 the default; APRD-4) or take distinct ones (on; APRD-11)
//   nm_coefficients, lm_gauge, eki_init, eki_perturb
//                 the single-objective solvers of task 19 (scalar/scalar.hpp):
//                 Nelder-Mead's coefficients, lm's step off a gauge basis,
//                 eki's initial ensemble and perturbed data; no core has them
//   profiles      lm: the profiles of its answer (off, the default; all; list,
//                 the parameters of the JSON knob profile_params; task 28,
//                 §28.4, scalar.hpp LOCAL-10); lm_rank (off, the default; on:
//                 the Jacobian's rank at its answer, PRF-6)
//   lm_block_sample, lm_block_reweight
//                 lm: its residuals on a random subsample of the residual
//                 blocks (off, the default; frac; count) and their weight
//                 (on, the default; off; task 28, §28.1, scalar.hpp LOCAL-11)
//   edv_tournament
//                 edv: the binary tournament over EA by the Eq.4 fitness
//                 (fitness, the default) or at random, as jMetal's among
//                 non-dominated solutions (random; EDV-5)
//   kpcm_pm       maoea_iamd: KPCM in place of the polynomial mutation (off,
//                 the default) or after SBX + PM, as PlatEMO's GA (on; IAMD-1)
//   min_sym       the strategies' minima log (task 19, S5; strategy.hpp
//                 STRAT-9): minima equal but for the problem's symmetries
//                 are one
//   sym           the single-objective population methods (task 19, §19.2.2;
//                 scalar/symmetry.hpp): the points they combine as they are,
//                 canonical or aligned to each other; no core has it
//   cv_rule       maoea_iamd: CV by the angle clusters only (angle, the
//                 default) or by [32]'s line-fit rule, with the paper's mean
//                 square error (lmea) or PlatEMO's error (platemo; IAMD-2)
//   cv_norm       maoea_iamd: the classification normalized by the whole
//                 population (population, the default) or by its
//                 non-dominated members, as PlatEMO (nondominated; IAMD-3)
//   nadir_source  moead_ds: z_nad of Eq.10 from the hyperplane intercepts
//                 (intercepts, the default) or the maximum over an archive
//                 of the run's non-dominated vectors (archive; DDS-9)
//   drs_guard     moead_ds: the extreme points from the whole set (off, the
//                 default) or among the points no other alpha-dominates, for
//                 the hyperplane (normalize) or for Q (extreme; DDS-10)
//   clia_norm     clia: clustering on raw objectives (raw, the default) or
//                 normalized as PlatEMO's CLIA (intercepts; CLIA-8)
//   clia_rpil     clia: reference point incremental learning on (the
//                 default) or off, as PlatEMO's disable_flag (CLIA-9)
//   gng_ties      dea_gng: argmin c_j ties to the first index (first, the
//                 default; GNG-9) or at random, as PlatEMO (random; GNG-11)
//   arv_linkage   maoeaarv: the hierarchical clustering's linkage, single
//                 (the default), average or complete (ARV-2)
//   aprd_pbi      aprd: PBI in the canonical form (canonical, the default;
//                 APRD-10) or as Eq.7-8 print it (printed; APRD-12)
//   rd_ideal      rd_emo: z* the running ideal (running, the default; RDE-3)
//                 or the origin, as §4.1 (origin; RDE-9)
//   if_range      if_maoea: the normalization range over the pool at hand
//                 (pool, the default; §2.3-A) or Alg.1's persistent one (alg1;
//                 IF-MaOEA-12)
//   nrv_archive   nrv_moea: the archive's epsilon management as assumed
//                 (letter, the default) or as PlatEMO's code (platemo; NRV-3)
//   nrv_pool      nrv_moea: the selection pool P u Q (letter, the default) or
//                 with the archive, as PlatEMO's code (platemo; NRV-4)
//   isde_directions  isde_rd: K honoured exactly (exact, the default; ISDE-11)
//                 or rounded up to the Das-Dennis lattice (lattice; ISDE-2)
// Numeric knobs of one algorithm each: step_share and F_spread (emyo_c: the
// clamp of the difference vector as a share of the range, and the spread of
// its factor F), the knobs that test its mechanism (emyo_c.hpp).
inline const std::vector<std::pair<std::string, std::vector<std::string>>>& text_knobs() {
    static const std::vector<std::pair<std::string, std::vector<std::string>>> v = {
        {"bound_repair", {"clip", "reflect", "random", "midpoint", "resample", "wrap", "native", "r_reflect"}},
        {"crossover",    {"sbx", "uniform", "blx_alpha", "spx", "rex", "undx", "pcx", "de",
                          "de_pbest", "portfolio", "none"}},
        {"mutation",     {"polynomial", "gaussian", "cauchy", "uniform_reset", "mixture",
                          "mixture_cauchy", "none"}},
        {"crowding_space", {"objectives", "decision"}},
        {"sbx_bounds",   {"bounded", "clip"}},
        {"dms_init",     {"line", "single", "random"}},
        {"dms_poll",     {"first", "random"}},
        {"dms_cache",    {"off", "on", "force"}},
        {"paes_cache",   {"off", "on", "force"}},
        {"de_adapt",     {"none", "shade"}},
        {"de_base",      {"rand1", "current1", "current_to_pbest1"}},
        {"de_index",     {"wor", "wr", "wpr"}},
        {"de_adapt_weight", {"equal", "contribution"}},
        {"de_archive",   {"yes", "no"}},
        {"portfolio",    {"sbx", "uniform", "blx_alpha", "spx", "rex", "undx", "pcx", "de",
                          "de_pbest"}},
        {"portfolio_credit", {"uniform", "borg"}},
        {"sa_energy",    {"cmb", "eps", "dom", "tch"}},
        {"sa_step",      {"mix", "laplace", "de", "sbx", "adaptive"}},
        {"sa_weights",   {"psa", "fixed"}},
        {"sa_tch_accept", {"weighted_sum", "chebyshev"}},
        {"coords",       {"axis", "pca", "pca_nd", "randrot"}},
        {"survival",     {"greedy", "stochastic"}},
        {"inner_archive", {"off", "nd"}},
        {"bin_crossover", {"uniform", "none"}},
        {"mating",       {"tournament", "each"}},
        {"smpso_preset", {"jmetal", "platemo", "fair", "omopso"}},
        {"chi_mode", {"signed", "abs", "none"}},
        {"turbulence", {"every_k", "prob", "thirds", "off"}},
        {"r_per_dim", {"no", "yes"}},
        {"archive_prune", {"one_by_one", "one_shot"}},
        {"leader_select", {"crowding_tournament", "random"}},
        {"leader_offer", {"all", "improved"}},
        {"r2_mode",      {"exact", "discrete"}},
        {"r2_space",     {"weight", "angle"}},
        {"bc_selection", {"bc", "bf", "ba"}},
        {"mads_select",  {"spread", "first"}},
        {"mads_poll",    {"complete", "opportunistic"}},
        {"mads_search",  {"speculative", "none"}},
        {"mads_cache",   {"off", "on", "force"}},
        {"cache_check",  {"off", "on"}},
        {"boost_scalarization", {"eps", "minmax"}},
        {"scalarization", {"eps", "tch", "nbi", "nnc", "ps"}},
        {"constraint_mode", {"feasibility", "eps_level", "none"}},
        {"local",        {"sqp", "nm", "cmaes"}},
        {"sub_plan",     {"grid", "laumanns", "gap"}},
        {"tch_weights",  {"inverse", "lattice"}},
        {"sqp_line_search", {"stop", "accept", "powell"}},
        {"theta_ties",   {"slot", "letter"}},
        {"k_share",      {"pp", "dp"}},
        {"hv_algo",      {"auto", "wfg", "box"}},
        {"hv_contrib",   {"iwfg", "hvc", "wfg", "race", "mc"}},
        {"polish",       {"off", "sqp", "nm"}},
        {"lm_loss",      {"linear", "huber", "cauchy"}},
        {"pso_topology", {"ring", "global"}},
        {"pso_v0",       {"random", "zero"}},
        {"pm_literal",   {"on", "off"}},
        {"flag1",        {"off", "on"}},
        {"flag2",        {"off", "on"}},
        {"fitness_reading", {"ibea", "swap"}},
        {"extreme_weights", {"nsga3", "literal"}},
        {"slot_exclusive", {"off", "on"}},
        {"nm_coefficients", {"adaptive", "standard"}},
        {"lm_gauge",     {"off", "on"}},
        {"lm_failed",    {"stop", "refuse"}},
        {"lm_geodesic",  {"off", "on"}},
        {"cma_margin",   {"off", "on"}},
        {"lm_varpro",    {"off", "on", "kaufman"}},
        {"profiles",     {"off", "all", "list"}},
        {"lm_block_sample", {"off", "frac", "count"}},
        {"lm_block_reweight", {"on", "off"}},
        {"lm_rank",      {"off", "on"}},
        {"eki_init",     {"around", "sobol", "lhs"}},
        {"eki_perturb",  {"yes", "no"}},
        {"kpcm_pm",      {"off", "on"}},
        {"edv_tournament", {"fitness", "random"}},
        {"cma_weights",  {"active", "positive"}},
        {"cma_cmu",      {"tutorial2016", "hansen2009"}},
        {"cma_stop",     {"spread", "h09"}},
        {"cma_stagnation", {"h09", "either", "off", "cmaes_m"}},
        {"cma_tolfun",   {"h09", "cmaes_m"}},
        {"start_points", {"sobol", "lhs", "uniform", "halton_rand", "sobol_owen"}},
        {"cma_bounds",   {"penalty", "none"}},
        {"ils_accept",   {"better", "rw", "restart", "lsmc"}},
        {"memetic_pick", {"best", "spread"}},
        {"keep_points",  {"all", "best"}},
        {"sym",          {"off", "canon", "align"}},
        {"cv_rule",      {"angle", "lmea", "platemo"}},
        {"cv_norm",      {"population", "nondominated"}},
        {"nadir_source", {"intercepts", "archive"}},
        {"drs_guard",    {"off", "normalize", "extreme"}},
        {"clia_norm",    {"raw", "intercepts"}},
        {"clia_rpil",    {"on", "off"}},
        {"gng_ties",     {"first", "random"}},
        {"arv_linkage",  {"single", "average", "complete"}},
        {"min_sym",      {"off", "canon", "align"}},
        {"aprd_pbi",     {"canonical", "printed"}},
        {"rd_ideal",     {"running", "origin"}},
        {"if_range",     {"pool", "alg1"}},
        {"nrv_archive",  {"letter", "platemo"}},
        {"nrv_pool",     {"letter", "platemo"}},
        {"isde_directions", {"exact", "lattice"}},
    };
    return v;
}

// The words a text knob takes, or nullptr for a name that is not one.
inline const std::vector<std::string>* text_knob_words(const std::string& name) {
    for (const auto& kv : text_knobs())
        if (kv.first == name) return &kv.second;
    return nullptr;
}

// Text knobs that take a comma-separated LIST of their words.
inline bool is_list_knob(const std::string& name) { return name == "portfolio"; }

// Knobs whose value is a solver (task 18, stage 3; scalar/strategy.hpp, THE
// INNER SOLVER): a table {solver = name, its knobs ...}, which a caller hands
// to the library as the table's canonical JSON text.
inline const std::vector<std::string>& solver_knobs()
{
    static const std::vector<std::string> v{"inner", "local_solver"};
    return v;
}

// Knobs whose value is a JSON array (task 19, §19.6): data_continuation's
// stages and pap's members, which a caller hands to the library as the
// array's canonical JSON text (keys sorted, no spaces), as a solver table.
inline const std::vector<std::string>& json_knobs()
{
    static const std::vector<std::string> v{"dc_stages", "pap_members", "profile_params"};
    return v;
}

// The text knobs a core takes through set_word (above, is_core_param).
inline bool is_core_word(const std::string& name)
{
    for (const char* k : {"de_adapt", "de_adapt_weight", "de_archive", "de_base", "de_index", "portfolio",
                          "portfolio_credit", "sa_energy", "sa_step", "sa_weights",
                          "sa_tch_accept", "coords", "survival", "inner_archive",
                          "bin_crossover", "mating", "smpso_preset", "chi_mode", "turbulence",
                          "r_per_dim", "archive_prune", "leader_select", "leader_offer", "r2_mode", "r2_space",
                          "bc_selection", "mads_select", "mads_poll", "mads_search", "mads_cache", "cache_check",
                          "dms_cache", "paes_cache", "boost_scalarization",
                          "scalarization",
                          "local", "sub_plan", "tch_weights", "sqp_line_search", "polish", "hv_algo",
                          "hv_contrib", "theta_ties", "k_share", "lm_loss", "pso_topology", "pso_v0",
                          "pm_literal", "flag1", "flag2", "fitness_reading", "extreme_weights", "slot_exclusive",
                          "nm_coefficients", "lm_gauge", "eki_init", "eki_perturb", "kpcm_pm", "edv_tournament",
                          "lm_failed", "lm_geodesic", "cma_margin", "lm_varpro",
                          "profiles", "lm_block_sample", "lm_block_reweight", "lm_rank",
                          "cma_weights", "cma_cmu", "cma_stop", "cma_stagnation", "cma_tolfun", "start_points",
                          "cma_bounds", "ils_accept",
                          "memetic_pick", "keep_points", "sym",
                          "cv_rule", "cv_norm",
                          "nadir_source",
                          "drs_guard",
                          "clia_norm", "clia_rpil", "gng_ties", "arv_linkage", "min_sym", "aprd_pbi", "rd_ideal",
                          "if_range", "nrv_archive", "nrv_pool", "isde_directions"})
        if (name == k) return true;
    return false;
}

// Is `value` a valid value of the text knob `name` (one word, or for a list
// knob a comma-separated list of them)?
inline bool text_knob_accepts(const std::string& name, const std::string& value)
{
    const auto* words = text_knob_words(name);
    if (!words) return false;
    auto one = [&](const std::string& w) {
        return std::find(words->begin(), words->end(), w) != words->end();
    };
    if (!is_list_knob(name)) return one(value);
    std::size_t a = 0;
    while (a <= value.size()) {
        const std::size_t b = (std::min)(value.find(',', a), value.size());
        std::size_t x = a, y = b;                       // the item without spaces
        while (x < y && std::isspace(static_cast<unsigned char>(value[x]))) ++x;
        while (y > x && std::isspace(static_cast<unsigned char>(value[y - 1]))) --y;
        if (!one(value.substr(x, y - x))) return false;
        a = b + 1;
    }
    return true;
}

// The cores that cannot run with one objective (task 18, supplement 1, §5):
// their reason, or nullptr. One list here, the cores' files untouched; the
// reasons from reading each core at M = 1 (task 18's report, §2.2).
inline const char* single_objective_refusal(const std::string& algorithm)
{
    static const char* lattice =
        "its reference directions come from a simplex lattice (das_dennis::generate_exact), which at "
        "M = 1 is a single point and cannot give pop_size directions";
    static const std::pair<const char*, const char*> list[] = {
        {"nsga3", lattice},     {"a_nsga3", lattice},   {"theta_dea", lattice}, {"moead", lattice},
        {"moead_de", lattice},  {"moead_dra", lattice}, {"moead_dd", lattice},  {"moead_awa", lattice},
        {"adaw", lattice},      {"mombi2", lattice},    {"irea", lattice},      {"edv", lattice},
        {"rvea", lattice},      {"rvea_star", lattice}, {"mbra", lattice},      {"srv", lattice},
        {"srv_nsga3", lattice}, {"ctaea", lattice},
        {"rd_emo", "at M = 1 its lattice gives one reference direction, which has no neighbours, and "
                   "the core reads the first of the empty list of them"},
        {"r2ibea", "its draw of a weight vector reads x[M - 2], which at M = 1 is x[-1]"},
        {"if_maoea", "it grows its lattice until it holds more than pop_size points, and at M = 1 the "
                     "lattice keeps one point, so the loop does not end"},
        {"r2_emoa", "it grows its lattice of weights until it holds as many vectors as it asks for, and "
                    "at M = 1 the lattice keeps one vector, so the loop does not end"},
    };
    for (const auto& e : list)
        if (algorithm == e.first) return e.second;
    return nullptr;
}

struct Settings {
    // ── the run ──────────────────────────────────────────────────────────
    std::string algorithm = "nsga2";
    int         pop_size  = 100;
    // What a run does with a pop_size the algorithm does not take (task 34.2;
    // run_core.hpp, RunConfig::pop_size_mode): "exact" (the default) refuses
    // it, as before; "nearest" runs with the nearest size the algorithm takes
    // (a Das-Dennis lattice size, a multiple of M2M's K, ...), the smaller of
    // two equally near. The size taken is Result::pop_size_used and the
    // entry pop_size_used of Result::settings; max_evaluations stays as given.
    std::string pop_size_mode = "exact";
    int         max_gen   = 250;
    // Evaluation budget. 0 = run max_gen steps; > 0 = step until this many
    // evaluations have been spent (setup included), and max_gen is ignored.
    // A step is not a generation of pop_size evaluations for every core —
    // NIMMO evaluates one offspring per step, MOEA/D-DRA and -AWA a fifth of
    // the population, LIS/LCS N − K_old + K_new — so a budget in steps is not
    // a budget. Checked between steps: a generational core overshoots by less
    // than one step.
    int         max_evaluations = 0;
    unsigned    seed      = 0;
    // Local search of the population's members between the algorithm's
    // steps (task 34.1; member_search.hpp, MLS-1 ... MLS-11): "off" (the
    // default, even where run() or Session is given a hook) | "lamarck" (the
    // improved point replaces the member) | "baldwin" (the member keeps its
    // variables and takes the improved point's values). On, the hook is
    // called on ceil(ls_share x pop_size) members picked by ls_pick (spread |
    // random | objective | feasible | weighted) after every ls_every-th step,
    // the point taken by ls_accept (dominates: a Pareto improvement |
    // nondominated: one the member does not dominate; task 34.3); its
    // declared costs count in max_evaluations, and Result::settings says
    // ls_calls, ls_accepted, ls_cost and used.
    std::string local_search = "off";
    int         ls_every = 1;
    double      ls_share = 0.1;
    std::string ls_pick  = "spread";
    std::string ls_accept = "dominates";

    // ── the problem ──────────────────────────────────────────────────────
    std::vector<double> lower;          // one entry per variable
    std::vector<double> upper;
    int                 n_objs = 2;
    int                 n_cons = 0;     // constraint values per individual
    ConstraintMode      constraints = ConstraintMode::NONE;  // see constraint_mode.hpp

    // ── warm start ───────────────────────────────────────────────────────
    // Path to a population written by save_population (or by the Python or
    // TOML layers — one format). Empty means a fresh random start.
    //
    // Seeding costs ZERO function evaluations: the objectives come out of the
    // file, not out of the evaluator. What it is not is a checkpoint — no RNG
    // position and no per-algorithm state are stored, so a resumed run does not
    // reproduce what the uninterrupted one would have done. It starts from the
    // same place, which is the part that costs money to recompute.
    std::string  seed_population;
    SizeMismatch on_size_mismatch = SizeMismatch::Error;

    // ── optional algorithm knobs (empty = keep the paper default) ────────
    std::map<std::string, double> params;
    std::map<std::string, std::string> text_params;   // text_knobs()

    int n_vars() const { return static_cast<int>(lower.size()); }

    // Convenience for the common "same box for every variable" case.
    void set_box(int n_vars_, double lo, double hi) {
        lower.assign(static_cast<std::size_t>(n_vars_), lo);
        upper.assign(static_cast<std::size_t>(n_vars_), hi);
    }

    // Throws std::invalid_argument with a message naming the offending field.
    void validate() const {
        auto bad = [](const std::string& m) {
            throw std::invalid_argument("mootation::Settings: " + m);
        };
        if (algorithm.empty())        bad("algorithm is empty");
        if (pop_size < 2)             bad("pop_size must be >= 2, got " + std::to_string(pop_size));
        if (pop_size_mode != "exact" && pop_size_mode != "nearest")
            bad("pop_size_mode must be exact or nearest, got '" + pop_size_mode + "'");
        if (max_gen < 0)              bad("max_gen must be >= 0, got " + std::to_string(max_gen));
        if (max_evaluations < 0)      bad("max_evaluations must be >= 0, got " + std::to_string(max_evaluations));
        if (local_search != "off" && local_search != "lamarck" && local_search != "baldwin")
            bad("local_search must be off, lamarck or baldwin, got '" + local_search + "'");
        if (ls_every < 1)             bad("ls_every must be >= 1, got " + std::to_string(ls_every));
        if (!(ls_share > 0.0 && ls_share <= 1.0))
            bad("ls_share must be in (0, 1], got " + std::to_string(ls_share));
        if (ls_pick != "spread" && ls_pick != "random" && ls_pick != "objective" && ls_pick != "feasible" &&
                ls_pick != "weighted")
            bad("ls_pick must be spread, random, objective, feasible or weighted, got '" + ls_pick + "'");
        if (ls_accept != "dominates" && ls_accept != "nondominated")
            bad("ls_accept must be dominates or nondominated, got '" + ls_accept + "'");
        if (lower.empty())            bad("lower/upper are empty — no decision variables");
        if (lower.size() != upper.size())
            bad("lower.size()=" + std::to_string(lower.size()) +
                " != upper.size()=" + std::to_string(upper.size()));
        for (std::size_t i = 0; i < lower.size(); ++i)
            if (!(lower[i] < upper[i]))
                bad("lower[" + std::to_string(i) + "]=" + std::to_string(lower[i]) +
                    " must be < upper[" + std::to_string(i) + "]=" + std::to_string(upper[i]));
        if (n_objs < 1)               bad("n_objs must be >= 1, got " + std::to_string(n_objs));
        if (n_objs == 1)
            if (const char* why = single_objective_refusal(algorithm))
                bad(algorithm + " needs n_objs >= 2: " + why);
        if (n_cons < 0)               bad("n_cons must be >= 0, got " + std::to_string(n_cons));
        if (constraints != ConstraintMode::NONE && n_cons == 0)
            bad("constraints is enabled but n_cons = 0 — there is nothing to constrain");
        for (const auto& kv : params) {
            const auto& kn = knob_names();
            if (std::find(kn.begin(), kn.end(), kv.first) == kn.end())
                bad("unknown knob '" + kv.first + "' in params");
        }
        for (const auto& kv : text_params) {
            const auto* words = text_knob_words(kv.first);
            if (!words) bad("unknown text knob '" + kv.first + "'");
            if (!text_knob_accepts(kv.first, kv.second))
                bad(kv.first + " = '" + kv.second + "' is not one of its values");
        }
    }

    static Settings from_file(const std::string& path);
    static Settings from_string(const std::string& text,
                                const std::string& origin = "<string>");
    std::string     to_string() const;
    void            to_file(const std::string& path) const;
};

// ── parsing helpers (internal) ───────────────────────────────────────────────
namespace detail {

inline std::string trim(const std::string& s) {
    std::size_t a = 0, b = s.size();
    while (a < b && std::isspace(static_cast<unsigned char>(s[a]))) ++a;
    while (b > a && std::isspace(static_cast<unsigned char>(s[b - 1]))) --b;
    return s.substr(a, b - a);
}

inline std::vector<double> parse_list(const std::string& v, const std::string& where) {
    std::vector<double> out;
    std::stringstream ss(v);
    std::string item;
    while (std::getline(ss, item, ',')) {
        std::string t = trim(item);
        if (t.empty()) continue;
        try {
            std::size_t used = 0;
            double d = std::stod(t, &used);
            if (used != t.size())
                throw std::invalid_argument("trailing characters");
            out.push_back(d);
        } catch (const std::exception&) {
            throw std::invalid_argument(where + ": '" + t + "' is not a number");
        }
    }
    if (out.empty())
        throw std::invalid_argument(where + ": empty list");
    return out;
}

inline double parse_num(const std::string& v, const std::string& where) {
    auto l = parse_list(v, where);
    if (l.size() != 1)
        throw std::invalid_argument(where + ": expected one number, got " +
                                    std::to_string(l.size()));
    return l[0];
}

inline int parse_int(const std::string& v, const std::string& where) {
    double d = parse_num(v, where);
    if (d != static_cast<double>(static_cast<long long>(d)))
        throw std::invalid_argument(where + ": expected an integer, got " + v);
    return static_cast<int>(d);
}

inline ConstraintMode parse_constraints(const std::string& v, const std::string& where) {
    std::string t;
    for (char c : trim(v)) t += static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    if (t == "none")           return ConstraintMode::NONE;
    if (t == "feasibility")    return ConstraintMode::FEASIBILITY;
    if (t == "cdp")            return ConstraintMode::CDP;
    if (t == "eps_constraint") return ConstraintMode::EPS_CONSTRAINT;
    throw std::invalid_argument(where + ": constraints must be "
                                "none|feasibility|cdp|eps_constraint, got '" + v + "'");
}

inline SizeMismatch parse_size_mismatch(const std::string& v, const std::string& where) {
    std::string t;
    for (char c : trim(v)) t += static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    if (t == "error")    return SizeMismatch::Error;
    if (t == "truncate") return SizeMismatch::Truncate;
    if (t == "pad")      return SizeMismatch::Pad;
    throw std::invalid_argument(where + ": on_size_mismatch must be "
                                "error|truncate|pad, got '" + v + "'");
}

inline const char* size_mismatch_name(SizeMismatch m) {
    switch (m) {
        case SizeMismatch::Truncate: return "truncate";
        case SizeMismatch::Pad:      return "pad";
        default:                     return "error";
    }
}

inline const char* constraints_name(ConstraintMode m) {
    switch (m) {
        case ConstraintMode::FEASIBILITY: return "feasibility";
        case ConstraintMode::CDP:         return "cdp";
        case ConstraintMode::EPS_CONSTRAINT: return "eps_constraint";
        default:                          return "none";
    }
}

} // namespace detail

inline Settings Settings::from_string(const std::string& text, const std::string& origin) {
    Settings s;
    std::optional<int> n_vars_decl;
    std::istringstream in(text);
    std::string line;
    int lineno = 0;

    while (std::getline(in, line)) {
        ++lineno;
        // Strip comments. Nothing in this format quotes '#' or ';', so a plain
        // scan is exact rather than merely convenient.
        std::size_t cut = line.find_first_of("#;");
        if (cut != std::string::npos) line = line.substr(0, cut);
        line = detail::trim(line);
        if (line.empty()) continue;

        std::size_t eq = line.find('=');
        const std::string where =
            origin + ":" + std::to_string(lineno);
        if (eq == std::string::npos)
            throw std::invalid_argument(where + ": expected 'key = value', got '" + line + "'");

        std::string key = detail::trim(line.substr(0, eq));
        std::string val = detail::trim(line.substr(eq + 1));
        if (key.empty())
            throw std::invalid_argument(where + ": empty key");
        if (val.empty())
            throw std::invalid_argument(where + ": empty value for '" + key + "'");

        const std::string w = where + " (" + key + ")";
        if      (key == "algorithm")   s.algorithm = val;
        else if (key == "pop_size")    s.pop_size  = detail::parse_int(val, w);
        else if (key == "pop_size_mode") s.pop_size_mode = val;   // validate() checks it
        else if (key == "max_gen")     s.max_gen   = detail::parse_int(val, w);
        else if (key == "max_evaluations") s.max_evaluations = detail::parse_int(val, w);
        else if (key == "seed")        s.seed      = static_cast<unsigned>(detail::parse_int(val, w));
        else if (key == "local_search") s.local_search = val;      // validate() checks it
        else if (key == "ls_every")    s.ls_every  = detail::parse_int(val, w);
        else if (key == "ls_share")    s.ls_share  = detail::parse_num(val, w);
        else if (key == "ls_pick")     s.ls_pick   = val;           // validate() checks it
        else if (key == "ls_accept")   s.ls_accept = val;           // validate() checks it
        else if (key == "n_objs")      s.n_objs    = detail::parse_int(val, w);
        else if (key == "n_cons")      s.n_cons    = detail::parse_int(val, w);
        else if (key == "n_vars")      n_vars_decl = detail::parse_int(val, w);
        else if (key == "lower")       s.lower     = detail::parse_list(val, w);
        else if (key == "upper")       s.upper     = detail::parse_list(val, w);
        else if (key == "constraints") s.constraints = detail::parse_constraints(val, w);
        // Taken verbatim, not parsed as a number or a list: it is a path, and
        // on Windows it will contain backslashes, spaces and a drive letter.
        else if (key == "seed_population")   s.seed_population   = val;
        else if (key == "on_size_mismatch")  s.on_size_mismatch  =
                                                 detail::parse_size_mismatch(val, w);
        else if (const auto* words = text_knob_words(key)) {
            if (!text_knob_accepts(key, val)) {
                std::string all;
                for (const auto& w2 : *words) all += (all.empty() ? "" : ", ") + w2;
                throw std::invalid_argument(where + ": " + key + " = '" + val +
                                            "' is not one of: " + all);
            }
            s.text_params[key] = val;
        }
        else {
            const auto& kn = knob_names();
            if (std::find(kn.begin(), kn.end(), key) == kn.end())
                throw std::invalid_argument(
                    where + ": unknown key '" + key + "'. Known keys: algorithm, "
                    "pop_size, pop_size_mode, max_gen, max_evaluations, seed, local_search, ls_every, ls_share, "
                    "ls_pick, ls_accept, n_vars, n_objs, n_cons, lower, upper, "
                    "constraints, seed_population, on_size_mismatch, and the knobs "
                    "listed in knob_names()");
            s.params[key] = detail::parse_num(val, w);
        }
    }

    // A scalar bound broadcasts to n_vars. This is the only implicit step in
    // the format, and it needs n_vars to be known.
    auto broadcast = [&](std::vector<double>& v, const char* name) {
        if (v.size() == 1 && n_vars_decl && *n_vars_decl > 1) {
            // The scalar is copied out FIRST. v.assign(n, v[0]) passes a
            // reference into the vector being assigned, and assign() is not
            // required to tolerate an argument that aliases its own storage:
            // libstdc++ and MSVC happen to survive it, libc++ destroys the
            // element before reading it and every bound comes back 0. That is
            // how `lower = 0 / upper = 1` turned into `0 must be < 0` on arm64
            // macOS while passing everywhere else.
            const double scalar = v[0];
            v.assign(static_cast<std::size_t>(*n_vars_decl), scalar);
        }
        else if (n_vars_decl && static_cast<int>(v.size()) != *n_vars_decl && v.size() != 1)
            throw std::invalid_argument(
                std::string(origin) + ": " + name + " has " + std::to_string(v.size()) +
                " entries but n_vars = " + std::to_string(*n_vars_decl));
    };
    broadcast(s.lower, "lower");
    broadcast(s.upper, "upper");

    if (n_vars_decl && s.lower.empty() && s.upper.empty())
        throw std::invalid_argument(
            std::string(origin) + ": n_vars given but neither lower nor upper");

    s.validate();
    return s;
}

inline Settings Settings::from_file(const std::string& path) {
    std::ifstream f(path);
    if (!f)
        throw std::runtime_error("mootation::Settings::from_file: cannot open '" + path + "'");
    std::stringstream buf;
    buf << f.rdbuf();
    return from_string(buf.str(), path);
}

inline std::string Settings::to_string() const {
    std::ostringstream o;
    auto list = [&](const std::vector<double>& v) {
        for (std::size_t i = 0; i < v.size(); ++i) {
            if (i) o << ", ";
            o << v[i];
        }
    };
    o << "# mootation settings\n";
    o << "algorithm   = " << algorithm << "\n";
    o << "pop_size    = " << pop_size  << "\n";
    // only when not the default: the text of an exact run stays as it was
    if (pop_size_mode != "exact")
        o << "pop_size_mode = " << pop_size_mode << "\n";
    o << "max_gen     = " << max_gen   << "\n";
    if (max_evaluations > 0)
        o << "max_evaluations = " << max_evaluations << "\n";
    o << "seed        = " << seed      << "\n";
    // each only when not the default: the text of a run without it stays as it was
    if (local_search != "off") o << "local_search = " << local_search << "\n";
    if (ls_every != 1)         o << "ls_every = " << ls_every << "\n";
    if (ls_share != 0.1) {
        std::ostringstream v;
        v.precision(17);
        v << ls_share;
        o << "ls_share = " << v.str() << "\n";
    }
    if (ls_pick != "spread")   o << "ls_pick = " << ls_pick << "\n";
    if (ls_accept != "dominates") o << "ls_accept = " << ls_accept << "\n";
    o << "n_objs      = " << n_objs    << "\n";
    o << "n_cons      = " << n_cons    << "\n";
    o << "constraints = " << detail::constraints_name(constraints) << "\n";
    o << "lower       = "; list(lower); o << "\n";
    o << "upper       = "; list(upper); o << "\n";
    // Written only when set: a `seed_population =` with nothing after it is not
    // a valid line to read back, and an empty path is the default anyway.
    if (!seed_population.empty()) {
        o << "seed_population  = " << seed_population << "\n";
        o << "on_size_mismatch = " << detail::size_mismatch_name(on_size_mismatch) << "\n";
    }
    if (!params.empty() || !text_params.empty()) {
        o << "\n# algorithm knobs\n";
        for (const auto& kv : params)
            o << kv.first << " = " << kv.second << "\n";
        for (const auto& kv : text_params)
            o << kv.first << " = " << kv.second << "\n";
    }
    return o.str();
}

inline void Settings::to_file(const std::string& path) const {
    std::ofstream f(path);
    if (!f)
        throw std::runtime_error("mootation::Settings::to_file: cannot open '" + path + "'");
    f << to_string();
    if (!f)
        throw std::runtime_error("mootation::Settings::to_file: write failed for '" + path + "'");
}

} // namespace mootation
