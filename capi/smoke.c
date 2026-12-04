/* SPDX-License-Identifier: Apache-2.0
 *
 * A C consumer of the C ABI, compiled as C99. Its job is twofold: prove the
 * ask/tell loop works through the ABI, and prove capi.h is really C — a
 * `std::` or a default argument that crept into the header fails here rather
 * than in someone else's project.
 *
 * The "simulator" is ZDT1 written out by hand. Nothing below ever tells
 * MOOtation what the problem is; it only ever sees numbers.
 */

#include <math.h>
#include <stdio.h>
#include <stdlib.h>

#include "mootation/capi.h"

#define N_VARS 10
#define N_OBJS 2

static void simulate(const double* x, double* f) {
    double g = 0.0;
    int i;
    for (i = 1; i < N_VARS; ++i) g += x[i];
    g = 1.0 + 9.0 * g / (double)(N_VARS - 1);
    f[0] = x[0];
    f[1] = g * (1.0 - sqrt(f[0] / g));
}

static int fail(const char* what, moo_session* s) {
    const char* e = moo_last_error(s);
    fprintf(stderr, "FAILED: %s%s%s\n", what, e ? " — " : "", e ? e : "");
    if (s) moo_close(s);
    return 1;
}

/* The ask/tell loop to the end of the run: 0, or negative on an error. */
static int run_out(moo_session* s) {
    int n = moo_ask_count(s), i;
    double *x = NULL, *f = NULL;
    while (n > 0) {
        double* nx = (double*)realloc(x, (size_t)n * N_VARS * sizeof(double));
        double* nf = (double*)realloc(f, (size_t)n * N_OBJS * sizeof(double));
        if (!nx || !nf) { free(nx ? nx : x); free(nf ? nf : f); return -1; }
        x = nx; f = nf;
        if (moo_ask(s, x, n * N_VARS) != n) { n = -1; break; }
        for (i = 0; i < n; ++i) simulate(&x[i * N_VARS], &f[i * N_OBJS]);
        n = moo_tell(s, f, n * N_OBJS, NULL, 0);
    }
    free(x); free(f);
    return n;
}

int main(void) {
    static const char* kSettings =
        "algorithm = nsga2\n"
        "pop_size  = 40\n"
        "max_gen   = 40\n"
        "seed      = 7\n"
        "n_vars    = 10\n"
        "n_objs    = 2\n"
        "lower     = 0\n"
        "upper     = 1\n";

    moo_session* s;
    int n, nv, no, i, batches = 0, evaluated = 0, count;
    double *x = NULL, *f = NULL, *rx = NULL, *rf = NULL, *rcv = NULL;
    double best = 1e300;

    printf("MOOtation %s, %d algorithms\n", moo_version_string(),
           moo_algorithm_count());
    if (moo_algorithm_count() != 76) return fail("expected 76 algorithms", NULL);
    if (moo_algorithm_name(0) == NULL) return fail("algorithm_name(0)", NULL);
    if (moo_algorithm_name(-1) != NULL || moo_algorithm_name(99999) != NULL)
        return fail("algorithm_name must reject an out-of-range index", NULL);

    /* A bad configuration must come back as an error, not a crash. */
    if (moo_open("algorithm = no_such_algorithm\nn_vars = 2\nlower = 0\nupper = 1\n") != NULL)
        return fail("an unknown algorithm should not open", NULL);
    if (moo_open("this is not a settings file") != NULL)
        return fail("malformed settings should not open", NULL);
    if (moo_last_error(NULL) == NULL)
        return fail("a failed open must leave a message", NULL);

    s = moo_open(kSettings);
    if (!s) return fail("moo_open", NULL);

    nv = moo_n_vars(s);
    no = moo_n_objs(s);
    if (nv != N_VARS || no != N_OBJS) return fail("unexpected shape", s);

    n = moo_ask_count(s);
    if (n < 0) return fail("moo_ask_count", s);

    x = (double*)malloc((size_t)n * (size_t)nv * sizeof(double));
    f = (double*)malloc((size_t)n * (size_t)no * sizeof(double));
    if (!x || !f) return fail("out of memory", s);

    while (n > 0) {
        /* The batch size is the algorithm's choice, so the buffers grow to
         * whatever the current batch needs rather than being sized once. */
        double* nx = (double*)realloc(x, (size_t)n * (size_t)nv * sizeof(double));
        double* nf = (double*)realloc(f, (size_t)n * (size_t)no * sizeof(double));
        if (!nx || !nf) return fail("out of memory", s);
        x = nx; f = nf;

        if (moo_ask(s, x, n * nv) != n) return fail("moo_ask", s);
        for (i = 0; i < n; ++i) simulate(&x[i * nv], &f[i * no]);

        evaluated += n;              /* count what was just evaluated ... */
        n = moo_tell(s, f, n * no, NULL, 0);   /* ... before n becomes the NEXT batch */
        if (n < 0) return fail("moo_tell", s);
        ++batches;
    }

    count = moo_result_count(s);
    if (count != 40) return fail("expected 40 solutions", s);
    if (moo_pop_size_used(s) != 40) return fail("pop_size_used must be pop_size", s);

    rx  = (double*)malloc((size_t)count * (size_t)nv * sizeof(double));
    rf  = (double*)malloc((size_t)count * (size_t)no * sizeof(double));
    rcv = (double*)malloc((size_t)count * sizeof(double));
    if (!rx || !rf || !rcv) return fail("out of memory", s);

    /* A short buffer must be rejected, not overrun. The check is on moo_result
     * rather than moo_ask because by now the run has finished and moo_ask
     * correctly reports "nothing waiting" rather than an error, which would
     * make the assertion vacuous. */
    if (moo_result(s, NULL, 0, NULL, 0, rcv, count - 1) >= 0)
        return fail("a short cv buffer should have been rejected", s);
    if (moo_last_error(s) == NULL)
        return fail("a rejected call must leave a message", s);

    if (moo_result(s, rx, count * nv, rf, count * no, rcv, count) != count)
        return fail("moo_result", s);

    for (i = 0; i < count; ++i) {
        double sum = rf[i * no] + rf[i * no + 1];
        if (sum < best) best = sum;
    }

    printf("c api: %d batches, %d evaluations, %d generations, %d solutions\n",
           batches, evaluated, moo_generation(s), count);
    printf("best f1+f2 = %.6f (analytic minimum on the ZDT1 front is 0.75)\n", best);

    /* ZDT1: f2 = 1 - sqrt(f1), so f1 + f2 bottoms out at 3/4. */
    if (best < 0.75 - 1e-9) return fail("a solution beat the true front", s);
    /* 40 individuals for 40 generations is a smoke test, not a budget: it lands
       around 0.80. A random population sits near 4-5, so this still separates
       "the optimizer ran" from "the optimizer did nothing". */
    if (best > 0.85)        return fail("the run did not converge", s);

    free(x); free(f); free(rx); free(rf); free(rcv);
    moo_close(s);
    moo_close(NULL);   /* must be safe */

    /* pop_size_mode = nearest: MOEA/D-M2M splits the population into K = 10
     * equal parts, so 105 is refused as it is and taken as 100 (100 and 110
     * are equally near, the smaller wins). */
    s = moo_open("algorithm = moead_m2m\npop_size = 105\npop_size_mode = nearest\nmax_gen = 2\n"
                 "seed = 7\nn_vars = 10\nn_objs = 2\nlower = 0\nupper = 1\n");
    if (!s) return fail("moo_open with pop_size_mode = nearest", NULL);
    if (run_out(s) < 0) return fail("the nearest run", s);
    if (moo_pop_size_used(s) != 100) return fail("pop_size_mode = nearest: expected 100", s);
    if (moo_result_count(s) != 100) return fail("pop_size_mode = nearest: expected 100 solutions", s);
    moo_close(s);
    s = moo_open("algorithm = moead_m2m\npop_size = 105\nmax_gen = 2\n"
                 "seed = 7\nn_vars = 10\nn_objs = 2\nlower = 0\nupper = 1\n");
    if (!s) return fail("moo_open", NULL);
    if (run_out(s) >= 0 || moo_last_error(s) == NULL)
        return fail("pop_size_mode = exact must refuse pop_size 105 for moead_m2m", s);
    moo_close(s);

    /* local_search = lamarck (task 34.1): the run asks for the local search of
     * a member as a batch of one; the answer here puts the distance variables
     * at ZDT1's optimum (0), one evaluation declared. */
    s = moo_open("algorithm = nsga2\npop_size = 20\nmax_gen = 5\nseed = 7\nn_vars = 10\nn_objs = 2\n"
                 "lower = 0\nupper = 1\nlocal_search = lamarck\nls_share = 0.25\n");
    if (!s) return fail("moo_open with local_search = lamarck", NULL);
    {
        double lx[N_VARS], lf[N_OBJS], lw[N_OBJS], *bx = NULL, *bf = NULL;
        int requests = 0, j, front = 0;
        const char* calls;
        n = moo_ask_count(s);
        while (n > 0) {
            double* nx = (double*)realloc(bx, (size_t)n * N_VARS * sizeof(double));
            double* nf = (double*)realloc(bf, (size_t)n * N_OBJS * sizeof(double));
            if (!nx || !nf) return fail("out of memory", s);
            bx = nx; bf = nf;
            if (moo_ask(s, bx, n * N_VARS) != n) return fail("moo_ask (local search run)", s);
            if (moo_ask_is_local(s) == 1) {
                if (moo_ask_local(s, lf, N_OBJS, NULL, 0) != 1) return fail("moo_ask_local", s);
                if (moo_ask_local_weights(s, lw, N_OBJS) != 0) return fail("moo_ask_local_weights: none with spread", s);
                for (j = 0; j < N_VARS; ++j) lx[j] = j == 0 ? bx[0] : 0.0;
                simulate(lx, lf);
                ++requests;
                n = moo_tell_local(s, lx, N_VARS, lf, N_OBJS, NULL, 0, 1.0);
                if (n < 0) return fail("moo_tell_local", s);
            } else {
                for (i = 0; i < n; ++i) simulate(&bx[i * N_VARS], &bf[i * N_OBJS]);
                n = moo_tell(s, bf, n * N_OBJS, NULL, 0);
                if (n < 0) return fail("moo_tell (local search run)", s);
            }
        }
        free(bx); free(bf);
        count = moo_result_count(s);
        if (count != 20) return fail("local search run: expected 20 solutions", s);
        rx = (double*)malloc((size_t)count * N_VARS * sizeof(double));
        if (!rx) return fail("out of memory", s);
        if (moo_result(s, rx, count * N_VARS, NULL, 0, NULL, 0) != count) return fail("moo_result", s);
        for (i = 0; i < count; ++i) {
            int zero = 1;
            for (j = 1; j < N_VARS; ++j) zero = zero && rx[i * N_VARS + j] == 0.0;
            front += zero;
        }
        free(rx);
        calls = moo_result_setting(s, "ls_calls");
        if (!calls || atoi(calls) != requests || requests != 25)
            return fail("local search run: ls_calls must be the 25 requests (5 steps x 5 members)", s);
        if (front < 1) return fail("local search run: no member at the front", s);
        if (moo_result_setting(s, "no_such_entry") != NULL) return fail("moo_result_setting of no entry", s);
        printf("c api local search: %d requests, %d of %d solutions at the front\n", requests, front, count);
    }
    moo_close(s);

    /* ls_pick = weighted (task 34.3): every request carries the weight vector
     * the member was picked by, N_OBJS values >= 0 summing to 1 */
    s = moo_open("algorithm = nsga2\npop_size = 20\nmax_gen = 3\nseed = 7\nn_vars = 10\nn_objs = 2\n"
                 "lower = 0\nupper = 1\nlocal_search = lamarck\nls_share = 0.25\nls_pick = weighted\n"
                 "ls_accept = nondominated\n");
    if (!s) return fail("moo_open with ls_pick = weighted", NULL);
    {
        double lx[N_VARS], lf[N_OBJS], lw[N_OBJS], *bx = NULL, *bf = NULL;
        int requests = 0, j;
        n = moo_ask_count(s);
        while (n > 0) {
            double* nx = (double*)realloc(bx, (size_t)n * N_VARS * sizeof(double));
            double* nf = (double*)realloc(bf, (size_t)n * N_OBJS * sizeof(double));
            if (!nx || !nf) return fail("out of memory", s);
            bx = nx; bf = nf;
            if (moo_ask(s, bx, n * N_VARS) != n) return fail("moo_ask (weighted run)", s);
            if (moo_ask_is_local(s) == 1) {
                if (moo_ask_local(s, lf, N_OBJS, NULL, 0) != 1) return fail("moo_ask_local (weighted)", s);
                if (moo_ask_local_weights(s, lw, N_OBJS) != N_OBJS) return fail("moo_ask_local_weights", s);
                if (lw[0] < 0.0 || lw[1] < 0.0 || fabs(lw[0] + lw[1] - 1.0) > 1e-12)
                    return fail("the weights are not >= 0 with sum 1", s);
                for (j = 0; j < N_VARS; ++j) lx[j] = j == 0 ? bx[0] : 0.0;
                simulate(lx, lf);
                ++requests;
                n = moo_tell_local(s, lx, N_VARS, lf, N_OBJS, NULL, 0, 1.0);
            } else {
                for (i = 0; i < n; ++i) simulate(&bx[i * N_VARS], &bf[i * N_OBJS]);
                n = moo_tell(s, bf, n * N_OBJS, NULL, 0);
            }
            if (n < 0) return fail("the weighted run", s);
        }
        free(bx); free(bf);
        if (requests != 15) return fail("weighted run: expected 15 requests (3 steps x 5)", s);
        printf("c api weighted local search: %d requests\n", requests);
    }
    moo_close(s);

    printf("OK\n");
    return 0;
}
