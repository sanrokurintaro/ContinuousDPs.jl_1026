# Shared setup for the kink experiments in this directory (included by each
# experiment script; not meant to be run on its own).
#
# Test models: one-dimensional savings problems
#
#     V(a) = max_{a'} u(R a + y - a') + p(a) + beta V(a'),   u CRRA,
#
# whose value function has a kink (C^1, jump in V'') at some state k_0:
#
#   savings_model     a smooth borrowing PENALTY p(a) = -(kappa/2) min(a, 0)^2
#                     on the domain [-2, 6]: k_0 = 0, KNOWN from the reward.
#   constraint_model  a hard borrowing CONSTRAINT a' >= 0 (no penalty) on the
#                     domain [0, 6]: k_0 is the state where the constraint
#                     starts to bind, UNKNOWN before solving.
#
# Either kink PROPAGATES: if V has a kink at k, the Bellman operator creates
# a kink at the state s with optimal saving a'(s) = k. Hence V has a chain
#
#     k_0,  k_1 = a'^{-1}(k_0),  k_2 = a'^{-1}(k_1),  ...
#
# with decaying jumps, whose locations depend on the (unknown) solution.
#
# Reference solution: a fine cubic spline (default 1601 even breakpoints) with
# double breakpoints on the kink chain. The chain is computed from the
# reference greedy policy (bisection), NOT by `detect_kinks`, so the reference
# and the "true" kink locations are independent of the detector under test.
#
# Functions that depend on the model domain take a keyword `dom = (lo, hi)`;
# the default is the domain of `savings_model`.

using ContinuousDPs
using BasisMatrices: Basis, SplineParams
using Printf
using Random

const A_MIN, A_MAX = -2.0, 6.0
const DOM = (A_MIN, A_MAX)

"""
    savings_model(; kappa=5.0, gamma=2.0, beta=0.92, R=1.03, y=1.0)

Penalty model on `DOM`. `kappa` is the size of the jump in the second
derivative of the reward at a = 0 (the strength of the primary kink).
"""
function savings_model(; kappa=5.0, gamma=2.0, beta=0.92, R=1.03, y=1.0)
    u(c) = c^(1 - gamma) / (1 - gamma)
    f(s, x) = u(R * s + y - x) - 0.5 * kappa * min(s, 0.0)^2
    # Next state stays inside the approximation domain
    g(s, x, e) = clamp(x, A_MIN, A_MAX)
    x_lb(s) = A_MIN
    x_ub(s) = min(A_MAX, R * s + y - 1e-3)
    return ContinuousDP(f, g, beta, [0.0], [1.0], x_lb, x_ub)
end

const CONSTRAINT_DOM = (0.0, 6.0)

"""
    constraint_model(; gamma=2.0, beta=0.7, R=1.03, y=1.0)

Hard borrowing constraint a' >= 0 on `CONSTRAINT_DOM`, with a smooth reward.
Since beta R < 1 the constraint binds for low assets, a'(s) = 0 for
s <= k_0, and V is C^1 with a jump in V'' at k_0 (where the constraint
starts to bind). A lower `beta` moves k_0 to the right.
"""
function constraint_model(; gamma=2.0, beta=0.7, R=1.03, y=1.0)
    lo, hi = CONSTRAINT_DOM
    u(c) = c^(1 - gamma) / (1 - gamma)
    f(s, x) = u(R * s + y - x)
    g(s, x, e) = clamp(x, lo, hi)
    x_lb(s) = lo  # the borrowing constraint
    x_ub(s) = min(hi, R * s + y - 1e-3)
    return ContinuousDP(f, g, beta, [0.0], [1.0], x_lb, x_ub)
end

# Bases: evenly spaced cubic spline, optionally with double breakpoints
even_basis(n::Integer; dom=DOM) =
    Basis(SplineParams(range(dom[1], dom[2], length=n), 0, 3))
kinked_basis(n::Integer, locs; dom=DOM) =
    insert_breaks(even_basis(n; dom=dom), 1, locs; multiplicity=2)
nbasis(basis::Basis) = length(basis)

make_solver(basis) = CollocationSolver(basis; algorithm=VFI, max_iter=3000)
solve_basis(cdp, basis) = solve(cdp, make_solver(basis); verbose=0)

# Greedy policy at a single state
greedy_x(res, s::Real) = res([Float64(s)])[2][1]

# Bisection for the last state s in [lo, hi] with pred(s) true, for a
# predicate that is true on [lo, s*] and false on (s*, hi]; `nothing` if it
# is false at lo or true at hi
function last_true(pred, lo, hi; tol=1e-12)
    (pred(lo) && !pred(hi)) || return nothing
    while hi - lo > tol
        mid = (lo + hi) / 2
        pred(mid) ? (lo = mid) : (hi = mid)
    end
    return (lo + hi) / 2
end

# The state s with greedy policy a'(s) = target (the policy is increasing)
invert_policy(res, target::Real; dom=DOM) =
    last_true(s -> greedy_x(res, s) <= target, dom[1], dom[2])

# The state where a lower bound `b` on the action stops binding:
# a'(s) = b for s <= k_0, a'(s) > b beyond
binding_point(res, b::Real; dom=DOM, tol=1e-9) =
    last_true(s -> greedy_x(res, s) <= b + tol, dom[1], dom[2])

# Kink chain k_0 = start, k_{j+1} = a'^{-1}(k_j), inside the open domain
function kink_chain(res, start::Real; dom=DOM, max_len=40, margin=1e-3)
    chain = [Float64(start)]
    while length(chain) < max_len
        s = invert_policy(res, chain[end]; dom=dom)
        (s === nothing || !(dom[1] + margin < s < dom[2] - margin)) && break
        s - chain[end] > margin || break
        push!(chain, s)
    end
    return chain
end

"""
    reference_solution(cdp; first_kink=res -> 0.0, dom=DOM, n=1601, rounds=2)
        -> (ref, chain)

Fine-grid reference solution with double breakpoints on the kink chain,
obtained by alternating solve and chain computation `rounds` times.
`first_kink(res)` returns k_0 for a solution `res` (constant for a kink
known from the primitives, computed from the policy otherwise).
"""
function reference_solution(cdp; first_kink=res -> 0.0, dom=DOM, n=1601,
                            rounds=2)
    ref = solve_basis(cdp, even_basis(n; dom=dom))
    for _ in 1:rounds
        chain = kink_chain(ref, first_kink(ref); dom=dom)
        ref = solve_basis(cdp, kinked_basis(n, chain; dom=dom))
    end
    return ref, kink_chain(ref, first_kink(ref); dom=dom)
end

# Jump in the second derivative of the Bellman image T V̂ at k, from
# one-sided second differences
function kink_jump(res, k::Real; delta=1e-3)
    pts = [k - 2delta, k - delta, k, k + delta, k + 2delta]
    V = res(pts)[1]
    left = (V[3] - 2V[2] + V[1]) / delta^2
    right = (V[5] - 2V[4] + V[3]) / delta^2
    return right - left
end

# ---------------------------------------------------------------------------
# Accuracy metrics
# ---------------------------------------------------------------------------

test_grid(dom) = collect(range(dom[1], dom[2], length=4001))
const TEST_GRID = test_grid(DOM)
# "Near the primary kink": |a - k_0| < NEAR; elsewhere is "far"
const NEAR = 0.25

"""
Fitted value function V̂ and interpolated policy on `grid` (what the spline
approximation predicts off the collocation nodes).
"""
function predictions(res; grid=TEST_GRID)
    vf = ContinuousDPs.ValueFunction(res)
    pf = ContinuousDPs.PolicyFunction(res)
    return (V=[vf(s) for s in grid], X=[pf(s) for s in grid])
end

"""
    accuracy(res, refpred; grid=TEST_GRID, center=0.0) -> NamedTuple

Errors of `res` against the reference predictions `refpred` on `grid`:
max/mean |V̂ - V_ref|, max |V̂ - V_ref| near (|a - center| < NEAR) and far
from the primary kink, max |x - x_ref|, and the max Bellman residual
|T V̂ - V̂| (which needs no reference).
"""
function accuracy(res, refpred; grid=TEST_GRID, center=0.0)
    p = predictions(res; grid=grid)
    ev = abs.(p.V .- refpred.V)
    ex = abs.(p.X .- refpred.X)
    near = abs.(grid .- center) .< NEAR
    resid = res(grid)[3]
    return (v_max=maximum(ev), v_mean=sum(ev) / length(ev),
            v_near=maximum(ev[near]), v_far=maximum(ev[.!near]),
            x_max=maximum(ex), resid=maximum(abs, resid))
end

"""
Prediction of simulated paths: max |s_t - s_t^ref| over t <= T, worst case
over the initial states (deterministic model, so paths are comparable).
"""
function path_error(res, ref; s_inits=(-1.5, -0.5, 0.0, 0.5, 2.0, 5.0), T=40)
    err = 0.0
    for s0 in s_inits
        err = max(err, maximum(abs.(simulate(res, s0, T) .- simulate(ref, s0, T))))
    end
    return err
end

# Formatting helpers
e2(x) = @sprintf("%9.2e", x)
fmt_locs(v) = isempty(v) ? "-" : join([@sprintf("%.4f", k) for k in v], ", ")

# ---------------------------------------------------------------------------
# Comparisons shared by several experiments
# ---------------------------------------------------------------------------

"""
    compare_methods(cdp, ref, chain, ns; dom=DOM, known=nothing,
                    s_inits=..., label="")

Accuracy table of the plain spline, the plain spline with as many basis
functions as the detected one ("plain +dof"), `solve_with_kink_detection`
("detected"), double breakpoints at the first m true kinks with m the number
of detected kinks ("oracle"), and, if `known` is given, double breakpoints at
the a priori known locations `known` ("known x2"). Followed by the ratios of
the max value errors to that of "detected".
"""
function compare_methods(cdp, ref, chain, ns; dom=DOM, known=nothing,
                         s_inits=(-1.5, -0.5, 0.0, 0.5, 2.0, 5.0), label="")
    grid = test_grid(dom)
    refpred = predictions(ref; grid=grid)

    function run_methods(n)
        out = Pair{String,Any}[]
        t = @elapsed res_d, kinks = solve_with_kink_detection(
            cdp, make_solver(even_basis(n; dom=dom)); verbose=0)
        m = length(kinks)
        t_plain = @elapsed res_p = solve_basis(cdp, even_basis(n; dom=dom))
        push!(out, "plain" => (res_p, t_plain, Float64[]))
        push!(out, "plain +dof" =>
              (solve_basis(cdp, even_basis(n + 2m; dom=dom)), NaN, Float64[]))
        push!(out, "detected" => (res_d, t, kinks))
        oracle = chain[1:min(m, length(chain))]
        push!(out, "oracle" =>
              (isempty(oracle) ? res_p :
               solve_basis(cdp, kinked_basis(n, oracle; dom=dom)), NaN, oracle))
        known === nothing || push!(out, "known x2" =>
            (solve_basis(cdp, kinked_basis(n, known; dom=dom)), NaN, known))
        return out
    end

    run_methods(first(ns))  # compile before timing
    println("\n== Prediction accuracy $label ==")
    println("  n  method       dof     V max    V near     V far     x max",
            "     resid  path err   time[s]  kinks")
    vmax = Dict{String,Vector{Float64}}()
    for n in ns
        for (lab, (res, t, kinks)) in run_methods(n)
            a = accuracy(res, refpred; grid=grid, center=chain[1])
            push!(get!(vmax, lab, Float64[]), a.v_max)
            println(lpad(n, 3), "  ", rpad(lab, 11),
                    lpad(nbasis(res.interp.basis), 4), " ", e2(a.v_max), " ",
                    e2(a.v_near), " ", e2(a.v_far), " ", e2(a.x_max), " ",
                    e2(a.resid), " ", e2(path_error(res, ref; s_inits=s_inits)),
                    isnan(t) ? "          " : @sprintf("  %8.3f", t),
                    "  ", fmt_locs(kinks))
        end
        println()
    end
    others = filter(!=("detected"),
                    ["plain", "plain +dof", "oracle", "known x2"] ∩ keys(vmax))
    println("== V max ratio to 'detected' (> 1: detected is more accurate) ==")
    println("  n", join([lpad(l, 12) for l in others]))
    for (i, n) in enumerate(ns)
        println(lpad(n, 3), join([@sprintf("%12.2f", vmax[l][i] / vmax["detected"][i])
                                  for l in others]))
    end
end

"""
    chain_detection_table(cdp, ref, chain, nbs; dom=DOM, n_det=1001,
                          hit_tol=3, show=6)

For each basis size in `nbs`, the kinks found by `solve_with_kink_detection`
compared with the first `show` kinks of the true chain: the error
|k_hat - k_j| / h of the nearest detection (h the detection grid step), or
'-' if none is within `hit_tol` h, and the detections not near any true kink
(false positives).
"""
function chain_detection_table(cdp, ref, chain, nbs; dom=DOM, n_det=1001,
                               hit_tol=3, show=6)
    h = (dom[2] - dom[1]) / (n_det - 1)
    dets = Dict(nb => solve_with_kink_detection(
                    cdp, make_solver(even_basis(nb; dom=dom)); n=n_det,
                    verbose=0)[2]
                for nb in nbs)
    println("   j      k_j      jump J   " * join(["  nb=$nb" for nb in nbs], "  "))
    for j in 1:min(length(chain), show)
        k = chain[j]
        cols = map(nbs) do nb
            d = dets[nb]
            isempty(d) && return "      -"
            e = minimum(abs.(d .- k)) / h
            e <= hit_tol ? @sprintf("%7.3f", e) : "      -"
        end
        @printf("  %2d  %7.4f  %10.3e   %s\n", j - 1, k, kink_jump(ref, k),
                join(cols, "  "))
    end
    for nb in nbs
        d = dets[nb]
        false_pos = filter(x -> all(abs(x - k) > hit_tol * h for k in chain), d)
        println("  nb=$nb: detected ", fmt_locs(d), "   false positives: ",
                isempty(false_pos) ? "none" : fmt_locs(false_pos))
    end
    return dets
end
