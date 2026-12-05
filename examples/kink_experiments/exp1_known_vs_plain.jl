# Experiment 1: accuracy with breakpoints at the KNOWN kink location versus
# no treatment of the kink.
#
# The primary kink at a = 0 is known from the reward (the penalty threshold).
# Compared, for an increasing number n of even breakpoints:
#
#   plain      evenly spaced cubic spline (no kink treatment)
#   knot x1    a single breakpoint inserted at a = 0 (spline stays C^2 there)
#   known x2   a double breakpoint at a = 0 (`insert_breaks`, C^1 there)
#
# Reported: errors of the fitted value function and policy against a fine
# reference (see kink_common.jl), split near/far from the kink, the Bellman
# residual, and the observed convergence order of the max value error.
#
# Run from the repository root:
#     julia --project=. examples/kink_experiments/exp1_known_vs_plain.jl

include(joinpath(@__DIR__, "kink_common.jl"))

cdp = savings_model(kappa=5.0)
println("Computing the reference solution ...")
ref, chain = reference_solution(cdp)
refpred = predictions(ref)
println("kink chain of the reference: ", fmt_locs(chain[1:min(end, 6)]),
        length(chain) > 6 ? ", ... ($(length(chain)) kinks)" : "")

methods = [
    "plain" => n -> even_basis(n),
    "knot x1" => n -> insert_breaks(even_basis(n), 1, [0.0]; multiplicity=1),
    "known x2" => n -> kinked_basis(n, [0.0]),
]
ns = [12, 16, 24, 32, 48, 64, 96]

println("\n== Errors against the reference (kappa = 5) ==")
println("  n  method    dof     V max    V near     V far    V mean     x max     resid  order")
results = Dict{String,Vector{Float64}}()
for (label, mk) in methods
    vmax = Float64[]
    for n in ns
        basis = mk(n)
        a = accuracy(solve_basis(cdp, basis), refpred)
        push!(vmax, a.v_max)
        # Observed order p from err(n) ~ n^(-p) between successive n
        order = length(vmax) == 1 ? "" :
            @sprintf("%5.2f", log(vmax[end-1] / vmax[end]) /
                              log(n / ns[length(vmax)-1]))
        println(lpad(n, 3), "  ", rpad(label, 9), lpad(nbasis(basis), 4), " ",
                e2(a.v_max), " ", e2(a.v_near), " ", e2(a.v_far), " ",
                e2(a.v_mean), " ", e2(a.x_max), " ", e2(a.resid), "  ", order)
    end
    results[label] = vmax
    println()
end

println("== Gain of the known double breakpoint: V max (plain) / V max (known x2) ==")
for (i, n) in enumerate(ns)
    @printf("  n = %3d: %8.1f\n", n, results["plain"][i] / results["known x2"][i])
end

# How the gain depends on the kink strength (jump in V'' at a = 0)
println("\n== Kink strength: V max for n = 24 ==")
println("  kappa   jump in V''     plain  known x2     ratio")
for kappa in (0.5, 2.0, 5.0, 20.0)
    cdp_k = savings_model(kappa=kappa)
    ref_k, _ = reference_solution(cdp_k)
    rp = predictions(ref_k)
    ap = accuracy(solve_basis(cdp_k, even_basis(24)), rp)
    ak = accuracy(solve_basis(cdp_k, kinked_basis(24, [0.0])), rp)
    @printf("  %5.1f  %11.3f %s %s %9.1f\n", kappa, kink_jump(ref_k, 0.0),
            e2(ap.v_max), e2(ak.v_max), ap.v_max / ak.v_max)
end
