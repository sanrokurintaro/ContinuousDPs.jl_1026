# Experiment 3: prediction accuracy of the spline with kink detection versus
# the spline without it.
#
# For an increasing number n of even breakpoints, compared:
#
#   plain        evenly spaced cubic spline, no kink treatment
#   plain +dof   evenly spaced spline with as many basis functions as
#                "detected" (so the comparison is not just more coefficients)
#   detected     `solve_with_kink_detection` (locations found by the solver)
#   oracle       double breakpoints at the TRUE locations of the first m
#                kinks of the chain, m = number of detected kinks (the best
#                the detection can do with the same breakpoints)
#   known x2     double breakpoint at a = 0 only (what is known a priori;
#                as in experiment 1)
#
# Prediction accuracy is measured off the collocation nodes: the fitted value
# function and the interpolated policy on a fine test grid against the
# reference, and simulated paths from several initial states against paths
# simulated with the reference policy. Solve time includes all re-solves.
#
# Run from the repository root:
#     julia --project=. examples/kink_experiments/exp3_detected_vs_plain.jl

include(joinpath(@__DIR__, "kink_common.jl"))

cdp = savings_model(kappa=5.0)
println("Computing the reference solution ...")
ref, chain = reference_solution(cdp)
println("true kink chain: ", fmt_locs(chain[1:min(end, 4)]), ", ...")
compare_methods(cdp, ref, chain, [12, 16, 24, 32, 48, 64]; known=[0.0],
                label="(kappa = 5)")

# A model with a stronger kink, where the propagated kinks matter more
cdp = savings_model(kappa=20.0)
println("\nComputing the reference solution ...")
ref, chain = reference_solution(cdp)
println("true kink chain: ", fmt_locs(chain[1:min(end, 4)]), ", ...")
compare_methods(cdp, ref, chain, [16, 24, 48]; known=[0.0],
                label="(kappa = 20)")
