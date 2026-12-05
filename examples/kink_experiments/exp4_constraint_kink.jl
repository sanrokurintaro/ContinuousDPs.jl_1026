# Experiment 4: a kink whose location is NOT known a priori, created by a
# binding constraint.
#
# Model (`constraint_model` in kink_common.jl): savings with a hard borrowing
# constraint a' >= 0 and a smooth reward, on the domain [0, 6]. With
# beta R < 1 the constraint binds for low assets: a'(s) = 0 for s <= k_0 and
# a'(s) > 0 beyond. V is C^1 at k_0 with a jump in V'' (Euler equation with
# a slack/binding switch), and the kink propagates to k_1 = a'^{-1}(k_0), ...
# Unlike the penalty model of experiments 1-3, no kink location follows from
# the primitives: k_0 depends on the solution, so `insert_breaks` alone cannot
# be used and detection is the only way to place the breakpoints.
#
# The true chain is computed from the reference policy: k_0 by bisection on
# "a'(s) = 0", then the inverse policy. Sections:
#
#   A  the true kink chain and the jumps in V''
#   B  detected kinks vs. the true chain, for several basis sizes
#   C  prediction accuracy: plain / plain +dof / detected / oracle
#   D  a hard case: a more patient agent (beta = 0.92) moves k_0 to about
#      0.026, within a few detection grid steps of the boundary a = 0; the
#      effect of a finer detection grid
#
# Run from the repository root:
#     julia --project=. examples/kink_experiments/exp4_constraint_kink.jl

include(joinpath(@__DIR__, "kink_common.jl"))

dom = CONSTRAINT_DOM
first_kink(res) = binding_point(res, 0.0; dom=dom)
s_inits = (0.0, 0.1, 0.5, 1.0, 3.0, 5.5)

function show_chain(ref, chain; show=6)
    println("   j      k_j     a'(k_j)      jump J")
    for j in 1:min(length(chain), show)
        @printf("  %2d  %7.4f  %9.2e  %10.3e\n", j - 1, chain[j],
                greedy_x(ref, chain[j]), kink_jump(ref, chain[j]))
    end
    length(chain) > show && println("  ... ($(length(chain)) kinks in the domain)")
end

cdp = constraint_model(beta=0.7)
println("Computing the reference solution (beta = 0.7) ...")
ref, chain = reference_solution(cdp; first_kink=first_kink, dom=dom)

println("\n== A: true kink chain (beta = 0.7) ==")
println("k_0: the constraint a' >= 0 binds for s <= k_0; k_{j+1} = a'^{-1}(k_j)")
show_chain(ref, chain)

println("\n== B: detected kinks vs the true chain (beta = 0.7) ==")
println("(error |k_hat - k_j| / h for the nearest detection; '-' = missed;",
        " h = $((dom[2] - dom[1]) / 1000))")
chain_detection_table(cdp, ref, chain, (12, 16, 24, 48); dom=dom)

println("\n== C: prediction accuracy (beta = 0.7) ==")
println("(no 'known' method: k_0 is not known before solving; 'near' = within",
        " $NEAR of k_0)")
compare_methods(cdp, ref, chain, [12, 16, 24, 32, 48, 64]; dom=dom,
                s_inits=s_inits, label="(constraint, beta = 0.7)")

# ---------------------------------------------------------------------------
cdp = constraint_model(beta=0.92)
println("\nComputing the reference solution (beta = 0.92) ...")
ref, chain = reference_solution(cdp; first_kink=first_kink, dom=dom)
println("\n== D: kink close to the boundary (beta = 0.92) ==")
show_chain(ref, chain)
for n_det in (1001, 4001)
    h = (dom[2] - dom[1]) / (n_det - 1)
    @printf("\ndetection grid n = %d (h = %.4f, k_0 = %.1f h from the boundary)\n",
            n_det, h, chain[1] / h)
    chain_detection_table(cdp, ref, chain, (16, 24, 48); dom=dom, n_det=n_det)
end
compare_methods(cdp, ref, chain, [16, 24, 48]; dom=dom, s_inits=s_inits,
                label="(constraint, beta = 0.92, detection grid n = 1001)")
