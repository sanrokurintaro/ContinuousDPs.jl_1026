# Experiment 2: how well the kink search works.
#
# Part A (synthetic, Monte Carlo): `detect_kinks` on functions with a kink at
#   a random location and a smooth part, where the truth is known exactly.
#   A1  detection rate and location error vs. kink strength
#   A2  the same vs. the detection grid size n at a fixed jump
#   A3  false positives on random smooth functions vs. threshold, together
#       with the detection rate (the threshold trade-off)
#   A4  robustness to noise in the function values
#   A5  C^0 kinks (jump in v') and exactness for piecewise quadratics
#
# Part B (dynamic program): `solve_with_kink_detection` on the savings model,
#   compared with the true kink chain k_0 = 0, k_1, k_2, ... computed from
#   the reference policy (independently of the detector), for several kink
#   strengths kappa and basis sizes.
#
# Strength of a kink: rho = |J| / (max|v'''_smooth| h), the jump J in v''
# relative to how much v'' changes over one detection grid step h. The
# detector compares the spike (~ J/h) with the local size of v''' times
# `threshold`, so rho is the natural scale.
#
# Run from the repository root:
#     julia --project=. examples/kink_experiments/exp2_detection_accuracy.jl

include(joinpath(@__DIR__, "kink_common.jl"))

rng = MersenneTwister(20261205)
lb, ub = -2.0, 6.0
ntrial = 200
hit_tol = 3  # a detection within hit_tol * h of the true kink counts as a hit

# Detection statistics for kinks located at ks, functions vs[i] with kink ks[i]
function detection_stats(vs, ks; n=1001, threshold=5.0)
    h = (ub - lb) / (n - 1)
    hits, exact, extra, errs = 0, 0, 0, Float64[]
    for (v, k) in zip(vs, ks)
        d = detect_kinks(v, lb, ub; n=n, threshold=threshold)
        near = filter(x -> abs(x - k) <= hit_tol * h, d)
        if !isempty(near)
            hits += 1
            push!(errs, minimum(abs.(near .- k)) / h)
        end
        extra += length(d) - length(near)
        exact += (length(d) == 1 && length(near) == 1)
    end
    m = length(vs)
    return (hit=hits / m, exact=exact / m, extra=extra / m,
            err_med=isempty(errs) ? NaN : sort(errs)[(length(errs) + 1) ÷ 2],
            err_max=isempty(errs) ? NaN : maximum(errs))
end

# Smooth part sin(omega x + phi) (|v'''| <= omega^3) plus a C^1 kink of
# random sign and location, with strength rho
function kinked_family(rho, n; omega=2.0, m=ntrial)
    h = (ub - lb) / (n - 1)
    vs, ks = Function[], Float64[]
    for _ in 1:m
        k = lb + 0.5 + (ub - lb - 1.0) * rand(rng)
        phi = 2pi * rand(rng)
        J = rand(rng, (-1, 1)) * rho * omega^3 * h
        push!(vs, x -> sin(omega * x + phi) + 0.5 * J * max(x - k, 0.0)^2)
        push!(ks, k)
    end
    return vs, ks
end

print_header() = println("               hit   exactly-1   extra/fn   err med/h   err max/h")
print_row(label, s) = @printf("  %-11s %5.2f      %5.2f      %5.2f       %5.2f       %5.2f\n",
                              label, s.hit, s.exact, s.extra, s.err_med, s.err_max)

println("== A1: detection vs kink strength rho (n = 1001, threshold = 5) ==")
print_header()
for rho in (1, 2, 5, 10, 20, 50, 200)
    vs, ks = kinked_family(rho, 1001)
    print_row("rho = $rho", detection_stats(vs, ks))
end

println("\n== A2: detection vs grid size n, fixed jump |J| = 0.2, omega = 2 ==")
print_header()
for n in (201, 501, 1001, 2001, 4001)
    h = (ub - lb) / (n - 1)
    rho = 0.2 / (2.0^3 * h)
    vs, ks = kinked_family(rho, n)
    print_row(@sprintf("n=%d", n), detection_stats(vs, ks; n=n))
    @printf("              (rho = %.1f)\n", rho)
end

# Random smooth functions on [lb, ub] (no kinks)
function smooth_family(m)
    vs = Function[]
    for i in 1:m
        kind = mod1(i, 5)
        if kind == 1      # random trigonometric sum
            a, w, p = randn(rng, 5), 0.5 .+ 3.5 .* rand(rng, 5), 2pi .* rand(rng, 5)
            push!(vs, x -> sum(a[j] * sin(w[j] * x + p[j]) for j in 1:5))
        elseif kind == 2  # steep exponential
            c = 0.2 + 0.8 * rand(rng)
            push!(vs, x -> exp(c * x))
        elseif kind == 3  # log, steep near the left end
            d = 0.05 + rand(rng)
            push!(vs, x -> log(x - lb + d))
        elseif kind == 4  # Runge-type
            c, x0 = 1 + 49 * rand(rng), lb + (ub - lb) * rand(rng)
            push!(vs, x -> 1 / (1 + c * (x - x0)^2))
        else              # C^2 with a jump in v''' (must NOT be flagged)
            x0 = lb + 0.5 + (ub - lb - 1.0) * rand(rng)
            push!(vs, x -> abs(x - x0)^3 + sin(x))
        end
    end
    return vs
end

println("\n== A3: threshold trade-off (n = 1001) ==")
smooth = smooth_family(500)
fams = Dict(rho => kinked_family(rho, 1001) for rho in (5, 10, 20, 50))
println("  threshold  false-pos fns (of 500)   hit rate at rho = 5     10     20     50")
for thr in (2.0, 3.0, 5.0, 10.0, 20.0)
    fp = count(v -> !isempty(detect_kinks(v, lb, ub; threshold=thr)), smooth)
    hits = [detection_stats(fams[r]...; threshold=thr).hit for r in (5, 10, 20, 50)]
    @printf("  %8.1f  %10d               %5.2f  %5.2f  %5.2f  %5.2f\n",
            thr, fp, hits...)
end

println("\n== A4: noise in the function values (rho = 20, n = 1001) ==")
print_header()
vs0, ks0 = kinked_family(20, 1001)
for eps_ in (0.0, 1e-12, 1e-10, 1e-8, 1e-7, 1e-6)
    noisy = [x -> v(x) + eps_ * randn(rng) for v in vs0]
    print_row(@sprintf("eps=%.0e", eps_), detection_stats(noisy, ks0))
end

println("\n== A5: other kink types (n = 1001) ==")
print_header()
vs, ks = Function[], Float64[]
for _ in 1:ntrial
    k, c = lb + 0.5 + (ub - lb - 1.0) * rand(rng), 0.05 + rand(rng)
    phi = 2pi * rand(rng)
    push!(vs, x -> sin(2x + phi) + c * abs(x - k)); push!(ks, k)
end
print_row("C^0 kink", detection_stats(vs, ks))
errs = Float64[]
for _ in 1:ntrial
    k = lb + 0.5 + (ub - lb - 1.0) * rand(rng)
    a, b, c = randn(rng, 3)
    J = rand(rng, (-1, 1)) * (0.1 + rand(rng))
    d = detect_kinks(x -> a + b * x + c * x^2 + 0.5 * J * max(x - k, 0.0)^2, lb, ub)
    push!(errs, length(d) == 1 ? abs(d[1] - k) : Inf)
end
@printf("  piecewise quadratic: max |error| = %.1e (exact up to rounding)\n",
        maximum(errs))

# ---------------------------------------------------------------------------
println("\n== B: dynamic program, detected kinks vs the true kink chain ==")
println("(error |k_hat - k_j| / h for the nearest detection; '-' = missed;",
        " h = $((A_MAX - A_MIN) / 1000))")
for kappa in (1.0, 5.0, 20.0)
    cdp = savings_model(kappa=kappa)
    ref, chain = reference_solution(cdp)
    println("\nkappa = $kappa  (chain of $(length(chain)) kinks)")
    chain_detection_table(cdp, ref, chain, (16, 24, 48); hit_tol=hit_tol)
end
