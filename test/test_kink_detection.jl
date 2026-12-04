@testset "kink detection" begin
    @testset "detect_kinks" begin
        # piecewise quadratic near the kink: located exactly (off the grid)
        k = detect_kinks(x -> max(x - 0.3137, 0.0)^2, -2.0, 6.0)
        @test length(k) == 1 && isapprox(k[1], 0.3137; atol=1e-8)

        # two kinks with a smooth part, returned sorted
        v2(x) = max(x - 1.0, 0.0)^2 - 3 * min(x + 0.7, 0.0)^2 + sin(x)
        k = detect_kinks(v2, -2.0, 6.0)
        @test length(k) == 2
        @test isapprox(k[1], -0.7; atol=1e-6) && isapprox(k[2], 1.0; atol=1e-6)

        # weaker kink on a steep smooth function
        k = detect_kinks(x -> exp(x) + 0.5 * max(x - 2.2, 0.0)^2, -2.0, 6.0)
        @test length(k) == 1 && isapprox(k[1], 2.2; atol=1e-6)

        # a kink in v itself (C^0) is located to within the grid step
        k = detect_kinks(x -> abs(x - 0.5), -2.0, 6.0)
        @test length(k) == 1 && abs(k[1] - 0.5) <= 8 / 1000

        # smooth functions, including steep ones and a C^2 function whose
        # third derivative jumps: no detection
        for (v, lb, ub) in [(exp, -2.0, 6.0), (x -> sin(5x), -2.0, 6.0),
                            (log, 0.01, 2.0), (x -> x^2, -2.0, 6.0),
                            (x -> abs(x - 0.4)^3, -2.0, 6.0),
                            (x -> 1 / (1 + 25x^2), -1.0, 1.0)]
            @test isempty(detect_kinks(v, lb, ub))
        end

        # the grid size and the threshold are honoured
        @test isempty(detect_kinks(x -> exp(x) + 0.5 * max(x - 2.2, 0.0)^2,
                                   -2.0, 6.0; threshold=50.0))
        k = detect_kinks(x -> max(x - 0.3137, 0.0)^2, -2.0, 6.0; n=101)
        @test isapprox(k[1], 0.3137; atol=1e-8)

        @test_throws ArgumentError detect_kinks(exp, 1.0, 0.0)
        @test_throws ArgumentError detect_kinks(exp, 0.0, 1.0; n=10)
        @test_throws ArgumentError detect_kinks(exp, 0.0, 1.0; threshold=0)
        @test_throws ArgumentError detect_kinks(x -> 1 / x, -1.0, 1.0; n=31)
    end

    even_spline(lb, ub, n) = Basis(SplineParams(range(lb, ub, length=n), 0, 3))

    # Smooth model (log-utility growth, closed-form policy): nothing is
    # detected and the solution is that of a plain solve
    @testset "smooth model: no kinks" begin
        s_min, s_max = 0.1, 2.0
        alpha, beta = 0.65, 0.95
        cdp = ContinuousDP((s, x) -> log(s^alpha - x),
                           (s, x, e) -> clamp(x, s_min, s_max), beta,
                           [0.0], [1.0], s -> s_min,
                           s -> min(s_max, s^alpha - 1e-6))
        solver = CollocationSolver(even_spline(s_min, s_max, 15))
        res, kinks = solve_with_kink_detection(cdp, solver; verbose=0)
        @test isempty(kinks)
        @test res.converged
        @test res.C == solve(cdp, solver; verbose=0).C
    end

    # Savings model with a smooth borrowing penalty on current assets: V has
    # a C^1 kink at a = 0, which also propagates to the state whose optimal
    # saving is a' = 0
    @testset "model with a kink at an unknown location" begin
        a_min, a_max = -2.0, 6.0
        gamma, beta, R, kappa, y = 2.0, 0.92, 1.03, 5.0, 1.0
        u(c) = c^(1 - gamma) / (1 - gamma)
        f(s, x) = u(R * s + y - x) - 0.5 * kappa * min(s, 0.0)^2
        g(s, x, e) = clamp(x, a_min, a_max)
        cdp = ContinuousDP(f, g, beta, [0.0], [1.0], s -> a_min,
                           s -> min(a_max, R * s + y - 1e-3))
        solver = CollocationSolver(even_spline(a_min, a_max, 24);
                                   algorithm=VFI, max_iter=2000)
        res, kinks = solve_with_kink_detection(cdp, solver; verbose=0)
        @test res.converged
        @test issorted(kinks)
        @test any(k -> abs(k) < 1e-4, kinks)          # the exogenous kink

        # the propagated kink, at the state with greedy saving a' = 0
        ss = collect(range(-0.2, 0.2, length=40001))
        s_star = ss[argmin(abs.(res(ss)[2]))]
        @test any(k -> abs(k - s_star) < 8 / 1000, kinks)

        # the basis of the result carries the double breakpoints
        b = res.interp.basis.params[1].breaks
        @test all(k -> count(==(k), b) == 2, kinks)
    end

    @testset "argument checks" begin
        cdp = ContinuousDP((s, x) -> log(x), (s, x, e) -> clamp(x, 0.1, 2.0),
                           0.9, [0.0], [1.0], s -> 0.01, s -> s - 0.01)
        lin = CollocationSolver(Basis(LinParams(range(0.1, 2.0, length=10), 0)))
        cheb = CollocationSolver(Basis(ChebParams(10, 0.1, 2.0)))
        twod = CollocationSolver(Basis(SplineParams(range(0.1, 2.0, length=8), 0, 3),
                                       SplineParams(range(0.1, 2.0, length=8), 0, 3)))
        sp = CollocationSolver(even_spline(0.1, 2.0, 10))
        @test_throws ArgumentError solve_with_kink_detection(cdp, lin)   # multiplicity 2
        @test_throws ArgumentError solve_with_kink_detection(cdp, cheb)
        @test_throws ArgumentError solve_with_kink_detection(cdp, twod)
        @test_throws ArgumentError solve_with_kink_detection(cdp, sp;
                                                             max_rounds=0)
        @test_throws ArgumentError solve_with_kink_detection(cdp, sp;
                                                             multiplicity=4)
        @test_throws ArgumentError solve_with_kink_detection(cdp, sp; n=10)
        @test_throws ArgumentError solve_with_kink_detection(cdp, sp;
                                                             threshold=0)
    end
end
