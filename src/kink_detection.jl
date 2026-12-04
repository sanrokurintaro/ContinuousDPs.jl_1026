#=
Detecting kinks at unknown locations, for one-dimensional states.

A kink of interest here is a point where a function is C^1 but its second
derivative jumps (e.g. at the threshold of a smooth borrowing penalty, or
where a constraint on the action starts to bind). When the locations are
known, `insert_breaks` places repeated breakpoints there directly; this file
finds them when they are not known.

Detection uses third-order divided differences on a uniform grid of step h.
By the B-spline (Peano kernel) representation of divided differences,

    D3_i = Δ³v_i / h³ = ∫ v'''(t) B_i(t) dt,

where B_i is the quadratic B-spline on x_i, ..., x_{i+3} with unit
integral. If v'' jumps by J at x0, v''' contains J δ(t - x0), so the three
stencils that contain x0 receive a spike J B_i(x0) of size O(J/h) on top of
the smooth part, which is O(|v'''|). Removing the smooth part with a local
median leaves the spike, and the spike is flagged when it is large relative
to the local size of the third derivative: in other words, when v'' jumps
by much more than it changes over one grid step. A jump in v''' only (a
breakpoint of a C^2 spline) moves D3 between two levels of that size and is
not flagged.

Since the B_i form a partition of unity and reproduce linear functions with
the Greville abscissae c_i = x_i + 1.5h (Marsden's identity),
sum_i c_i B_i(x0) = x0: the spike-weighted mean of the stencil centers
recovers the kink location, exactly when v is piecewise quadratic near it.

For a solved model the detection is applied to the Bellman operator image
T V̂ of the fitted value function V̂, not to V̂ itself: V̂ is as smooth as
its basis and smears an unresolved kink, whereas T V̂ inherits the kinks of
the reward and of the constraints exactly.
=#

using BasisMatrices: SplineParams, LinParams, Basis

# Median of a vector (copies; not on a hot path)
function _median(v::AbstractVector{Float64})
    s = sort(v)
    m = length(s)
    return isodd(m) ? s[(m + 1) ÷ 2] : (s[m ÷ 2] + s[m ÷ 2 + 1]) / 2
end

# Kink locations from samples `y` of a function on the uniform grid with
# first point `lb` and step `h`
function _detect_kinks_sampled(y::AbstractVector{Float64}, lb::Float64,
                               h::Float64, threshold::Float64, window::Int)
    n = length(y)
    m = n - 3
    d3 = [(y[i+3] - 3 * y[i+2] + 3 * y[i+1] - y[i]) / h^3 for i in 1:m]
    centers = [lb + (i - 1 + 1.5) * h for i in 1:m]
    win(i) = max(1, i - window):min(m, i + window)

    # Smooth part removed by a local median, which a spike over three
    # stencils does not move
    r = [d3[i] - _median(d3[win(i)]) for i in 1:m]
    absd3, absr = abs.(d3), abs.(r)
    # Rounding of `y` alone gives |Δ³y| up to 8 eps max|y|
    floor_ = 800 * eps() * maximum(abs, y) / h^3
    flagged = [absr[i] > floor_ &&
               absr[i] > threshold * (_median(absd3[win(i)]) +
                                      _median(absr[win(i)]))
               for i in 1:m]

    # Group flagged stencils (allowing a one-stencil gap) and locate each
    # group by the spike-weighted mean of the stencil centers, over the
    # group widened by one stencil on each side
    kinks = Float64[]
    i = 1
    while i <= m
        if !flagged[i]
            i += 1
            continue
        end
        hi = i
        while hi + 1 <= m && (flagged[hi+1] || (hi + 2 <= m && flagged[hi+2]))
            hi += flagged[hi+1] ? 1 : 2
        end
        rng = max(1, i - 1):min(m, hi + 1)
        # The spike has the sign of the jump; residuals of the other sign
        # around it are rounding or smooth-part leftovers, not weights
        w = max.(sign(sum(r[rng])) .* r[rng], 0.0)
        # A jump in v' itself (C^0 kink) gives a spike of both signs with
        # zero sum; locate it by the centroid of the spike magnitude
        sum(w) > 0 || (w = abs.(r[rng]))
        push!(kinks, sum(w .* centers[rng]) / sum(w))
        i = hi + 2
    end
    return kinks
end

"""
    detect_kinks(v, lb, ub; n=1001, threshold=5.0) -> Vector{Float64}

Locate the kinks of the function `v` on `[lb, ub]`: points where `v` is
continuous with a continuous first derivative but its second derivative
jumps. For use with [`insert_breaks`](@ref) when the kink locations are not
known in advance.

The function is sampled on a uniform grid of `n` points and its third-order
divided differences are examined: a jump in `v''` makes them spike over the
three grid cells around it, while they stay of the size of `v'''` where `v`
is smooth. Each spike is located by the spike-weighted mean of the stencil
centers, which is exact for a function that is piecewise quadratic near the
kink and accurate to a fraction of the grid step otherwise.

# Arguments

- `v`: Function of one real variable, called as `v(s)` at the grid points.
- `lb::Real`, `ub::Real`: Bounds of the interval, `lb < ub`.
- `n::Integer`: Number of grid points (at least 30). The grid step
  `(ub - lb) / (n - 1)` sets the resolution: kinks closer than a few steps
  apart, or closer than a few steps to `lb` or `ub`, are not separated.
- `threshold::Real`: Detection threshold. A kink is reported when the
  divided-difference spike exceeds `threshold` times the local size of the
  third derivative (and of its fluctuations), i.e. when `v''` jumps by about
  `threshold` times more than it changes over one grid step. Raise it to
  suppress spurious detections in noisy functions; lower it to detect
  weaker kinks.

# Returns

- `Vector{Float64}`: Sorted kink locations, empty if none is found.

# Examples

```julia
detect_kinks(x -> max(x, 0.0)^2, -2.0, 6.0)   # ≈ [0.0]
detect_kinks(exp, -2.0, 6.0)                  # Float64[]
```
"""
function detect_kinks(v, lb::Real, ub::Real; n::Integer=1001,
                      threshold::Real=5.0)
    lb < ub || throw(ArgumentError("lb must be smaller than ub"))
    n >= 30 || throw(ArgumentError("n must be at least 30"))
    threshold > 0 || throw(ArgumentError("threshold must be positive"))
    grid = range(Float64(lb), Float64(ub), length=n)
    y = Float64[v(s) for s in grid]
    all(isfinite, y) || throw(ArgumentError(
        "v must be finite at the grid points"))
    return _detect_kinks_sampled(y, Float64(lb), Float64(step(grid)),
                                 Float64(threshold), 10)
end

_with_basis(solver::CollocationSolver{Algo}, basis::Basis) where {Algo} =
    CollocationSolver(basis; algorithm=Algo,
                      inner_solver=solver.inner_solver, tol=solver.tol,
                      max_iter=solver.max_iter)

_breaks_bounds(p::Union{SplineParams,LinParams}) =
    Float64(p.breaks[1]), Float64(p.breaks[end])

"""
    solve_with_kink_detection(cdp, solver; multiplicity=2, max_rounds=5,
                              n=1001, threshold=5.0, kwargs...)
        -> (res, kinks)

Solve `cdp` with a spline (or piecewise linear) basis while locating the
kinks of the value function and placing breakpoints there, for a model whose
kink locations are not known. When they are known, build the basis with
[`insert_breaks`](@ref) and call `solve` instead.

Starting from `solver.basis`, the model is solved, kinks are detected with
[`detect_kinks`](@ref) on the Bellman operator applied to the fitted value
function (which carries the kinks of the reward and of the constraints even
where the fitted value function smears them), breakpoints of multiplicity
`multiplicity` are inserted there into `solver.basis`, and the model is
solved again. This is repeated until the detected locations agree with the
breakpoints already inserted to within one detection grid step, or until
the model has been solved again `max_rounds` times (with a warning).

Only one-dimensional states are supported.

# Arguments

- `cdp::ContinuousDP`: The dynamic program to solve.
- `solver::CollocationSolver`: Solver configuration. Its basis must be
  one-dimensional with `SplineParams` or `LinParams`; the algorithm, inner
  solver and tolerances are kept for every round.
- `multiplicity::Integer`: Multiplicity of the inserted breakpoints, as in
  [`insert_breaks`](@ref); the default `2` suits a cubic spline and a kink
  with a jump in the second derivative. Must be `1` for `LinParams`.
- `max_rounds::Integer`: Maximum number of re-solves after the first solve.
- `n::Integer`, `threshold::Real`: Passed to [`detect_kinks`](@ref).
- `kwargs...`: Passed to every `solve` call (e.g. `verbose`).

# Returns

- `res::CDPSolveResult`: Solution with the final basis.
- `kinks::Vector{Float64}`: Kink locations at which breakpoints were
  inserted into the basis of `res` (empty if none was detected).
"""
function solve_with_kink_detection(cdp::ContinuousDP,
                                   solver::CollocationSolver;
                                   multiplicity::Integer=2,
                                   max_rounds::Integer=5, n::Integer=1001,
                                   threshold::Real=5.0, kwargs...)
    basis = solver.basis
    ndims(basis) == 1 || throw(ArgumentError(
        "solve_with_kink_detection supports one-dimensional states only"))
    max_rounds >= 1 || throw(ArgumentError("max_rounds must be at least 1"))
    n >= 30 || throw(ArgumentError("n must be at least 30"))
    threshold > 0 || throw(ArgumentError("threshold must be positive"))
    # Validate the basis type and the multiplicity before solving
    insert_breaks(basis, 1, (); multiplicity=multiplicity)
    lb, ub = _breaks_bounds(basis.params[1])
    h = (ub - lb) / (n - 1)

    s_grid = collect(range(lb, ub, length=n))
    res = solve(cdp, solver; kwargs...)
    kinks = Float64[]  # breakpoints inserted into the basis of `res`
    for round in 0:max_rounds
        TV = res(s_grid)[1]
        all(isfinite, TV) || throw(ArgumentError(
            "the Bellman operator image must be finite on the basis domain"))
        new = filter(k -> lb < k < ub,
                     _detect_kinks_sampled(TV, lb, h, Float64(threshold), 10))
        length(new) == length(kinks) && all(abs.(new .- kinks) .<= h) &&
            return res, kinks
        round == max_rounds && break
        kinks = new
        new_basis = insert_breaks(basis, 1, kinks; multiplicity=multiplicity)
        res = solve(cdp, _with_basis(solver, new_basis); kwargs...)
    end
    get(kwargs, :verbose, 2) >= 1 && @warn(
        "kink locations did not stabilize in $max_rounds rounds")
    return res, kinks
end
