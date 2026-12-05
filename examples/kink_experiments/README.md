# Kink experiments

Experiments on approximating value functions with kinks by cubic splines,
for the breakpoint tools `insert_breaks` (kink location known) and
`detect_kinks` / `solve_with_kink_detection` (location unknown).

Run each script from the repository root, for example:

```
julia --project=. examples/kink_experiments/exp1_known_vs_plain.jl
```

On a laptop, exp1 and exp4 each take about 30 s, exp2 takes 1–2 min, and exp3
takes about 1 min.

## Test models (`kink_common.jl`)

Both test models are one-dimensional savings problems whose value function
has a kink (C^1, with a jump in V'') at a state `k_0`:

- `savings_model` (exp1–3) has a smooth borrowing penalty
  `-(kappa/2) min(a, 0)^2` on current assets, on the domain [-2, 6]. Here
  `k_0 = 0`, which is KNOWN from the reward.
- `constraint_model` (exp4) has a hard borrowing constraint `a' >= 0`, on the
  domain [0, 6]. Here `k_0` is the state below which the constraint binds. It
  is UNKNOWN before solving, so `insert_breaks` alone cannot be used.

In both models the kink propagates to a chain `k_0, k_1, k_2, ...` with
decaying jumps. `k_{j+1}` is the state whose optimal saving is `k_j`.

The reference solution is a fine spline (1601 breakpoints) with double
breakpoints on the chain. The chain is computed by inverting the reference
policy, independently of the detector. `kink_common.jl` also defines the
accuracy metrics:

- errors of the fitted value function and the interpolated policy on a fine
  test grid, overall and near/far from `k_0`;
- the Bellman residual;
- the error of simulated paths.

## Experiments

| Script | Question | Compared |
|---|---|---|
| `exp1_known_vs_plain.jl` | How much does a breakpoint at the KNOWN kink help? | even spline / single knot at 0 / double knot at 0, over n; convergence order; dependence on the kink strength kappa |
| `exp2_detection_accuracy.jl` | How well does the kink search work? | Synthetic Monte Carlo (A1–A5) and the DP against the true kink chain (B), detailed below |
| `exp3_detected_vs_plain.jl` | Does the spline with detection predict better than without? | plain / plain with the same number of coefficients / detected / oracle (true locations) / known (`a = 0` only), over n and kappa |
| `exp4_constraint_kink.jl` | Does detection work for a kink created by a binding constraint, at a location unknown a priori? | true kink chain; detected vs true kinks; plain / plain +dof / detected / oracle; a kink close to the domain boundary (beta = 0.92) and the detection grid size |

The parts of exp2 are:

- **A1–A2**: detection rate and location error against the kink strength and the grid size.
- **A3**: false positives against the threshold.
- **A4**: noise.
- **A5**: C^0 kinks.
- **B**: detected kinks in the DP, compared with the true kink chain.

In exp2, the strength of a kink is `rho = |J| / (max|v'''| h)`. It is the jump
in `v''` relative to how much `v''` changes over one detection grid step `h`.

## Main findings (Julia 1.13, December 2026)

- **exp1**: a double breakpoint at the known kink reduces the max value error
  by a factor of 40–470 for n = 12–96. A single breakpoint (the spline stays
  C^2) helps much less. Without treatment the convergence order is about 1.4
  (4 for a smooth function). With the double breakpoint at 0 the error
  stalls around 1e-4 for n = 24–48: the unresolved propagated kinks then
  dominate.
- **exp2**:
  - Detection is reliable for `rho >= 10` and partial at `rho = 5`, which is
    the default threshold.
  - The location error is below 0.01 h, and it is exact for piecewise
    quadratics.
  - There were no false positives on 500 random smooth functions at
    threshold >= 3.
  - Detection is robust to noise of up to 1e-7 in the function values.
  - In the DP, `k_0` is always found and `k_1` usually. Whether weaker
    propagated kinks are found is not monotone in the basis size. For
    example, at kappa = 1, n_basis = 24 finds `k_0`–`k_4` plus one false
    positive at 0.4215, while n_basis = 48 finds only `k_0`.
  - Kinks closer than about 4 grid steps merge. An example is
    `k_1 = 0.029` at kappa = 20 with n_basis = 16.
- **exp3**:
  - Detection reduces the max value error by a factor of 40–2000 compared with
    the plain spline. The reduction is about as large against a plain spline
    with the same number of coefficients.
  - The accuracy matches the oracle with the true locations, within 5%.
  - From n = 32 onward, detection also beats the double breakpoint at the
    known `a = 0` alone, by up to 13 times, because it also captures the
    propagated kinks.
- **exp4** (constraint kink):
  - With beta = 0.7, the binding point `k_0 = 0.1725` is found within
    0.1 h for every basis size. So are `k_1`–`k_3`, and `k_4` from
    n_basis = 24. There were no false positives.
  - Detection reduces the max value error by a factor of 10–70 compared with
    the plain spline, and by 7–60 with the same number of coefficients. The
    accuracy matches the oracle.
  - A kink 4.4 grid steps from the boundary (beta = 0.92, `k_0 = 0.0265`) is
    still located to within 0.003 h.
  - A finer detection grid (n = 4001) produced false positives near 0.42–0.49,
    between the weak chain kinks `k_4` and `k_5`. This is the same kind of
    false positive as in exp2 at kappa = 1.
  - The policy error (x max) improves less than the value error. At `k_0` the
    policy itself has a C^0 kink (a' = 0, then increasing), which a double
    breakpoint (C^1) cannot represent.
