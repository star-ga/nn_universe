# Tier statistics on a deterministic MIND sort (note, 2026-11-29)

**Status:** future work, listed in Stage 3 of `docs/ROADMAP.md`. It is not part of the
submitted paper or of V12. No code in this repository changes yet.

## What the current code does

`experiments/v12_partition_invariant/run.py` computes three statistics for each
(substrate, seed). Each function converts the FIM diagonal to float64, keeps the
entries `>= 0`, and sorts the full array with `np.sort`:

- `gini` needs the full sorted order (it takes a cumulative sum).
- `top_k_mass` needs only the largest 1% of the entries.
- `t1_t3` needs only the bottom 50% and the top 1%.

So each array is sorted three times. One full sort is enough for `gini`, and a
selection is enough for the other two. Many `experiments/v9_*` scripts use the same
pattern.

## What a MIND path gives

1. **The same bits on CPU, GPU, TPU and NPU, each with a run record.** A sort is exact, but the sums after it are float sums, and their order changes with the numeric library and the CPU. MIND fixes the sort and the summation order. A substrate with no run record is unverified.
2. **One sort per array instead of three,** plus a selection path for top-1% mass and T1/T3.
3. **A large real user for MIND `std/sort`.** The V12 language models have billions of
   parameters, so one FIM diagonal can have more than 2^32 entries.

## What this needs from MIND `std/sort`

- **Float keys.** After the `>= 0` filter, the IEEE-754 bit patterns of non-negative
  float64 values sort in the same order as unsigned 64-bit integers. So `sort_u64` on the
  bits is correct if `-0.0` is changed to `+0.0` first (its sign bit would put it last).
  A general `sort_f64` / `sort_f32` with a stated NaN rule serves other users.
- **64-bit lengths and indices.**
- **A selection entry point** (k-th element and top-k) next to the full sort.
- **A deterministic summation** for the cumulative sum and the means.

## Rails

- The V12 scripts and `docs/preregistration_v3.md` stay unchanged. The preregistration locks
  the scripts and the decision rules before compute. The V12 verdicts come from the
  locked numpy pipeline.
- The MIND path is a cross-check. It runs after the V12 verdicts are recorded, and it
  uses the same statistic definitions.
- Pass criteria, fixed before the first comparison:
  1. On the same input, the MIND sorted array is byte-identical to the `np.sort` output
     (both sides map `-0.0` to `+0.0` first).
  2. The MIND statistics are bit-identical on CPU (two architectures), GPU, TPU and NPU,
     each with a run record. A substrate with no run record is UNVERIFIED.
  3. The MIND statistics agree with the numpy float64 values within a stated tolerance.
- This public repository holds no timings and no comparisons with other languages.
