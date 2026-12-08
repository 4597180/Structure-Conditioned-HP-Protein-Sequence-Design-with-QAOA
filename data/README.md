# `data/` — aggregated results

Tabular source of every number reported in *Structure-Conditioned HP Protein
Sequence Design with QAOA*. Code lives in the companion repository
<https://github.com/4597180/Structure-Conditioned-HP-Protein-Sequence-Design-with-QAOA>
(release `v1.0`).

The data come in two layers:

| Layer | Location | Content |
|---|---|---|
| Aggregated (this folder) | 15 CSV files, 789 KB | one row per run, plus per-condition and per-target aggregates. Every table and every plotted summary statistic in the paper is derived from these files. |
| Run-level | release asset `SCHPSD-QAOA_data_v1.0.zip` (20.9 MB, 1746 files) | per-run directories with the full final distribution over all `2^N` basis states, per-generation traces, optimised circuit angles, problem definitions and run logs. |

All values come from exact state-vector simulation. No quantum hardware and no
shot sampling are involved, so every probability is exact up to floating-point
precision.

## Files

| File | Rows | Content |
|---|--:|---|
| `exp1_batch_summary.csv` | 10 | Exp. 1 — four methods (QAOA, HEA, random, SA) side by side, one row per optimiser seed |
| `exp2_depth_summary.csv` | 90 | Exp. 2 — per-run results, `p = 1...9` x 10 seeds |
| `exp2_depth_summary_by_p.csv` | 9 | Exp. 2 — aggregated per depth (mean / s.d. / median / min / max) |
| `exp2_convergence_summary.csv` | 1809 | Exp. 2 — per-generation optimisation trace |
| `exp3_problem_summary.csv` | 3 | Exp. 3 — problem definition per lattice size, with Ising round-trip check |
| `exp3_size_summary.csv` | 3 | Exp. 3 — aggregated per size, with 95 % confidence intervals |
| `exp3_run_summary.csv` | 30 | Exp. 3 — per-run results, 3 sizes x 10 seeds |
| `exp4_target_catalog.csv` | 5 | Exp. 4 — the five target structures T01–T05: contact signature and coordinates |
| `exp4_problem_summary.csv` | 5 | Exp. 4 — per-target qubit count, `G*`, degeneracy, Ising mapping error |
| `exp4_target_summary.csv` | 5 | Exp. 4 — aggregated per target, with 95 % confidence intervals |
| `exp4_run_summary.csv` | 50 | Exp. 4 — per-run results, 5 targets x 10 seeds |
| `exp4_correlation_summary.csv` | 12 | Exp. 4 — Spearman correlation between problem descriptors and outcomes |
| `exp4_convergence_summary.csv` | 5025 | Exp. 4 — per-generation optimisation trace |
| `exp5_condition_summary.csv` | 4 | Exp. 5 — aggregated per ansatz condition, with enrichment factor |
| `exp5_run_summary.csv` | 40 | Exp. 5 — per-run results, 4 ansatz conditions x 10 seeds |


## Experiment conditions

| Exp. | Lattice | Depth | Seeds | Runs | Fixed settings |
|---|---|--:|---|--:|---|
| 1 | 3x3 (9 qubits) | `p = 6` | 46–55 | 10 | `problem_seed = 12345`; four methods per seed |
| 2 | 3x3 | `p = 1...9` | 46–55 | 90 | `problem_seed = 12345`, population 40, 200 generations |
| 3 | 3x3 / 3x4 / 4x4 | `p = 5` | 46–55 | 30 | `problem_seed = 12345`, 10 trainable parameters |
| 4 | 3x3 | `p = 5` | 46–55 | 50 | five targets T01–T05, `problem_seed = 12345`, `target_seed = 20260918` |
| 5 | 3x3 | `p = 6` | 46–55 | 40 | four conditions: `QAOA-p6` (12 params), `Compact-HEA12` (12), `HEA-L1` (18), `HEA-L2` (36); 201 generations |

The search strategy in every experiment is the same random-parameter search
(population 40, 200 generations, mutation rate 0.15, crossover rate 0.7,
tournament size 3, elite size 6), so wall-clock differences reflect circuit
evaluation cost alone.

## Units and conventions

- **`P(G*)` is a fraction in `[0, 1]`, not a percentage.** Multiply by 100 for
  the percentages quoted in the text and plotted in the figures. `0.4150`
  means 41.50 %.
- **`<G>` is negative and lower is better.** It is the expected number of
  favourable contacts over the final distribution; the optimum `G*` is the most
  negative attainable value.
- `uniform_P_Gstar` is the hit probability under the uniform distribution,
  `n_opt / 2^n` (0.001953125 = 1/512 for 3x3 with a unique optimum; 0.005859375
  = 3/512 where the optimum is three-fold degenerate).
- `entropy_bits` is the Shannon entropy of the final distribution in bits;
  `N_eff = 2^entropy_bits` is the effective number of occupied states.
- Time columns (`time_sec`, `runtime_seconds`) are wall-clock seconds on a
  single CPU core.
- `-inf` in `samples_for_95pct_hit` means the cumulative hit probability never
  reaches 95 %, which happens when `sample_hit_rate = 0`. `nan` in
  `exp4_correlation_summary.csv` means the correlation is undefined because one
  descriptor is constant across the five targets.
- `run_dir` values are archive-relative, e.g.
  `3x3_p6_prob12345_batch_20260916_133853/seed_46`.

## Field dictionary

| Field | Meaning |
|---|---|
| `seed`, `optimizer_seed` | seed of the random-parameter search |
| `problem_seed`, `target_seed` | seed that fixes the HP sequence / target geometry |
| `n`, `n_qubits`, `n_states` | qubit count and Hilbert-space size `2^n` |
| `p`, `layers_p` | QAOA depth |
| `n_params`, `n_parameters` | number of trainable angles (2`p` for QAOA) |
| `population`, `generations` | random search settings |
| `G_star` | optimal objective value (most negative contact count) |
| `G_uniform` | `<G>` under the uniform distribution |
| `n_opt` | degeneracy of the optimum |
| `uniform_P_Gstar` | `n_opt / 2^n` |
| `expG`, `final_expG` | `<G>` of the final distribution |
| `P_Gstar`, `final_P_Gstar` | probability mass on any optimal configuration (fraction) |
| `entropy_bits` | Shannon entropy of the final distribution, bits |
| `N_eff` | effective number of occupied states, `2^H` |
| `normalized_progress` | `(<G> - G_uniform) / (G* - G_uniform)`, 0 at uniform, 1 at optimum |
| `relative_energy_gap` | `(<G> - G*) / abs(G*)` |
| `absolute_energy_gap` | `<G> - G*` |
| `m95_samples`, `samples_for_95pct_hit` | samples needed for 95 % cumulative hit probability |
| `sample_hit_rate` | single-shot hit probability |
| `P_Gstar_enrichment` | `P_Gstar_mean / uniform_P_Gstar` |
| `top_sequence`, `top_state` | highest-probability configuration |
| `top_probability`, `top_G` | its probability and objective value |
| `best_sampled_G` | best objective value seen in the sampling audit |
| `objective_evaluations` | circuit evaluations spent by the search |
| `time_sec`, `runtime_seconds` | wall-clock seconds |
| `ising_max_error` | max round-trip error of the Ising mapping |
| `spearman_rho`, `p_value` | Spearman correlation and two-sided p value |
| `contact_signature`, `problem_hash` | hash identifying the target geometry |
| `ci95`, `ci95_half` | 95 % confidence interval (half-width) |
| `status`, `error` | run outcome and traceback, if any |

## Which file feeds which item

Figure and table numbers follow the submitted manuscript.

| Manuscript item | File |
|---|---|
| Figure 3a–b (convergence) | per-generation traces in the archive; `exp1_batch_summary.csv` for endpoints |
| Figure 3c–d | `exp1_batch_summary.csv` (30 of 40 rows; SA has no `P(G*)`) |
| Figure 6, Figure 11 | `exp2_depth_summary.csv`, `exp2_depth_summary_by_p.csv` |
| Figure 7 | `exp5_condition_summary.csv`, `exp5_run_summary.csv` |
| Figure 8, Figure 11 | `exp3_size_summary.csv`, `exp3_run_summary.csv` |
| Figure 9 | `exp4_target_summary.csv`, `exp4_run_summary.csv` |
| Figure 10 (cross-experiment) | Exp. 1–4 run summaries + `exp5_run_summary.csv` |
| Tables S2–S5 | aggregated views of the `*_summary.csv` files above |
| Figures S8, S12 (convergence) | `exp2_convergence_summary.csv`, `exp4_convergence_summary.csv` |

## Reading the files

```python
import pandas as pd

df = pd.read_csv("data/exp2_depth_summary_by_p.csv")
print(df[["p", "final_P_Gstar_mean", "final_expG_mean", "time_sec_mean"]])
```

Every file is plain UTF-8 CSV with a single header row and no index column.
Rows are sorted by the leading identifier (`seed`, `p`, `target_id` or
`condition`).

## Integrity
- The archive's `_data_provenance.txt` records, figure by figure, which CSV and
  which rows each panel was drawn from, including every axis or marker
  convention that departs from raw values.
