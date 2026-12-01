# Grid runs can give partial credit, so that runs with real models get a selection signal

The first runs with real models (`docs/ERGEBNISSE_STUFE2C_ERSTE_LAEUFE.md`) left the
selection without a signal: with `qwen2.5:7b`, 40 of 52 Cascades solved none of the 12
search puzzles and the other 12 exactly one. A grid answer scored 1 when it equalled the truth
and 0 otherwise, so a Cascade that got most cells right scored the same as one that answered
nothing. Step 1 showed that breeding works when the signal is good (`docs/STEP1_CIRCUITS.md`,
section 7). This record adds a grid domain with partial credit. The code is
`PartialGridDomain` in `src/cascade/domain.rs`.

**The score.** An exact answer scores 1. A wrong answer of the right shape scores
`PARTIAL_WEIGHT · (a − b) / (1 − b)`, where `a` is the share of its cells equal to the truth
and `b` the same share for the test input copied unchanged; it scores 0 when `a ≤ b`, when
the shape differs and when the input already equals the truth. `PARTIAL_WEIGHT` is 0.5. So
copying the input earns nothing, every cell beyond it earns a little, and one exact answer
outweighs any partial one. The split into a shaped similarity term and a bonus for the exact
answer follows the reward of JaxARC (Aadam, Verma and Abdel-Mottaleb, arXiv:2601.17564,
section on reward structures). The weight 0.5 and the baseline of the copied input are our
choices and stand in no source.

**What stays.** Prompts, panels, judges, the simulated model and the solved count are those of
`GridDomain`; `solved` and `correct` still mean an exact answer. Fitness reads the graded
value, as for circuits (`tally` and the fitness in `src/cascade/arena.rs`). A grid run
without partial credit writes the same bytes as before: its config leaves the domain out.

**How a run asks for it.** `brut-breed --domain grid-partial`, or `"domain": "grid_partial"` in
`--config`. Souls are refused on this domain, and promotion stays with plain grid runs
(ADR 0004, ADR 0006).

**Judges.** In the same runs the judges picked the right answer in 6 of 18 cases (32B) and 7 of
11 (7B), which the report cannot tell from a coin toss. Their weight in fitness is the
setting `judge_weight` (default 0.2); a run with real models can set it to 0 in `--config`, so
that fitness rests on the graded answers alone.
