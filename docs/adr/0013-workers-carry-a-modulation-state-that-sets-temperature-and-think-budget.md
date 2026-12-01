# Workers carry a modulation state that sets their temperature and think budget

The phase Soul of step 2 acts only where a Stage's judges split (ADR 0009). The spec
`.scratch/seelen-modell/spec-neuromodulation.md` (candidate N) proposes a state that acts in
every call, after the roles Doya gives the neuromodulators (Doya 2002,
doi:10.1016/s0893-6080(02)00044-8). The owner chose all four levels, sharing within a Stage
and the name Modulationszustand, `modulation` in code. The code is
`src/cascade/modulation.rs` and its use in `src/cascade/arena.rs`.

**The state.** Every Worker carries `expect`, `explore` and `horizon`, and three inherited
gains `update`, `k_explore` and `k_horizon`, all integers in thousandths. After a graded
answer with value g: `delta = g − expect`, `expect` moves by `update · delta`, `explore` by
`−k_explore · delta` and `horizon` by `−k_horizon · delta`, each clamped to 0..=1000. Its
requests use `temperature = 1.5 · explore` and `think_tokens = 4096 · horizon`, kept within
the bounds of its Stage.

**What is inherited.** The baselines of `explore` and `horizon` are the Worker's Traits
`temperature` and `think_tokens`. The genetic operators already copy, cross and mutate them,
so they need no second copy. The gains pass at birth: one source Worker's gains are copied,
several are averaged, and each gain then takes a uniform step in `−drift..=drift`. A seed
Worker, and a Worker without sources, gets the configured `seed_gains`. The levels are never
inherited; they start at the baselines and `expect` at 500.

**The interaction.** With `share` on, an answer that n Workers of one Stage gave earns each of
them g / n, so agreeing Workers learn from a lower grade and raise `explore`.

**When the levels move.** A newborn's search panel runs in waves of `wave` tasks. Within a
wave the tasks run in parallel under the levels the wave starts with. After it, in panel
order, each Worker learns from the grade of its own answer on each task. With `wave` 1 the
levels move after every task, as the spec says; a larger wave trades that for parallel
calls. The waves follow the panel order, so a run does not depend on the thread count. The
member keeps the final levels, its `born` event logs them, and its later requests, as a peer
judge and on the select panel, go out under them. Nothing after the birth moves them.

**Where it runs.** On grids with partial credit (ADR 0012), so that g is graded. The simulated
model reads temperature and think budget (`src/cascade/sim.rs`), so the state acts in the
simulator too. The config check refuses it on any other domain. Promotion stays with plain grid
runs (ADR 0012), so no promoted Cascade loses the levels it was evaluated with.

**What stays.** A run without `"modulation"` in its config writes the same bytes as before:
the config, the members and the `born` events leave it out. The genome is unchanged, so the
ids of Cascades are too.

**Placeholders.** `seed_gains` 300, 500, 500, `drift` 50 and `wave` 1 are our choices and stand
in no source; a pilot sets them.
