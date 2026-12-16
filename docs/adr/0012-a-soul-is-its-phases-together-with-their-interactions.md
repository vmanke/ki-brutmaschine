# A Soul is its phases together with their interactions

ADR 0009 stores a Soul as integer phases, one per hypothesis family, and the glossary called
it "a Worker's hidden, inherited phases". That reads as if the Soul were a phase vector and
nothing else. It is not: the phases a Worker holds at any moment are set by other Workers, by
Observation during the Run and by Imprinting at birth, each as strongly as a Coupling strength
κ says. Two Workers with the same birth Soul end the Run with different current Souls when
they meet different Workers. This record fixes the words for that and states the interactions
with the formulas of `src/cascade/soul.rs`. It changes no code, no setting and no log; every
rule here was decided in ADR 0009 (Q44, Q60, Q69 a, Q73 a) and is only gathered.

**The words.** `CONTEXT.md` now defines the Soul as the phases together with the Soul
interactions that move them, and names "phase vector" alone as a word to avoid. A Soul
interaction moves one Worker's Soul toward the current Soul of another by that other's κ.
There are two, Observation and Imprinting; Imprinting gets its own entry instead of a
sentence inside Upbringing. Souletics is no Soul interaction: it copies or mixes birth Souls
by coins and steps that no κ scales. The code name `phase_state` and the type `PhaseState`
stay; they name the stored phases, which is what they hold.

**The phase gap.** A phase is an integer p in 0..=65535 for the angle 2πp / 65536. The gap
from phase a to phase b is

    Δ(a → b) = ((b − a) mod 65536), minus 65536 when that is at least 32768,

so Δ lies in −32768..=32767 and at exactly half a turn it is the step down (`phase_gap`).

**Observation (`observation`, applied in `arena.rs`, `apply_observations`).** Observer O with
Coupling strength κ_O in thousandths, 0..=1000, observes Worker T. For each family f, with
Δ_f = Δ(T_f → O_f) taken from the phases before this Observation:

    T_f' = T_f + round(κ_O · Δ_f / 1000)   (mod 65536)
    O_f' = O_f − round(κ_O · Δ_f / 2000)   (mod 65536)

Both roundings are half away from zero, in integers (`coupling_step`). Only the observer's κ
enters; the observed Worker's κ plays no part. At κ_O = 0 nothing moves. At κ_O = 1000 T takes
O's phases and O moves half the gap toward T's old phase. A family that only one of the two
Souls has does not move. The test `one_observation_by_the_rule` checks these numbers by hand.

Who observes whom: in a Stage vote, each judge observes the Workers of its Stage that wrote
the two answers it judged; in the peer round, the judging Worker observes the authors of both judged
answers in the other Cascades. A judgment without a reply observes nothing, the select phase
never observes, and a Worker never observes itself. Souls are frozen during a generation. The
Observations are recorded with the evaluation and applied at the commit, first those of the
Stage votes and then those of the peer round, one after another in log order. So the result
does not depend on the thread count. A `souls` event lists every Worker whose current Soul
changed.

**Imprinting (`imprint`, `upbringing::imprinted`).** A child Worker answers its first search
task with its birth Soul B. Then, for each of its source Workers S_1, S_2 (one, or two after a
crossover) in parent order, with current Soul S_k and Coupling strength κ_k:

    B ← B + round(κ_k · Δ(B → S_k) / 1000)   per family (mod 65536)

This is the observed side of an Observation by the source; the source does not move, and no
model is called. The result is the imprinted Soul. It answers the child's other search tasks
and starts its current Soul. The test `imprinting_is_the_observed_side_of_an_observation`
checks that `imprint` equals the observed side of `observation` for κ in {0, 1, 200, 999,
1000}.

**What an Observation does to the gap (our calculation).** Without rounding and wrapping, the
gap after one Observation is

    Δ' = Δ(T' → O') = Δ · (1 − 3κ_O / 2000).

The factor lies between −1/2 (κ_O = 1000) and 1 (κ_O = 0). So the gap never grows: one
Observation brings two phases closer, never further apart. The factor is 0 at κ_O = 2000/3,
about 667, where both meet; above it the observer overshoots, and at κ_O = 1000 the gap flips
its sign and halves. The test shows this: 150 degrees before, 75 degrees after. Imprinting
gives Δ' = Δ · (1 − κ/1000), between 0 and 1. With rounding the step may be one unit off.

**Consequence: the interactions align.** Neither Soul interaction ever widens a gap. Repeated
Observations among the Workers of one Stage therefore tend to raise the coherence of their vote
phasors. This is a Kuramoto-like coupling (Acebrón et al. 2005), with two differences that are
choices of the model: the step is linear in the wrapped gap, not its sine, and it is applied in
discrete, integer steps at the commit. The note `.scratch/seelen-modell/research-
wechselwirkung.md` collects findings that aligning interaction lowers diversity (Lorenz et al.
2011). The step 2 pilot measured a mean vote coherence of 0.886 in arm K (κ fixed at 0), from
inheritance alone, and 0.946 in arm S (`docs/pilot-step2/README.md`); the pilot was not built
to test the difference. An interaction that rewards differences would be a new design and needs
its own record.

**What a Soul interaction leaves alone.** It changes no birth Soul, so a parent passes on only
what it was born with (Q65), and no gene, so a member's id never changes. The Character is
computed from the current Soul each time, so it follows every interaction without being
stored. κ itself never moves by an interaction; it changes only by Souletics, from parent to
child.

Status: accepted on 2026-12-16 as documentation of the code at commit 1073961. It supersedes
nothing in ADR 0009 and ADR 0011.

Rejected: a new name such as "phase state" for the Soul and keeping "Soul" for something
larger (every log, test, report and `--soul` arm already uses "Soul" for what the code
holds); counting Souletics as a third Soul interaction (no κ scales it, and it reads birth
Souls, never current ones).
