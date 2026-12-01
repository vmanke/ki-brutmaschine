//! The Modulationszustand of a Worker (candidate N, `.scratch/seelen-modell/spec-neuromodulation.md`).
//!
//! Every Worker carries three lived levels: `expect`, its estimate of its own grade; `explore`,
//! which sets the request temperature; and `horizon`, which sets the think budget. After each
//! graded answer with value g, `delta = g - expect` moves them (spec, section 2):
//!
//! - `expect  <- expect + update * delta`
//! - `explore <- clamp(explore - k_explore * delta)`
//! - `horizon <- clamp(horizon - k_horizon * delta)`
//!
//! The roles follow Doya (2002, doi:10.1016/s0893-6080(02)00044-8): `delta` the dopamine-like
//! error of the reward prediction, `explore` the noradrenaline-like randomness of action
//! selection, `update` the acetylcholine-like speed of memory update, and `horizon` the
//! serotonin-like time scale. The mapping onto temperature and think budget is our choice.
//!
//! The baselines of `explore` and `horizon` are the Worker's inherited Traits `temperature`
//! and `think_tokens`; the genetic operators pass them on as before. The three gains are
//! inherited here (`inherit`). Within a Stage an answer that n Workers gave earns g / n, so
//! agreeing Workers learn from a lower grade (fitness sharing, spec section 4).
//!
//! All values are integers in thousandths, so the log and every update are exact. Pure
//! computation: no files, no network, no clock.
#![forbid(unsafe_code)]

use rand::Rng;
use rand_chacha::ChaCha8Rng;
use serde::{Deserialize, Serialize};

use crate::cascade::genome::{
    Cascade, CascadeLimits, TEMPERATURE_MAX, TEMPERATURE_MIN, THINK_TOKENS_CEILING, Worker,
};
use crate::util::{BrutError, Result};

/// One whole in thousandths: the upper end of every level and gain.
pub const ONE: u16 = 1000;

/// The inherited gains of a Worker, in thousandths of one.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Gains {
    /// How fast `expect` follows the grades.
    pub update: u16,
    /// How strongly a prediction error moves `explore`.
    pub k_explore: u16,
    /// How strongly a prediction error moves `horizon`.
    pub k_horizon: u16,
}

impl Gains {
    /// The gains as an array, in field order.
    fn to_array(self) -> [u16; 3] {
        [self.update, self.k_explore, self.k_horizon]
    }

    fn from_array(a: [u16; 3]) -> Gains {
        Gains {
            update: a[0],
            k_explore: a[1],
            k_horizon: a[2],
        }
    }

    /// True when every gain is at most `ONE`.
    pub fn in_range(&self) -> bool {
        self.to_array().iter().all(|&v| v <= ONE)
    }
}

/// The lived levels of a Worker, in thousandths of one.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Levels {
    pub expect: u16,
    pub explore: u16,
    pub horizon: u16,
}

/// A Worker's Modulationszustand: its inherited gains and its lived levels.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Modulation {
    pub gains: Gains,
    pub levels: Levels,
}

/// The settings of a Run with the Modulationszustand.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ModulationConfig {
    /// The gains of every seed Worker, and of a child Worker without sources.
    pub seed_gains: Gains,
    /// The largest step of a gain at a birth, in thousandths.
    pub drift: u16,
    /// Divide a grade by the number of Workers of the Stage that gave the same answer.
    pub share: bool,
    /// Tasks run in parallel between two updates; 1 updates after every task, as the spec
    /// says.
    pub wave: usize,
}

impl Default for ModulationConfig {
    /// Placeholder values; a pilot sets them.
    fn default() -> Self {
        ModulationConfig {
            seed_gains: Gains {
                update: 300,
                k_explore: 500,
                k_horizon: 500,
            },
            drift: 50,
            share: true,
            wave: 1,
        }
    }
}

impl ModulationConfig {
    /// Refuse settings outside their ranges.
    pub fn check(&self) -> Result<()> {
        let bad = |m: &str| Err(BrutError::Invalid(format!("modulation: {m}")));

        if !self.seed_gains.in_range() {
            return bad("a seed gain is above 1000");
        }

        if self.drift > ONE {
            return bad("the drift is above 1000");
        }

        if self.wave == 0 {
            return bad("the wave must hold at least one task");
        }

        Ok(())
    }
}

/// `a * b / 1000`, rounded half away from zero.
fn scaled(a: i64, b: i64) -> i64 {
    let p = a * b;

    (p + p.signum() * 500) / 1000
}

/// `v` clamped to 0..=ONE.
fn clamp_one(v: i64) -> u16 {
    v.clamp(0, i64::from(ONE)) as u16
}

/// A level in thousandths from `x / max`, rounded to the nearest thousandth.
fn thousandths(x: f64, max: f64) -> u16 {
    clamp_one((x / max * 1000.0).round() as i64)
}

/// The starting levels of a Worker: its baselines from its Traits, and `expect` at one half.
pub fn start(w: &Worker) -> Levels {
    Levels {
        expect: ONE / 2,
        explore: thousandths(f64::from(w.traits.temperature), f64::from(TEMPERATURE_MAX)),
        horizon: thousandths(
            f64::from(w.traits.think_tokens),
            f64::from(THINK_TOKENS_CEILING),
        ),
    }
}

/// The levels after one graded answer with value `grade` in thousandths.
pub fn step(levels: Levels, gains: Gains, grade: u16) -> Levels {
    let delta = i64::from(grade.min(ONE)) - i64::from(levels.expect);

    Levels {
        expect: clamp_one(i64::from(levels.expect) + scaled(i64::from(gains.update), delta)),
        explore: clamp_one(i64::from(levels.explore) - scaled(i64::from(gains.k_explore), delta)),
        horizon: clamp_one(i64::from(levels.horizon) - scaled(i64::from(gains.k_horizon), delta)),
    }
}

/// A grade value in [0, 1] in thousandths.
pub fn grade_thousandths(value: f64) -> u16 {
    thousandths(value.clamp(0.0, 1.0), 1.0)
}

/// The gains of a child Worker from those of its source Workers: none gives `seed`, one is
/// copied, several are averaged gain by gain; then every gain takes a uniform step in
/// `-drift..=drift` and is clamped to 0..=ONE. The draws come from `rng`, three per Worker
/// whatever the sources, so the stream does not depend on them.
pub fn inherit(sources: &[Gains], seed: Gains, drift: u16, rng: &mut ChaCha8Rng) -> Gains {
    let base: [u16; 3] = match sources.len() {
        0 => seed.to_array(),
        n => {
            let mut sum = [0i64; 3];

            for g in sources {
                for (s, v) in sum.iter_mut().zip(g.to_array()) {
                    *s += i64::from(v);
                }
            }

            let n = n as i64;

            sum.map(|s| clamp_one((2 * s + n) / (2 * n)))
        }
    };
    let d = i64::from(drift);
    let mut out = [0u16; 3];

    for (o, b) in out.iter_mut().zip(base) {
        let s = rng.random_range(-d..=d);

        *o = clamp_one(i64::from(b) + s);
    }

    Gains::from_array(out)
}

/// The grade each Worker learns from on one task, in Stage order over all Stages. A Worker
/// without a usable answer learns from 0. With `share`, an answer that n Workers of the same
/// Stage gave earns its grade divided by n.
pub fn learned_grades<A: PartialEq>(
    widths: &[usize],
    answers: &[Option<A>],
    grades: &[u16],
    share: bool,
) -> Vec<u16> {
    let mut out = Vec::with_capacity(answers.len());
    let mut first = 0;

    for &width in widths {
        let end = (first + width).min(answers.len());

        for j in first..end {
            let g = grades.get(j).copied().unwrap_or(0);
            let n = match (&answers[j], share) {
                (Some(a), true) => answers[first..end]
                    .iter()
                    .filter(|b| b.as_ref() == Some(a))
                    .count() as u16,
                _ => 1,
            };

            out.push(g / n.max(1));
        }

        first = end;
    }

    out
}

/// The Cascade as its Workers send their requests under `levels`, in Stage order: each
/// Worker's temperature is `TEMPERATURE_MAX * explore` and its think budget
/// `THINK_TOKENS_CEILING * horizon`, kept within the bounds of its Stage. Only the requests
/// read this copy; the genome keeps the baselines.
pub fn acting(c: &Cascade, levels: &[Levels], limits: &CascadeLimits) -> Cascade {
    let mut out = c.clone();
    let mut it = levels.iter();

    for (k, stage) in out.stages.iter_mut().enumerate() {
        for w in &mut stage.workers {
            let Some(l) = it.next() else {
                return out;
            };
            let t = TEMPERATURE_MAX * f32::from(l.explore) / f32::from(ONE);
            let think = u64::from(THINK_TOKENS_CEILING) * u64::from(l.horizon) / u64::from(ONE);

            w.traits.temperature = t.clamp(TEMPERATURE_MIN, TEMPERATURE_MAX);
            w.traits.think_tokens = (think as u32).min(limits.think_ceiling(k));
        }
    }

    out
}

#[cfg(test)]
mod tests {
    use rand::SeedableRng;

    use super::*;

    const G: Gains = Gains {
        update: 300,
        k_explore: 500,
        k_horizon: 500,
    };

    #[test]
    fn a_failure_raises_explore_and_horizon_and_lowers_expect() {
        let l = Levels {
            expect: 500,
            explore: 200,
            horizon: 100,
        };
        let after = step(l, G, 0);

        assert_eq!(after.expect, 350);
        assert_eq!(after.explore, 450);
        assert_eq!(after.horizon, 350);
    }

    #[test]
    fn a_success_lowers_explore_and_horizon_and_raises_expect() {
        let l = Levels {
            expect: 500,
            explore: 200,
            horizon: 100,
        };
        let after = step(l, G, 1000);

        assert_eq!(after.expect, 650);
        assert_eq!(after.explore, 0);
        assert_eq!(after.horizon, 0);
    }

    #[test]
    fn a_grade_that_meets_the_expectation_changes_nothing() {
        let l = Levels {
            expect: 700,
            explore: 300,
            horizon: 400,
        };

        assert_eq!(step(l, G, 700), l);
    }

    #[test]
    fn rounding_is_symmetric() {
        assert_eq!(scaled(1, 500), 1);
        assert_eq!(scaled(1, -500), -1);
        assert_eq!(scaled(1, 499), 0);
    }

    #[test]
    fn the_start_reads_the_traits() {
        let mut w = Worker {
            model: "sim:small".to_string(),
            sections: Vec::new(),
            traits: Default::default(),
        };

        w.traits.temperature = 0.75;
        w.traits.think_tokens = 1024;

        let l = start(&w);

        assert_eq!(l.expect, 500);
        assert_eq!(l.explore, 500);
        assert_eq!(l.horizon, 250);
    }

    #[test]
    fn inheritance_copies_one_source_and_averages_several_within_the_drift() {
        let mut rng = ChaCha8Rng::seed_from_u64(7);
        let a = Gains {
            update: 100,
            k_explore: 200,
            k_horizon: 300,
        };
        let b = Gains {
            update: 301,
            k_explore: 400,
            k_horizon: 900,
        };

        assert_eq!(inherit(&[a], G, 0, &mut rng), a);

        let mixed = inherit(&[a, b], G, 0, &mut rng);

        assert_eq!(mixed.update, 201);
        assert_eq!(mixed.k_explore, 300);
        assert_eq!(mixed.k_horizon, 600);
        assert_eq!(inherit(&[], G, 0, &mut rng), G);

        for _ in 0..200 {
            let g = inherit(&[a], G, 50, &mut rng);

            assert!(g.update.abs_diff(a.update) <= 50);
            assert!(g.k_explore.abs_diff(a.k_explore) <= 50);
            assert!(g.k_horizon.abs_diff(a.k_horizon) <= 50);
        }

        let high = Gains {
            update: 1000,
            k_explore: 1000,
            k_horizon: 0,
        };

        for _ in 0..200 {
            assert!(inherit(&[high], G, 50, &mut rng).in_range());
        }
    }

    #[test]
    fn inheritance_takes_three_draws_whatever_the_sources() {
        let mut one = ChaCha8Rng::seed_from_u64(3);
        let mut two = ChaCha8Rng::seed_from_u64(3);

        inherit(&[], G, 20, &mut one);
        inherit(&[G, G], G, 20, &mut two);

        assert_eq!(one.random::<u64>(), two.random::<u64>());
    }

    #[test]
    fn sharing_divides_a_grade_among_the_workers_of_a_stage_that_gave_it() {
        // Two Stages: widths 3 and 1. Workers 0 and 1 agree, Worker 2 differs, Worker 3 is
        // alone in its Stage but gave the same answer as 0 and 1.
        let answers = [Some(1), Some(1), Some(2), Some(1)];
        let grades = [900, 900, 600, 900];

        assert_eq!(
            learned_grades(&[3, 1], &answers, &grades, true),
            vec![450, 450, 600, 900]
        );
        assert_eq!(
            learned_grades(&[3, 1], &answers, &grades, false),
            vec![900, 900, 600, 900]
        );
    }

    #[test]
    fn a_worker_without_an_answer_learns_from_its_grade_alone() {
        let answers: [Option<u8>; 2] = [None, None];

        assert_eq!(learned_grades(&[2], &answers, &[0, 0], true), vec![0, 0]);
    }

    #[test]
    fn the_config_refuses_values_outside_their_ranges() {
        assert!(ModulationConfig::default().check().is_ok());

        let c = ModulationConfig {
            wave: 0,
            ..Default::default()
        };

        assert!(c.check().is_err());

        let c = ModulationConfig {
            drift: 1001,
            ..Default::default()
        };

        assert!(c.check().is_err());

        let mut c = ModulationConfig::default();

        c.seed_gains.update = 1001;
        assert!(c.check().is_err());
    }
}
