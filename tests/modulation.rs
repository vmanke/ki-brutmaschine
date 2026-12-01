//! The Modulationszustand (candidate N, `.scratch/seelen-modell/spec-neuromodulation.md`,
//! ADR 0013) in whole Runs on grids with partial credit and simulated models.

#![forbid(unsafe_code)]

use brutmaschine::cascade::arena::{BreedConfig, Event, ModelPool, breed_to_end_in};
use brutmaschine::cascade::domain::{DomainConfig, GenePool, PartialGridDomain};
use brutmaschine::cascade::modulation::{Gains, Modulation, ModulationConfig, ONE};
use brutmaschine::cascade::sim::SimModel;

fn sim_pool() -> ModelPool {
    let mut pool = ModelPool::new();

    pool.insert("sim:small", Box::new(SimModel::small()));
    pool.insert("sim:large", Box::new(SimModel::large()));

    pool
}

fn config(modulation: Option<ModulationConfig>) -> BreedConfig {
    BreedConfig {
        seed: 11,
        generations: 3,
        children_per_generation: 4,
        search_puzzles: 8,
        select_puzzles: 8,
        finalists: 2,
        domain: DomainConfig::GridPartial,
        modulation,
        ..BreedConfig::default()
    }
}

/// The Modulationszustand of every `born` event, in log order.
fn states(events: &[Event]) -> Vec<Option<Vec<Modulation>>> {
    events
        .iter()
        .filter_map(|e| match e {
            Event::Born { modulation, .. } => Some(modulation.clone()),
            _ => None,
        })
        .collect()
}

fn run(cfg: BreedConfig) -> Vec<Event> {
    let pool = sim_pool();
    let (_, events, _) =
        breed_to_end_in::<PartialGridDomain>(cfg, GenePool::grid(), &pool, None).expect("run");

    events
}

#[test]
fn every_newborn_logs_its_state_and_the_levels_move() {
    let events = run(config(Some(ModulationConfig::default())));
    let all = states(&events);

    assert!(!all.is_empty());

    let mut moved = false;

    for s in &all {
        let s = s
            .as_ref()
            .expect("a born event without the Modulationszustand");

        for m in s {
            assert!(m.gains.in_range());
            assert!(m.levels.expect <= ONE && m.levels.explore <= ONE && m.levels.horizon <= ONE);
            moved |= m.levels.expect != ONE / 2;
        }
    }

    assert!(moved, "no grade moved any expectation");
}

#[test]
fn a_run_with_the_modulationszustand_is_deterministic() {
    let cfg = config(Some(ModulationConfig::default()));

    assert_eq!(run(cfg.clone()), run(cfg));
}

#[test]
fn the_wave_size_changes_only_when_the_levels_move() {
    // With every gain at 0 the levels never move, so the waves change nothing.
    let still = |wave| {
        let m = ModulationConfig {
            seed_gains: Gains {
                update: 0,
                k_explore: 0,
                k_horizon: 0,
            },
            drift: 0,
            wave,
            ..Default::default()
        };

        states(&run(config(Some(m))))
    };

    assert_eq!(still(1), still(8));
}

#[test]
fn a_run_without_it_logs_nothing_of_it() {
    let events = run(config(None));

    assert!(states(&events).iter().all(Option::is_none));

    let start = events
        .iter()
        .find_map(|e| match e {
            Event::RunStart { config, .. } => Some(config.clone()),
            _ => None,
        })
        .expect("run start");
    let json = serde_json::to_string(&start).expect("json");

    assert!(!json.contains("modulation"));
}

#[test]
fn the_config_is_checked() {
    let m = ModulationConfig {
        wave: 0,
        ..Default::default()
    };

    let pool = sim_pool();
    let got = breed_to_end_in::<PartialGridDomain>(config(Some(m)), GenePool::grid(), &pool, None);

    assert!(got.is_err());
}

#[test]
fn it_is_refused_outside_grids_with_partial_credit() {
    let cfg = BreedConfig {
        domain: DomainConfig::Grid,
        ..config(Some(ModulationConfig::default()))
    };

    assert!(cfg.check().is_err());
}
