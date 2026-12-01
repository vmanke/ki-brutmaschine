# Spec: a Soul of neuromodulator-like state (candidate N)

Status: implemented, 1 December 2026 (ADR 0013). The owner took the recommendations in section 8. Sources are the
two research notes `research-chemie-erleben.md` and `research-wechselwirkung.md` in this
folder; what this spec adds to them is marked as our choice.

## 1. Why a new Soul

The Soul of step 2 is one phase per hypothesis family. It acts only where a Stage's judges
split or a self-checking Worker found equally cheap answers of two families, so it often acts
after the pass time and its effect on the pass time was not measurable
(`docs/pilot-step2/README.md`, "What the pilot shows"). On grids its effect on the endpoint
was close to a coin toss (`grid-screen.md`).

Research describes the level between chemistry and information processing as
neuromodulation: neuromodulators reconfigure circuits and change their output (Marder 2012,
doi:10.1016/j.neuron.2012.09.010), and they act as global signals that set the parameters of
learning (Doya 2002, doi:10.1016/s0893-6080(02)00044-8). A Soul built on this acts in every
call, not only at ties.

## 2. The state of a Worker

Every Worker carries four levels, after the four roles Doya (2002) gives the neuromodulators:

| Level | Role after Doya 2002 | What it sets in the Brutmaschine |
|---|---|---|
| `delta` | dopamine: error of the reward prediction | not stored; computed after each graded answer as `grade − expect` |
| `explore` | noradrenaline: randomness of action selection | the request temperature |
| `update` | acetylcholine: speed of memory update | how fast `expect` follows the grades |
| `horizon` | serotonin: time scale of reward prediction | the think budget of a request |

`expect` is the Worker's estimate of its own grade. After Seth (2013,
doi:10.1016/j.tics.2013.09.007) and Barrett (2017, doi:10.1093/scan/nsw154) a feeling is the
inferred model of one's own state; `expect` is the part of that model the Brutmaschine can
compute. The mapping of serotonin to the think budget is our choice: Doya ties serotonin to the
discount of future reward, and more thinking tokens trade cost now against a better answer.

**Updates (our choice of form).** After each graded answer with value `g` in [0, 1]:

- `delta = g − expect`
- `expect ← expect + update · delta`
- `explore ← clamp(explore − k_explore · delta)`: failures raise exploration, successes lower it
- `horizon ← clamp(horizon − k_horizon · delta)`: failures raise the think budget

`update`, `k_explore` and `k_horizon` are the Worker's gains. The request then uses
`temperature = TEMPERATURE_MAX · explore` and `think_tokens = THINK_TOKENS_CEILING · horizon`
in place of the Trait values.

## 3. What is inherited

A Worker inherits a baseline for `explore` and `horizon` and its three gains; its levels start
at the baselines and `expect` at 0.5. Life changes levels, never the baselines: a child
inherits the baselines of its parents, not their current levels. Baselines and gains pass by
copy, mix and a small random step, as birth Souls do today (`src/cascade/soul.rs`, Souletics).
In a meta-analysis of over 100 000 people, genes explain 40 % of the differences in
personality and the environment 60 % (Vukasović and Bratko 2015, doi:10.1037/bul0000017);
that inherited baselines and lived levels share the work is in line with it, the numbers are
not carried over.

## 4. The interaction

Within a Stage, an answer that another Worker of the Stage also gave earns less: `g` is
divided by the number of Workers that gave it. This is fitness sharing (Goldberg and Richardson
1987) applied to the reward a Worker learns from, not to parent selection. In the same way,
negative correlation learning trains the members of an ensemble together and pushes each away
from the ensemble's mean (Liu and Yao 1999; Reeve and Brown, arXiv:1803.00314, section 2.2).
Agreeing Workers therefore see a lower grade, raise `explore` and spread out; Workers that
alone found a good answer keep their state. This follows the finding that conformity narrows
the spread of a group without lowering its error (Lorenz, Rauhut, Schweitzer and Helbing 2011,
doi:10.1073/pnas.1008636108).

Data against sharing at the level of parents stay valid: in step 1, a uniform parent choice
passed first in 5 of 25 untied pairs against Darwin Gödel selection
(`docs/STEP1_CIRCUITS.md`). Candidate N leaves parent selection unchanged.

## 5. Where it runs

On the grid domain with partial credit (ADR 0012), so that `g` is graded and not only 0 or 1.
The simulated grid model reads the temperature (`src/cascade/sim.rs`, shuffle chance) and the
think budget, so N acts in the simulator as well as with real models.

## 6. What stays

The phase Soul of step 2, its arms and its log stay in the code, off by default. A Run without
candidate N writes the same bytes as before. Candidate N is its own setting, not a change of
the phase Soul.

## 7. What it costs

The levels are four numbers and three gains per Worker, updated after each graded answer: no
extra model calls. The log gains the levels of every Worker per generation, as the `soul` group
does today.

## 8. Decisions for the owner

- Q1: The four roles and their mapping (section 2), or fewer levels.
- Q2: Sharing within a Stage (section 4), or no interaction in the first version.
- Q3: The ranges of the gains and the step size of inheritance.
- Q4: The name in code and texts: `modulation` and "Modulationszustand", or another plain term.

## 9. Sources

- Barrett, L. F. (2017). The theory of constructed emotion. Soc. Cogn. Affect. Neurosci. 12(1):1–23.
- Doya, K. (2002). Metalearning and neuromodulation. Neural Networks 15(4–6):495–506.
- Goldberg, D. E. and Richardson, J. (1987). Genetic algorithms with sharing for multimodal
  function optimization. Proc. 2nd ICGA, 41–49.
- Liu, Y. and Yao, X. (1999). Ensemble learning via negative correlation. Neural Networks
  12(10):1399–1404.
- Lorenz, J., Rauhut, H., Schweitzer, F. and Helbing, D. (2011). PNAS 108(22):9020–9025.
- Marder, E. (2012). Neuromodulation of neuronal circuits: back to the future. Neuron 76(1):1–11.
- Reeve and Brown (2018). Diversity and degrees of freedom in regression
  ensembles. arXiv:1803.00314.
- Seth, A. K. (2013). Interoceptive inference, emotion, and the embodied self. Trends Cogn.
  Sci. 17(11):565–573.
- Vukasović, T. and Bratko, D. (2015). Heritability of personality. Psychol. Bull.
  141(4):769–785.
