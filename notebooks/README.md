# Simulation notebooks

These notebooks study how contextual inference and context-specific repetition priors interact in the Bayesian Contextual Control (BCC) model. The manuscript is [main.tex](../paper/main.tex); its [section-by-section guide](../paper/README.md) summarizes the conceptual argument and reported results.

This guide covers all notebooks outside archive folders. It is based on notebook source and supporting Python code; CSV contents were not inspected and simulations were not rerun. Results described below are those reported in the manuscript, not a fresh validation of saved data.

## Map to the manuscript

| Notebook | Simulation or calculation | Manuscript section | Current figures |
| --- | --- | --- | --- |
| [habit_bleedthrough.ipynb](habit_bleedthrough.ipynb) | Fixed two-context example of uncertainty-dependent expression of a drinking prior | Methods: model overview and toy example | 1 |
| [1_devaluation_Kosaki_2010.ipynb](1_devaluation_Kosaki_2010.ipynb) | Single- and two-lever training, outcome devaluation, extinction test | Results: Habit expression and devaluation sensitivity | 2 |
| [2_cue_reactivity.ipynb](2_cue_reactivity.ipynb) | Cued acquisition–extinction–test in contexts A, B, C | Results: Habit bleed-through and ABC renewal | 3–4 |
| [3_degradation.ipynb](3_degradation.ipynb) | Gradual versus abrupt reversal of action–outcome contingencies | Results: Behavioural persistence under gradual change → Contingency change | 5 |
| [3b_devaluation.ipynb](3b_devaluation.ipynb) | Gradual versus abrupt outcome preference change with fixed contingencies | Results: Behavioural persistence under gradual change → Outcome preference change | 6 |
| [4_PIT.ipynb](4_PIT.ipynb) | Transfer-phase instrumental choices under Pavlovian cues; MCMC sampling measures | Results: Pavlovian-to-instrumental transfer | 7–8; planned combination |
| [8_devaluation_Kosaki_2010.ipynb](8_devaluation_Kosaki_2010/8_devaluation_Kosaki_2010.ipynb) | ignore not used in manuscript | ignore not used in manuscript | ignore  |
| [9_devaluation_Kosaki_2010_with_planning.ipynb](8_devaluation_Kosaki_2010/9_devaluation_Kosaki_2010_with_planning.ipynb) | ignore not used in manuscripts | ignore not used in manuscript | ignore |

## Shared implementation and parameter conventions

[classes.py](classes.py) implements the agent, bandit environment, and world loop. [utilities.py](utilities.py) supplies simulation setup, long-format summaries, posterior-trajectory fitting, and plotting defaults for the main devaluation, renewal, and gradual-change notebooks. PIT defines its own model and sampler within the notebook; the exploratory planning notebook uses [run_sim.py](8_devaluation_Kosaki_2010/run_sim.py).

The code and manuscript use different meanings of `h`:

| Quantity | Code meaning | Manuscript equivalent |
| --- | --- | --- |
| `pars["h"]` passed to the shared `run_simulation` | Initial policy pseudocount per policy/context; larger values slow repetition learning | `omega_init = 1/h` |
| Code `h = 1, 10, 1000` | Strong, moderate, and approximately no habit learning | Manuscript habitual tendency `h = 1, 0.1, 0.001` |
| `context_volatility` | Probability of **remaining** in the same context, despite the variable name | Temporal stability `eta` in Methods; `nu` in parts of Results |

The “no-habit” condition uses large finite pseudocounts that ensure prior over contexts doesn't change during learning.

## Main notebooks

The parameter tables below describe the current notebook configurations, including settings inherited from the local simulation functions. `T = 2` means an initial state followed by one action, so each policy contains one action. Seeds refer to NumPy's random generator; agent counts describe configured simulation runs, not counts verified from saved datasets.

### Toy example: habit bleed-through

[habit_bleedthrough.ipynb](habit_bleedthrough.ipynb) performs a deterministic probability calculation without learning or simulated agents. It defines task and consumption contexts, task and drinking policies, and a strong drinking prior in the consumption context. It normalizes the prior-times-likelihood within each context, then mixes the resulting conditional policy posteriors with context probabilities `[0.99, 0.01]` or `[0.7, 0.3]`.

Lower contextual certainty increases the drinking policy's marginal probability even while the task context remains most probable. Three SVG panels (`fig_1_prior_policies.svg`, `fig_1_posterior_context.svg`, and `fig_1_posterior_policies.svg`) support the Methods illustration in Figure 1.

**Calculation parameters**

| Parameter | Actual setting |
| --- | --- |
| Contexts and policies | Two contexts: task, consumption; two policies: task, drink |
| Context probabilities | High certainty: `[0.99, 0.01]`; low certainty: `[0.7, 0.3]`, ordered task/consumption |
| Policy prior in task context | `[0.5, 0.5]`, ordered task/drink |
| Policy prior in consumption context | `[0.02, 0.98]` |
| Policy likelihood in task context | `[0.9, 0.1]` |
| Policy likelihood in consumption context | `[0.2, 0.8]` |
| Trials, repetitions, learning, seed | None; a fixed calculation for each certainty condition |


### Outcome devaluation: single versus two levers

[1_devaluation_Kosaki_2010.ipynb](1_devaluation_Kosaki_2010.ipynb) implements two experimental designs, each with 30 agents per devaluation group, 300 training trials, and 30 extinction-test trials. Pressing delivers the associated outcome with probability 0.8. The single-lever design additionally delivers O2 noncontingently with probability 0.2. After training, one group's preferences devalue O1 and the other's devalue O2; no outcomes are delivered during testing.

The analysis compares test/training lever-press proportions using Mann–Whitney tests and relates responding to fitted context-switch latency with Pearson correlations and regression plots. The manuscript reports single-lever insensitivity, two-lever sensitivity, and a positive latency–pressing correlation only in the single-lever condition. Its interpretation is that similarly strengthened priors for two levers preserve relative outcome sensitivity, whereas an asymmetric single-lever prior supports persistence.

Exports `fig_2_devaluation_sensitivity_exp0.svg`, `fig_2_devaluation_sensitivity_exp1.svg`, and `fig_2_devaluation_correlation.svg`. The current code uses initial pseudocount `h = 10` and excludes the no-press action from policy-prior updates via `habit_exception`.

**Simulation parameters**

| Parameter | Single lever | Two levers |
| --- | --- | --- |
| Agents and conditions | 30 agents × 2 devaluation groups = 60 runs | 30 agents × 2 devaluation groups = 60 runs |
| Trial schedule | 300 training + 30 extinction-test trials (`TAU = 330`); 30-trial blocks | Same |
| Actions and policies | Press or withhold; 2 single-action policies | Press lever 1, press lever 2, or withhold; 3 single-action policies |
| Model dimensions | `T = 2`, `ns = 3`, `nc = 2`, `nr = 4` | `T = 2`, `ns = 4`, `nc = 2`, `nr = 4` |
| Outcomes | O1, O2, no reward, initial-state outcome | Same |
| Training contingencies | Base probability of O1 after pressing: 0.8; noncontingent O2 delivery probability: 0.2 | Each lever yields its associated outcome with probability 0.8; otherwise no reward; withholding yields no reward |
| Test contingencies | No reward for either action; noncontingent delivery disabled | No reward for every action |
| Preferences during training | `[0.45, 0.45, 0.10]` for O1/O2/no reward | Same |
| Preferences during test | O2 devalued: `[0.45, 0.05, 0.50]`; O1 devalued: `[0.05, 0.45, 0.50]` | Same |
| Policy pseudocount | Code `h = 10` | Code `h = 10` |
| Policy-learning exception | `habit_exception = 1`: no-press policy is excluded from count increments | `habit_exception = 2`: no-press policy is excluded from count increments |
| Context stability and cues | `context_volatility = 0.99`; no context cues | Same |
| Random initialization | `np.random.seed(10)` before the run block; one random integer is drawn before simulations | Same |

Preference vectors above omit the initial-state outcome, whose preference is set to zero. In the single-lever environment, noncontingent O2 **replaces** the base sampled outcome on selected training trials. Thus the implemented marginal probabilities after pressing are O1 = `0.8 × 0.8 = 0.64`, O2 = `0.20`, and no reward = `0.16`; the nominal 0.8 is the base O1 probability before that replacement.


### ABC renewal and cue reactivity

[2_cue_reactivity.ipynb](2_cue_reactivity.ipynb) simulates 50 agents per habit-strength/certainty combination. Agents learn context cues and choose between pressing and withholding. Acquisition in A rewards pressing with probability 0.9; B and C favour withholding, with distinct cues distinguishing extinction context B from novel test context C.

The current protocol uses 20-trial blocks and `[5, 3, 1]` blocks per context: **100 acquisition, 60 extinction, and 20 test trials**. Renewal is measured as pressing in C minus pressing in the final 20 trials of B. The notebook contrasts stability beliefs 0.99 and 0.75, and initial policy pseudocounts 1, 10, and 1000. Analyses include renewal contrasts, Kruskal–Wallis tests, and post-hoc comparisons, with optional posterior and entropy plots.

The manuscript reports renewal in all variants, stronger extinction with habit learning, and a habit-strength effect on renewal magnitude specifically under low certainty. SVG exports prefixed `fig_3_ABC_` and `fig_4_ABC_` map to Figures 3 and 4.

**Simulation parameters**

| Parameter | Actual setting |
| --- | --- |
| Agent design | 50 agents × 3 habit strengths × 2 context-stability settings = 300 configured runs |
| Trial schedule | A: 100 trials; B: 60 trials; C: 20 trials; `TAU = 180`, block size 20, blocks per context `[5, 3, 1]` |
| Model dimensions | `T = 2`; 2 actions/single-action policies, 3 states, 3 contexts, 3 outcome categories |
| Acquisition A | Pressing yields reward with probability 0.9; withholding with probability 0.1 |
| Extinction B and test C | Pressing yields the nonpreferred outcome with probability 1; withholding yields reward with probability 1 |
| Preferences | `[0.025, 0.95, 0.025]` for nonpreferred outcome/reward/initial-state outcome |
| Habit strengths | Initial policy pseudocounts `hs = [1, 10, 1000]` (strong, moderate, no-habit baseline) |
| Context stability | Separate runs with `context_volatility = 0.99` and `0.75` |
| Context cues | Three distinct cues, deterministically mapped to A/B/C by an identity matrix; `learn_cues = True` |
| Initial cue pseudocounts | 3 × 3 matrix with diagonal 5 and off-diagonal 1 |
| Other choice settings | `dec_temp = 1`; no policy-learning exception |
| Random initialization | `seed = 2`; NumPy is seeded before the high-certainty block and reseeded with that seed before the low-certainty block |
| Renewal comparison | Mean pressing over all 20 C trials minus mean pressing over the final 20 B trials |


### Gradual contingency change

[3_degradation.ipynb](3_degradation.ipynb) simulates a two-action reversal task for 400 trials, with 200 agents per combination of three habit strengths and two rates of change. Logistic schedules use `k = 0.02` for gradual change and `k = 3` for an effectively abrupt reversal, centred at code index 200 (manuscript trial 201). Preferences and temporal stability beliefs (0.99) stay fixed, and there are no informative context cues.

The notebook plots reward schedules, context/policy posterior trajectories, post-switch action proportions, and adaptation latencies. It also examines agents with failed or implausible trajectory fits. Figure components are saved under `fig_5_A_reward_regime.svg`, `fig_5_B_posterior.svg`, and `fig_changing_contingencies_*.svg`.

The manuscript reports prolonged uncertainty and strong-habit persistence during gradual change, including delayed behavioural adaptation after a new context is inferred. Moderate habits can support effective adaptation under abrupt change. These comparisons concern how environmental change produces uncertainty, rather than a manipulation of stability beliefs.

**Simulation parameters**

| Parameter | Actual setting |
| --- | --- |
| Agent design | 200 agents × 3 habit strengths × 2 contingency schedules = 1,200 configured runs |
| Trial schedule | `TAU = 400`, `switch = 200` (zero-based schedule index); no extra pretraining (`train_trials = 0`) |
| Model dimensions | `T = 2`; 2 actions/single-action policies, 3 states, 2 contexts, 3 outcome categories |
| Actions and outcomes | Press/withhold; nonpreferred outcome, reward, initial-state outcome |
| Reward schedule | Pressing reward probability decreases from 0.9 toward 0.1; withholding has the complementary reward probability |
| Change function | Endpoint-adjusted logistic centred at index 200, with `start = 0.9`, `stop = 0.1`; `k = 0.02` (gradual) or `3.0` (abrupt) |
| Preferences | Fixed `[0.025, 0.95, 0.025]` for nonpreferred outcome/reward/initial-state outcome |
| Habit strengths | Initial policy pseudocounts `hs = [1000, 10, 1]` (no-habit baseline, moderate, strong) |
| Context stability and cues | Fixed `context_volatility = 0.99`; no informative context cues |
| Changed/fixed quantities | `changing_rewards = True`, `changing_utility = False`; preferences stay fixed |
| Other choice settings | Default `dec_temp = 1`; no policy-learning exception |
| Random initialization | `np.random.seed(3)` once before constructing and running the parameter grid |


### Gradual outcome preference change

[3b_devaluation.ipynb](3b_devaluation.ipynb) uses the same 400-trial, 200-agents-per-condition design and habit/rate contrasts, but changes outcome preferences while holding external reward contingencies fixed. Lever pressing yields reward with probability 0.9; the relative preference for reward versus its alternative reverses gradually or abruptly. Temporal stability beliefs remain 0.99.

Analyses parallel the contingency-change notebook: posterior trajectories, post-switch pressing, fitted adaptation latencies, and diagnostics for agents without usable switches. Exports `fig_changing_utility_A.svg` through `fig_changing_utility_D.svg`, corresponding to Figure 6.

The manuscript reports greater persistence under gradual change. Habit learners infer separate contexts from the conflict between old action tendencies and current preferences; no-habit agents change behaviour without inferring a context switch. This separates changed goals from changed external contingencies.

**Simulation parameters**

| Parameter | Actual setting |
| --- | --- |
| Agent design | 200 agents × 3 habit strengths × 2 preference schedules = 1,200 configured runs; simulation loop is currently commented out |
| Trial schedule | `TAU = 400`, `switch = 200` (zero-based schedule index); no extra pretraining (`train_trials = 0`) |
| Model dimensions | `T = 2`; 2 actions/single-action policies, 3 states, 2 contexts, 3 outcome categories |
| Fixed contingencies | Pressing yields reward with probability 0.9; withholding yields reward with probability 0.1; remaining probability goes to the nonpreferred outcome |
| Preference schedule | `[1-u(t), u(t), 0]` for nonpreferred outcome/reward/initial-state outcome; reward preference `u(t)` declines from 1 toward 0 |
| Change function | Endpoint-adjusted logistic centred at index 200, with `start = 1`, `stop = 0`; `k = 0.02` (gradual) or `3.0` (abrupt) |
| Habit strengths | Initial policy pseudocounts `hs = [1000, 10, 1]` (no-habit baseline, moderate, strong) |
| Context stability and cues | Fixed `context_volatility = 0.99`; no informative context cues |
| Changed/fixed quantities | `changing_rewards = False`, `changing_utility = True`; reward matrices are identical across the two contexts |
| Other choice settings | Default `dec_temp = 1`; no policy-learning exception |
| Random initialization | `np.random.seed(1)` before parameter setup |


### Pavlovian-to-instrumental transfer

[4_PIT.ipynb](4_PIT.ipynb) contains a separate BCC implementation and a `DirichletSelector` MCMC procedure. It models transfer trials with six shell stimuli, two actions (collect/withhold), five background cue values (`−2, −1, 0, +1, +2`), and instrumental reward probability 0.8 for the appropriate action. Training is represented by initialized reward beliefs and cue-dependent approach/avoidance priors; acquisition phases are not simulated.

A simulation wrapper allows parameter sweeps over Pavlovian bias and contextual/cue stability. The main plotting code selects weak and strong drive (`bias = 0.5` and `1.5`) and compares congruent/incongruent error rates. Vigour plots use collect-action sample counts relative to the neutral-cue baseline. The manuscript reports stronger incongruent interference and stronger positive/negative cue modulation with stronger Pavlovian drive, qualitatively compared with published alcohol-use findings.

Current execution cells load named saved datasets, while the example simulation call is commented out. The PIT figures in the manuscript are assembled Figures 7–8; their combination is still pending.

**Simulation parameters**

PIT has function defaults, a commented simulation example, and active plotting of saved data. They are distinguished here because the active cells do not establish the settings that originally generated the saved runs.

| Parameter | Actual setting in the notebook |
| --- | --- |
| Trial design | 90 transfer trials per agent; 6 shell stimuli × 5 background cues × 3 repetitions, with shuffled trial order |
| Model dimensions | `T = 2`; 2 actions/single-action policies (withhold/collect), 3 states, 3 outcome categories, `nc = ncs = 5` |
| Shell valences | `[-1, -1, -1, +1, +1, +1]`; three favour withholding, three favour collecting |
| Cue valences | `[-2, -1, 0, +1, +2]` |
| Reward contingencies | Appropriate action rewarded with probability 0.8; inappropriate action with probability 0.2 |
| Initialized instrumental beliefs | Reward/no-reward pseudocounts 80/20 for the appropriate action and 20/80 for the inappropriate action; initial-state outcome count 100 |
| Initialized Pavlovian priors | Start with count 1 per action/context; add `bias × abs(cue valence)` to the cue-consistent action; neutral cue stays unbiased |
| Initial context prior | Uniform over five contexts (`0.2` each) |
| Learning during transfer | Policy priors fixed (`learn_policies = False`); reward learning enabled by the simulation function default (`learn_rewards = True`) |
| Wrapper defaults | `nsims = 1`, `bias = [1]`, `context_volatility = 0.99`, `cs_volatility = 0.99`, preferences `[0.025, 0.95, 0.025]`, `decision_factor = 0.2` |
| Commented simulation example | 100 agents per bias; `bias = [0.5, 1, 1.5, 2, 3]`; context stability 0.98; cue reliability 0.98; MCMC `decision_factor = 0.8`; 500 configured runs total |
| Main plot selection | `bias = 0.5` and `1.5`; context stability and cue reliability values are read from the loaded dataframe |
| Cue reliability meaning | `cs_volatility` is the matching cue/context probability; the remainder is distributed equally across the other four cues |
| MCMC stopping parameter | `decision_factor` is passed as the selector's `factor`; the commented example uses 0.8, while a direct `run_simulation` call defaults to 0.4 |
| Direct simulation defaults | Preferences `[0.01, 0.98, 0.01]`, `bias = 1`, context stability 0.98, cue reliability 0.98; wrapper calls override these with their own settings |
| Random initialization | No explicit NumPy seed is set in this notebook |
| Vigour summary | Mean collect-action sample count for negative-valence shells, minus that agent/bias condition's neutral-cue mean |


## Reading and reproduction notes



Use the toy example first for the mechanism, then follow the main notebooks in manuscript order. Run notebooks from their containing directories so local imports and relative file paths resolve. Imports include NumPy, pandas, SciPy, Matplotlib, seaborn, scikit-learn, statannotations, statsmodels, scikit-posthocs, and jsonpickle across the collection. Some cells use Python 3.12 f-string syntax with reused quote characters.

The notebooks switch between using saved datasets and generating saved data. This is only for convenience, in the end all results should be able to be generated by running notebook. The notebooks are more working research documents rather than a verified run-all reproduction pipeline.

Further notes: 
- **Adaptation fitting:** - falling back to exponential fitting is not relevant to the paper and the refitting of group means is not used in paper results, can be ignored.


- **PIT representation and vigour:** the manuscript describes five Pavlovian contexts plus an instrumental context, while the current notebook sets `nc = ncs = 5` and represents shell contingencies separately. Its main vigour plot uses raw collect-sample counts minus the neutral-cue baseline; the Methods describe a sample proportion. These are implementation/reporting differences, not independently verified equivalences.

Figure links above identify conceptual correspondence and notebook export names; they do not establish that the current settings generated the assembled manuscript figures. Archive folders and CSV contents are outside this guide's scope.
