# Cooperative Multi-Agent Humanoid Object Transport with MAPPO

Decentralised humanoid agents learning to physically push a heavy crate to a target zone in MuJoCo,
trained with **MAPPO** (parameter-shared actors + centralised critic) and compared against
independent PPO and shared-reward PPO.

Everything — environment, algorithms, experiments, plots, videos, an interactive viewer and an
auto-generated report — lives in a single Colab notebook that runs with **Run All**. No downloads,
no uploads, no API keys, no Drive mount.

The notebook is committed **with the outputs of a complete run**, so you can read the results,
tables and diagnostics without executing anything.

---

## What this is

A study of whether reward structure and centralised training help decentralised humanoids
coordinate on a contact-rich transport task — and an honest account of what a notebook-scale
compute budget can and cannot establish. The headline finding is a **negative** one; see
[The most interesting result](#the-most-interesting-result-is-a-negative-one).

| | |
|---|---|
| **Simulator** | MuJoCo 3.x, procedurally generated MJCF |
| **Agents** | 2–3 reduced-DoF humanoids, 14 actuated joints each |
| **Task** | Push a 0.8 × 1.4 × 0.9 m, 14 kg crate 1.5 m into a 0.7 m target zone |
| **Interaction** | Genuine contact physics — nothing is teleported or kinematically attached |
| **Observations** | Per-agent local, egocentric, partially observable (105-dim for N=3) |
| **Actions** | Continuous joint torques, `[−1, 1]¹⁴`, 41.7 Hz control |
| **Algorithms** | MAPPO, Independent PPO (IPPO), Shared-Reward PPO |
| **Rewards** | 8 individually normalised components; individual / team / mixed regimes |

---

## Quick start

1. Open `cooperative_humanoid_mappo.ipynb` in Google Colab
2. Runtime ▸ Change runtime type ▸ **T4 GPU** (optional — the physics is CPU-bound)
3. Runtime ▸ **Run all**

Pick your budget in Section 3:

```python
MODE = "MEDIUM"   # "QUICK" | "MEDIUM" | "FULL"
```

| Mode | Steps/run | Runs | Wall clock (T4) | Purpose |
|---|---|---|---|---|
| `QUICK` | 12k | 12 | ~10 min | verify the pipeline end to end |
| `MEDIUM` | 120k | 15 | **~1.8 h (measured)** | real results at a practical budget |
| `FULL` | 300k | 28 | ~5 h | the thorough version |

All artifacts are written at runtime to `/content/cooperative_humanoid_marl/` (or
`./cooperative_humanoid_marl` outside Colab):

```
configs/      per-run JSON: spec + environment + hyper-parameters
checkpoints/  ckpt_latest.pt (resume) + ckpt_final.pt (evaluation) per run
logs/         per-update training history as CSV
metrics/      evaluation metrics, aggregated tables, registry.json
plots/        11 figures
videos/       6 rendered rollouts
reports/      auto-generated research report
```

Finished runs are cached in `metrics/registry.json`, so re-running the notebook resumes instead of
retraining. Colab wipes `/content` when the VM recycles — see
[Operational caveats](#operational-caveats).

---

## Results

All numbers below come from one `MEDIUM` run (120k steps/run, 10 evaluation episodes, Tesla T4,
1.82 h total) — the outputs committed in the notebook. The 3-agent configurations use 2 seeds;
everything else uses 1. **Read the variance column before the means.**

### Algorithm × team size

| Configuration | seeds | Success | Final distance (m) | Transport (m) | Coordination | Contact fraction |
|---|---|---|---|---|---|---|
| `ippo_n2` | 1 | 0.10 | 1.225 | 0.308 | 0.682 | 0.528 |
| `shared_ppo_n2` | 1 | 0.00 | 1.252 | 0.273 | 0.531 | 0.071 |
| **`mappo_n2`** | 1 | **0.50** | **0.772** | **0.769** | 0.482 | 0.052 |
| `ippo_n3` | 2 | 0.05 ± 0.07 | 1.155 ± 0.164 | 0.357 ± 0.165 | 0.672 ± 0.191 | 0.529 |
| `shared_ppo_n3` | 2 | 0.20 ± 0.00 | 1.049 ± 0.012 | 0.485 ± 0.014 | 0.502 ± 0.016 | 0.099 |
| `mappo_n3` | 2 | 0.15 ± 0.21 | 1.224 ± 0.041 | 0.589 ± 0.444 | 0.437 ± 0.048 | 0.031 |

### Reward regimes (MAPPO, N=3, α = 0.3)

| Regime | seeds | Success | Final distance (m) | Transport (m) | Coordination |
|---|---|---|---|---|---|
| Individual | 1 | 0.10 | 1.141 | 0.386 | 0.704 |
| Team | 2 | 0.15 ± 0.21 | 1.224 ± 0.041 | 0.589 ± 0.444 | 0.437 |
| **Mixed** | 1 | **0.30** | 1.018 | 0.552 | 0.488 |

### What these results do *not* show

The largest across-seed standard deviation in success rate is **0.212** (`mappo_n3`). Most gaps
between configurations above are smaller than that. The notebook's report generator checks this
automatically before stating any ordering, and at this budget it declines to declare a winner.
Concretely:

- **MAPPO is not shown to beat IPPO or shared-reward PPO.** `mappo_n2` posted the best single
  result (50% success), but on one seed; `mappo_n3` at two seeds landed at 0.15 ± 0.21.
- **Three agents did not beat two.** Across 21 algorithm × metric comparisons, 3 agents won 9 and
  2 agents won 12. The best configuration overall was a *two*-agent one — consistent with the third
  agent adding coordination burden faster than capability, though this budget cannot separate that
  from noise.
- **Mixed reward looks promising and is unreplicated** (highest success of the three regimes, n=1).

### The most interesting result is a negative one

The behavioural analysis records per-agent contact forces and reports what the data shows:

```
Recorded behaviour for mappo_n3 over 4 episodes:
  contact time per agent      : [0.016, 0.102, 0.059]
  share of contact force      : [0.149, 0.519, 0.332]
  workload asymmetry (max-min): 0.369
  >=2 agents in contact       : 0.2% of steps
  -> DOMINANT AGENT: force is concentrated in one agent and co-contact is rare.
     This is a credit-assignment failure, not cooperation.
```

Simultaneous multi-agent contact occurs in **0.2%** of steps. Whatever the 3-agent team-reward
policies learned, it is not sustained cooperative transport. The failure-mode classifier agrees
independently — every unsuccessful `mappo_n3` episode was labelled *"lost contact with crate."*

### Robustness to teammate impairment

One agent's action authority is cut to 25% during the middle 50% of the episode, with no agent told:

| Configuration | Success (nominal → impaired) | Transport (nominal → impaired) |
|---|---|---|
| `mappo_n2` | 0.50 → 0.30 | 0.77 → 0.59 |
| `mappo_n3` | 0.15 → 0.17 | 0.59 → 0.44 |
| `shared_ppo_n3` | 0.20 → 0.22 | 0.48 → 0.59 |
| `ippo_n3` | 0.05 → 0.00 | 0.36 → 0.23 |

The 2-agent policy degrades clearly — it was genuinely using both agents. The 3-agent policies
barely change, which is what you would expect if one agent was already doing most of the work.

---

## Limitations

Read this section before citing any number above.

### Scientific

1. **No conclusion here is statistically supported.** The seed budget is 1–2 runs per
   configuration. With an across-seed success-rate spread of 0.212, essentially every
   between-method difference reported is within noise. Treat the tables as a demonstration that the
   pipeline measures these quantities, not as evidence about which method is better.
2. **Uneven seed budget.** The 3-agent algorithm comparison carries 2 seeds; ablations, reward
   regimes and all 2-agent runs carry 1. Every table prints its own `n_seeds` so single-seed
   numbers are not mistaken for replicated ones, but the comparison is not like-for-like.
3. **Compute.** 120k steps per run is small for contact-rich multi-agent continuous control;
   published MAPPO manipulation results typically use 10–100× more. Absolute success rates reflect
   the budget at least as much as the algorithms.
4. **The task was tuned to fit the budget.** Crate mass (14 kg), friction (μ = 0.20) and target
   distance (1.5 m) were chosen by measurement so that learning is visible within 120k steps. An
   earlier, harder configuration produced 0% success after 300k steps. Difficulty changes
   substantially with these parameters, so results are specific to this setting.
5. **Some "transport" is probably shove-and-slide.** The team-reward configurations show contact
   fractions of 0.03–0.10 yet still register transport distance. At 14 kg and μ = 0.20 a brief
   shove slides the crate a long way. The metric measures crate displacement, not controlled
   cooperative pushing, and at low friction those two come apart.
6. **Reward-design sensitivity.** Results depend on eight weights. Every component is normalised
   and the scales are verified empirically in Section 7, but no weight sweep was run — shaping
   choices could plausibly dominate the algorithmic differences reported.
7. **Limited team sizes.** Only 2 and 3 agents. Nothing here extrapolates to larger teams.
8. **The coordination score is our own construction.** Transparent and computed from MuJoCo contact
   forces rather than inferred from success, but not a standard benchmark measure.

### Physical modelling

9. **Reduced-DoF humanoid.** 14 actuators; ankles removed and feet welded flat. Full 17-DoF
   humanoid locomotion is a hard RL problem by itself, and solving it *and* multi-agent
   manipulation is far outside a notebook budget.
10. **Virtual harness.** A PD controller resists torso tilt and carries 55% of body weight
    (`harness_support_frac`). It supplies an external moment no free-standing robot has. Horizontal
    motion, joint control and all crate interaction remain fully physical, and
    `harness_enabled=False` gives the unassisted problem — but every committed result uses it.
11. **No sim-to-real transfer.** Points 9 and 10 alone rule it out. Additionally: rigid-body
    contacts with a pyramidal friction cone, no deformation, no grasping — agents push and lean,
    they cannot grip.
12. **Training instability.** MuJoCo occasionally reports bad accelerations under stiff contact.
    These episodes are detected via the `mjWARN_BADQACC` counter and truncated cleanly, but they
    add noise to returns.

### Known issues in the committed notebook

13. **The final cell mislabels the run mode.** Section 22 prints `mode : FULL RESEARCH` for any
    non-QUICK run, so the committed output reads `FULL RESEARCH` even though this was a `MEDIUM`
    run (120k steps, 15 runs — the Section 3 banner is correct). Cosmetic only; no result is
    affected. Fix: in the last cell replace
    `{'QUICK (smoke test)' if QUICK_MODE else 'FULL RESEARCH'}` with `{MODE}`.
14. **`ippo_n3` energy figures are unreliable.** 2345 ± 3290 J against ~23 J for the 2-agent runs —
    a 100× outlier with enormous seed variance, alongside the highest collision count
    (260/episode). This looks like one seed's policy saturating torques and thrashing. Reported as
    measured rather than filtered out.
15. **"Best reward configuration" video is selected by transport distance**, which picked the team
    regime (0.589 m) over mixed (0.552 m) even though mixed had the higher success rate
    (0.30 vs 0.15). The label reflects the selection metric, not overall quality.
16. **Cosmetic pandas `FutureWarning`** about `observed=False` in `groupby` appears in some cells.
    Harmless.

### Operational caveats

17. **Colab wipes `/content` when the VM recycles.** For `MEDIUM` (~1.8 h) or `FULL` (~5 h) runs on
    a free-tier session, checkpoints and `registry.json` can be lost, taking the resume/caching
    behaviour with them. Point `OUT_DIR` at a mounted Drive folder if you cannot keep the session
    alive.
18. **The Gradio public URL expires.** `share=True` links last roughly 72 hours; the URL printed in
    the committed output is dead. Re-run Section 20 for a live one.
19. **Rendering needs an offscreen GL backend.** The notebook probes EGL → OSMesa → GLFW and skips
    video cleanly if none works. Metrics, tables and plots are unaffected.

---

## Implementation notes

### CTDE, enforced by the code

- **Decentralised actors** `π_θ(a_i | o_i)` — one parameter-shared network under MAPPO, with an
  agent-identity one-hot so a single policy can express position-dependent behaviour without any
  hard-coded role. IPPO and shared-reward PPO use separate actors per agent.
- **Centralised critic** `V_φ(s, i)` — consumes the privileged 149-dim global state plus an agent
  one-hot. Training only.
- The execution path (`run_episode`) calls the actors with local observations and **never
  constructs the global state**, so the decentralised claim is enforced rather than asserted.

The three variants differ in exactly one property each, isolating shared incentives
(IPPO → shared-reward PPO) from centralised training (shared-reward PPO → MAPPO).

### Reward engineering

Eight components, each normalised to a documented range *before* its weight is applied, with the
normalisation verified empirically under a random policy in Section 7:

| Component | Range | Weight |
|---|---|---|
| progress (crate→target closing rate) | [−1.5, 1.5] | 1.5 |
| goal (terminal) | {0, 1} | 12.0 |
| coordination | [−1, 1] | 0.30 |
| stability (crate tilt + angular velocity) | (0, 1] | 0.15 |
| energy (actuator power) | [0, 1.5] | 0.15 |
| collision (agent–agent, falls, non-foot impacts) | [0, 2] | 0.30 |
| time | {1} | 0.02 |
| reach (bootstrapping shaping) | [−1.5, 1.5] | 0.15 |

The **coordination** term combines four quantities read from MuJoCo contact forces — contact
maintenance, workload balance (variance of contact forces), useful positioning (pushing from behind
rather than huddling) and an interference penalty. None hard-codes a role; none is inferred from
success. Useful object contact is never penalised, and the collision term explicitly excludes
foot–floor and crate contact.

### Engineering details

- **Physics-divergence guard.** MuJoCo silently resets `mjData` on a bad `qacc`, corrupting an
  episode with no error raised. The environment watches the `mjWARN_BADQACC` counter and truncates.
- **Pre-training validation.** Structural and dynamic checks (model compiles, contacts detected,
  crate responds to force, observations finite, episodes terminate) run before any expensive
  training, so a broken environment fails in seconds rather than hours.
- **Observation-layout assertion.** The documented 105-dim breakdown is `assert`ed against the
  implementation, catching documentation drift.
- **Performance.** Profiling moved N=3 from 309 → 447 env steps/s: closed-form harness torque
  (`np.cross` was 34% of step time), cached contact summaries (3 calls/step → 1), batched actor
  forwards (6 network calls → 2), and skipped global-state construction for algorithms with no
  centralised critic. All changes verified numerically identical to the reference implementation
  (max observation difference 0.00e+00).

---

## Extending this

| Goal | Change |
|---|---|
| Make the comparisons meaningful | `MODE = "FULL"` (3 seeds), or raise counts in `seeds_for()` |
| Test real cooperative pushing | Raise `CRATE_MASS` and `CRATE_FRICTION` so shove-and-slide stops working |
| Harder physics | `harness_enabled=False` |
| Larger teams | `NUM_AGENTS_MAIN = 4+` — observation and state dims scale automatically |
| Better credit assignment | The dominant-agent result suggests counterfactual baselines (COMA-style) against the mixed reward |
| Partial observability | Replace the MLP actor with a GRU — MAPPO gains most from memory here |

---

## Built on

- Yu et al., *The Surprising Effectiveness of PPO in Cooperative Multi-Agent Games* (2022) — MAPPO
- Schulman et al., *Proximal Policy Optimization Algorithms* (2017)
- Schulman et al., *High-Dimensional Continuous Control Using GAE* (2016)
- Lowe et al., *Multi-Agent Actor-Critic for Mixed Cooperative-Competitive Environments* (2017) — CTDE
- Humanoid model derived from MuJoCo's `humanoid.xml`

## License

MIT
