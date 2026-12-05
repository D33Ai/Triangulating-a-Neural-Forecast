# Can a neural forecast adapt as a sensor gradually fails?

**Continuous reliability estimation tracked which sensor was degrading. The benefit to forecasting depended on how that estimate was used.** On 24 fresh streams with gradual drift and burst dropout, the frozen neural router scored **0.9264** versus **0.9338** for the historical per-axis router. The paired 95% interval for the improvement spans zero. A numerical forecaster that used the same observations and explicitly modeled sensor noise scored **0.6319**, improving on both its binary control (**0.7736**) and its fixed control (**0.7037**) on all 24 streams.

Public research pilot · December 4, 2026 · D33 AI

Continuation of [Triangulating a Neural Forecast](../../README.md), by Kellar A. Moore, with Troy Hamner as contributor and ChatGPT as research assistant.

[Protocol recorded before pilot scoring](PROTOCOL.md) · [Runner](run_pilot.py) · [Results JSON](results/summary.json) · [Per-stream CSV](results/stream_scores.csv) · [Verification tests](test_pilot.py)

[Follow-up experiments on independent degradation and unseen sensor noise](followup/README.md) · [Noise-law adaptation on a second fresh cohort](followup/NOISE_LAW.md)

## Where the December 3 result fits

The December 3 study used a different fault. Swapping the complete feeds changed which network received the clean coordinate. Under sustained reversal, routing the **current** inputs scored 0.1543 versus 0.7066 when reweighting the outputs from those same current readings, a 78.2% reduction. Two routers that retained history used a fixed 1/16 switch probability. The whole-stream version scored 0.1258 and the per-axis version scored 0.1417. This pilot tests the per-axis history version as the primary historical comparator and includes both whole-stream versions as controls. [December 3 results and design](../README.md) · [Historical router](../axis_routing.py)

## Forecast accuracy

Each cell is mean squared coordinate error at t=5 in grid cells². Lower is better. Every column uses the same 6,144 puck trajectories. Each method within a column receives identical sensor readings and missingness. Only the diagnostic oracle additionally receives the simulator's current reliability.

| Forecaster | Nominal | Abrupt swap | Gradual drift | Dropout only | Drift + dropout |
|---|---:|---:|---:|---:|---:|
| Legacy whole-stream, current only | 0.1654 | 0.1717 | 0.7825 | 0.6745 | 1.1141 |
| Legacy whole-stream, with history | 0.1395 | 0.1459 | 0.7930 | 0.6576 | 1.1203 |
| Legacy per-axis, with history | 0.1492 | 0.1750 | 0.5230 | 0.6645 | 0.9338 |
| Frozen networks, fixed q=0.5 | 0.7395 | 0.7612 | 0.8150 | 1.0616 | 1.1257 |
| Frozen networks, matched binary | 0.1450 | 0.1622 | 0.4981 | 0.6604 | 0.9157 |
| Frozen networks, continuous grid | 0.1596 | 0.3002 | 0.5267 | 0.6706 | 0.9264 |
| Numerical, fixed q=0.5 | 0.2219 | 0.2332 | 0.2816 | 0.6439 | 0.7037 |
| Numerical, matched binary | 0.0406 | 0.0644 | 0.3552 | 0.4971 | 0.7736 |
| Numerical, continuous grid | 0.0282 | 0.1256 | 0.1972 | 0.4922 | 0.6319 |
| Oracle numerical, known q | 0.0204 | 0.0164 | 0.1746 | 0.4836 | 0.6120 |

![Endpoint forecast errors in five conditions and paired effects of replacing binary reliability with a continuous grid](figures/forecast_error.svg)

For the primary condition, each difference below is the first method's MSE minus the second's. Intervals use 5,000 paired resamples of the 24 independent streams. All secondary comparisons are descriptive.

| Drift + dropout comparison | MSE decrease (cells²) | Paired 95% interval | Streams improved |
|---|---:|---:|---:|
| **Primary** · legacy per-axis minus continuous neural | +0.0074 | [−0.0147, +0.0311] | 11/24 |
| Matched binary neural minus continuous neural | −0.0107 | [−0.0295, +0.0088] | 10/24 |
| Fixed numerical minus continuous numerical | +0.0718 | [+0.0551, +0.0882] | 24/24 |
| Binary numerical minus continuous numerical | +0.1417 | [+0.1022, +0.1842] | 24/24 |
| Continuous neural minus continuous numerical | +0.2945 | [+0.2782, +0.3114] | 24/24 |

The numerical improvement over binary was **18.3%** under drift plus dropout and **44.5%** under drift alone. Abrupt swaps reversed the ranking. The continuous numerical estimate scored 0.1256 versus 0.0644 for binary, losing on every stream. Under dropout without drift their absolute difference was only 0.0048, with a paired interval of [−0.0040, +0.0133]. Relative reductions use the two mean losses.

## What the reliability trace explains

For each sensor and axis, q is the fraction of the reliable noise law in a reading's error distribution. A camera can gradually become less precise even as its feed stays online. On drift plus dropout, the continuous estimate had a **mean absolute error in camera q of 0.1061** on the 0–1 scale. The matched binary posterior mean scored 0.2330, the legacy routing-weight proxy 0.2236, and the constant estimate 0.2850. The legacy quantity represents a swap probability converted to camera orientation. Its comparison with q is diagnostic. These measurements use hidden q after all non-oracle forecasts are fixed. [Reliability scores](results/reliability_scores.csv) · [Plotted data](results/trace.csv)

![True camera quality and three estimated reliability series on each axis, with aligned camera and telemetry outages](figures/reliability_trace.svg)

**Why better tracking can leave the neural forecasts almost unchanged.** The networks were trained on nominal wiring. Their new router interpolates four candidate forecasts. When one sensor drops out, every candidate gets the same surviving coordinates, so every neural routing rule makes the same prediction. A numerical model can still adjust how much uncertainty to attach to those coordinates. When both feeds disappear, the independent puck's best forecast is the prior mean (4,4).

| Available sensors under drift + dropout | Episodes | Legacy per-axis | Binary neural | Continuous neural | Binary numerical | Continuous numerical |
|---|---:|---:|---:|---:|---:|---:|
| Both | 4,195 | 0.5321 | 0.5055 | 0.5212 | 0.3765 | 0.1918 |
| One | 1,773 | 1.4447 | 1.4447 | 1.4447 | 1.2577 | 1.2035 |
| Neither | 176 | 5.3636 | 5.3636 | 5.3636 | 5.3636 | 5.3636 |

These are episode-pooled, conditional MSEs. The slight aggregate neural difference can arise only on the 4,195 episodes that have both feeds. The estimates at those times can still reflect earlier outages. [Stratum counts and loss sums](results/outage_strata.csv)

## How the test works

**Sensor failure.** Each episode draws an independent puck trajectory on the original reflecting 9×9 grid. The camera and telemetry each deliver positions for frames t=0,1,2. On each axis the camera's error follows q times the original reliable law plus (1−q) times the original weak law. Telemetry uses the complementary fraction. The generator draws each reading separately and clips at the walls. In drift conditions, q changes independently on x and y, with smooth, hidden phases and periods. An outage masks an entire feed for one or more episodes. The same seeds couple the trajectories, corruption draws and outage masks across conditions. [Simulator](simulator.py)

**Reliability and forecasting.** The three matched methods share a likelihood that enumerates all 18 equally probable start/direction states per axis. Their choices of q are a constant 0.5, two binary states with the historical 1/16 switching hazard, and 21 equally spaced values with a reflected Gaussian random walk (step SD 0.08). They skip missing measurements. The numerical method averages the t=5 position over the joint posterior of motion and q, counting the readings once. The neural method uses posterior mean q as a weight on the four original input assignments. The fixed baseline applies 0.5 to both sensors. The binary and continuous filters change both the available reliability states and the transition rule. [Matched filters and oracle](filters.py) · [Frozen network adapter](neural.py)

**What is known at prediction time.** The deployable API accepts the frozen router and delivered readings with their missingness. All methods operate forward from the first episode. They receive no scenario, clock phase, future observations, endpoint labels, previous endpoints, or true q. The numerical likelihood uses known motion and noise laws, a substantial advantage relative to learning those laws from scratch. It has no access to the realized hidden motion or q. The scoring-only oracle sees q, which makes it a reference for how much error remains even with perfect knowledge of sensor quality.

**Scope of the evidence.** All pilot streams are fresh draws from the same finite family. The trained networks, error laws and motion law are shared, so the intervals describe variability across streams, conditional on those choices. Reliability varies smoothly between episodes and stays fixed across an episode's three frames. Each axis assumes complementary quality, and outages are independent of both quality and motion. The experiment measures numerical forecasting and externally observable reliability tracking. Evidence about an upstream network's internal reasoning or collective intelligence would require separate tests.

## Literature and novelty

| Prior work | Relationship to this pilot |
|---|---|
| [Särkkä and Hartikainen, 2013](https://arxiv.org/abs/1302.0681) | Estimated state and time-varying noise covariances jointly with a Bayesian filter. Online noise adaptation has a clear precedent. |
| [Sinopoli et al., 2004](https://doi.org/10.1109/TAC.2004.834121) | Studied state estimation under intermittent observations. The present pilot models bursts with two-state per-sensor outage chains and scores finite forecast errors. |
| [Lee et al., IROS 2020](https://arxiv.org/abs/2010.13021) | Tested neural multimodal fusion within differentiable filters, including crossmodal weighting in physical and simulated tasks. The present experiment freezes the networks. |
| [Liang et al., NeurIPS 2021](https://arxiv.org/abs/2107.07502) | MultiBench evaluates robustness under noisy and missing modalities across tasks. A corruption benchmark by itself has extensive precedent. |
| [Sun, Wang and Luo, 2026 preprint](https://arxiv.org/abs/2604.02738) | Jointly studied intermittent packet loss, corrupted observations and unknown noise. This is close prior work for the combination of reliability adaptation and dropout. |

**Novelty assessment.** The contribution is an auditable result for this specific public benchmark. The study follows the same quality estimate into two forecasters, measures its accuracy against withheld simulator truth, and identifies an outage condition where changing neural routing weights mathematically cannot alter the forecast. The same controls also expose a regime where the continuous estimator loses. The reviewed literature establishes precedents for the underlying filtering and fusion ideas. This targeted review supports a benchmark-level contribution. A claim of algorithmic priority or real-sensor generalization would require wider evidence.

**Next discriminating experiment.** Freeze this result. On an independently specified fault generator, compare (1) interpolating the same frozen assignments, (2) a neural forecaster trained on graded corruption with an explicit missingness mask and estimated q, and (3) the numerical posterior mean. Include independent degradation of both feeds and a shifted noise law. Cross state-grid size with transition persistence to distinguish the benefits of intermediate reliability states from the assumed speed of change. Use new model and simulator seeds to test whether the observed advantage survives those changes.

## Reproduce and verify

The pilot used Python 3.12.16, NumPy 2.3.5, threadpoolctl 3.6.0 and Matplotlib 3.10.8. Run from the repository root on this branch. The original trained models are included in the checkout.

```sh
python -m pip install -r requirements.txt matplotlib==3.10.8
python adaptive_fusion/verify_source.py
python adaptive_fusion/continuous_drift/test_pilot.py -v
python -m unittest discover -s tests
python adaptive_fusion/continuous_drift/run_pilot.py --out /tmp/drift-replay/results
python adaptive_fusion/continuous_drift/plot_results.py --results /tmp/drift-replay/results --out /tmp/drift-replay/figures
diff -qr adaptive_fusion/continuous_drift/results /tmp/drift-replay/results
diff -qr adaptive_fusion/continuous_drift/figures /tmp/drift-replay/figures
```

The run verifies seven pinned upstream inputs and uses one BLAS thread. The score file has 1,200 rows (24 seeds × 5 scenarios × 10 methods). Six pilot regression tests check the original routers, causal prefixes, hidden-data isolation, shared sensor masks, exchange symmetry, outage fallbacks and an independently enumerated oracle. The 17 existing upstream tests also pass. A second complete run regenerated all five result files and both SVGs byte for byte in the recorded environment. Other Python, BLAS, font and plotting versions may give minor floating-point or rendering differences.
