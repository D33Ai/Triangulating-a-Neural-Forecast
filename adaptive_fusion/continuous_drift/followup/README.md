# When does telling a neural forecast which sensor to trust help?

**The answer changed with the fault.** On 32 held-out streams where camera and telemetry quality varied independently, providing causal sensor-quality estimates increased mean squared endpoint error by **1.40%**. The same feature reduced error **6.77%** under complementary drift and **13.39%** under abrupt swaps. A second, paired stress test changed only the weak noise distribution and reversed the ranking of fine-grid and binary numerical filters at both matched transition speeds.

[Locked protocol](PROTOCOL.md) · [Experiment runner](runner.py) · [Raw stream scores](results/stream_scores.csv) · [Full results and paired intervals](results/summary.json) · [Initial December 4 pilot](../README.md)

A [second experiment on 24 additional streams](NOISE_LAW.md) tested the wider-noise failure directly. Inferring the weak noise law from readings cut forecast error by 36.3% relative to retaining the nominal law.

## Neural forecast results

MSE is squared grid cells per coordinate at t=5. Each condition contains 8,192 trajectory draws. Both trained heads see the same readings and missingness. The quality-aware head also gets a causal filter's posterior means for camera and telemetry reliability. For each stream we average the individual losses of three independently trained models. The paired 95% intervals resample entire streams and condition on the three fitted models.

| Condition, all with burst outages | Mask only | Mask + quality | MSE decrease with quality (95% interval) | Streams improved |
|---|---:|---:|---:|---:|
| Complementary drift | 0.9479 | 0.8837 | +0.0642 [0.0527, 0.0761] | 32/32 |
| **Independent drift (primary)** | **0.9590** | **0.9724** | **−0.0134 [−0.0241, −0.0037]** | **11/32** |
| Independent drift, wider noise | 1.4330 | 1.4435 | −0.0106 [−0.0234, 0.0024] | 11/32 |
| Abrupt swaps | 0.8919 | 0.7724 | +0.1194 [0.1079, 0.1314] | 32/32 |

![Held-out errors, paired neural and numerical comparisons](figures/results.svg)

**The primary difference was concentrated in one-sensor episodes.** With one feed available (2,110 episodes), mask-only scored 1.4171 and mask-plus-quality scored 1.4725. With both feeds (5,901 episodes), they scored 0.6626 and 0.6613. With neither feed (181 episodes), both predicted the center and scored 5.2845. Each of the three training fits individually favored mask-only in the primary condition, by 0.0094–0.0160 cells². [Per-fit scores](results/fit_scores.csv) · [Outage counts and loss sums](results/outages.csv)

**Did the trained model use the quality estimates?** Yes. On the same independent test streams, feeding the quality-aware model neutral values raised its MSE from 0.9724 to 1.0029. Delaying those estimates by 16 episodes raised it to 1.0374. These interventions establish sensitivity to current estimates. The separately trained mask-only comparator still achieved better forecasts. Intervening after training can itself create a distribution shift.

## Numerical controls

| Numerical forecaster | Complementary | Independent | Wider noise | Abrupt |
|---|---:|---:|---:|---:|
| Fixed quality at 0.5 | 0.6579 | 0.6607 | 1.6537 | 0.6274 |
| Binary states, slow | 0.6684 | 0.8480 | 1.4743 | 0.4621 |
| 11 states, slow | 0.5736 | 0.6515 | 1.6180 | 0.4915 |
| Binary states, fast | 0.6734 | 0.8272 | 1.4503 | 0.4630 |
| 11 states, fast | 0.5942 | 0.6573 | 1.6177 | 0.4955 |
| 7 states, complementary qualities | 0.5740 | 0.6515 | 1.6173 | 0.4890 |
| 7×7 states, independent qualities | 0.5748 | 0.6469 | 1.5514 | 0.5089 |

**The grid-resolution result reversed when the noise model was wrong.** With independent drift at the fast speed, the 11-state filter improved on binary by 0.1699 cells² [0.1394, 0.2032] under the assumed weak noise law. Widening the actual noise while holding latent qualities, trajectories, masks and uniforms fixed changed the effect to **−0.1674** [−0.2164, −0.1174]. Slow-speed filters showed the same reversal. Matching stationary mean squared changes separates grid resolution from that particular measure of speed. The transition shapes still differ. In the shifted condition, the trained mask-only method had the lowest mean error among the eleven main methods. A leaderboard rank alone supplies no paired test against every comparator.

**Quality accuracy and endpoint accuracy diverged.** On independent drift, the 7×7 filter reduced quality MAE from 0.1789 under forced complementarity to 0.1236. Endpoint MSE dropped only 0.0046 [−0.0008, 0.0101]. Under shifted noise, independent quality improved over forced complementarity by 0.0659 cells² [0.0539, 0.0785], although both were beaten by the fast binary filter. Numerical models have access to the simulator's motion and nominal emission laws. [Quality scores](results/quality_scores.csv) · [Filter implementations](estimators.py)

## What was trained and what was withheld

Each training set contained 8,192 episodes with independent or complementary drift. Each head shares the same 384 fixed random ReLU features, linear features, board-reflection symmetry and ridge-trained readout procedure. The inputs encode observed coordinates, availability and within-episode motion. The quality-aware variant also uses estimated reliability and its products with the sensor features. This is a supervised random-feature neural readout. The larger upstream CNN and world model serve as frozen references. No upstream network was retrained. [Model code](learned.py) · [Released readout weights](results/readouts.csv)

A stream has a new puck per episode and can retain its sensor condition across episodes. The independent generator smoothly varies all four sensor-axis strengths using random anchors. The complementary generator uses sinusoids with opposed quality. Differences between these two conditions combine changes in correlations, marginal strength ranges and temporal profiles. The noise-shift comparison preserves the same independent strengths. Abrupt and shifted conditions were excluded from training. The predictors receive current and past delivered readings, with explicit missingness. Outcome labels are confined to disjoint offline fitting and scoring. The simulator's true quality is used only for evaluation. [Generator](generator.py) · [Regression tests](test_followup.py)

## Research interpretation

The contribution is a reproducible counterexample to the idea that accurate reliability estimates universally improve a neural forecast. It is specific to these filters, learned readouts, finite simulator and corruption processes. Adaptive noise filtering, learned crossmodal weighting and multimodal corruption benchmarks all have prior literature. The model's sensitivity to the quality feature is an observable behavior. The experiment supplies no direct evidence about the internal reasoning of a frontier neural network. [Särkkä and Hartikainen, 2013](https://arxiv.org/abs/1302.0681) · [Lee et al., IROS 2020](https://arxiv.org/abs/2010.13021) · [MultiBench, NeurIPS 2021](https://arxiv.org/abs/2107.07502)

## Reproduce

From the repository root with Python 3.12 and the pinned dependencies, run the following. The scoring script trains three pairs, saves the readouts, reloads and verifies them, then evaluates. To replay future data, load the readouts with runner.load_heads and call runner.forecast with delivered readings, restored heads and the upstream NeuralRouter. Run each stream separately to reset temporal priors.

```sh
python -m pip install -r requirements.txt matplotlib==3.10.8
exp=adaptive_fusion/continuous_drift/followup
python "$exp/test_followup.py" -v
python "$exp/runner.py" --out /tmp/followup-replay/results
python "$exp/plot.py" --results /tmp/followup-replay/results --out /tmp/followup-replay/figures
```
