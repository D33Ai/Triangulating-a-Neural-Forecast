# Predicting how a delayed sensor moves a neural forecast

**A phase-aware model reduced displacement error by 32.4% across eight unseen telemetry delays. Its advantage came from the 14- and 15-frame delays, both beyond the largest training delay. A classical time-lag spline had lower mean error at each of the six unseen delays inside the training range.**

This experiment asks whether the direction and size of a change in a frozen neural forecast can be predicted before delaying one input. It uses the public reflecting-puck simulator and its original CNN, recurrent world model and fusion weights. The outcome is a change in the forecast, measured in grid cells. The puck follows the same trajectory in every paired replay.

[Scientific report (PDF)](report/Sensor_Delay_Report.pdf) · [Technical review](TECHNICAL_REVIEW.md) · [Locked protocol](PROTOCOL.md) · [Predictions committed before replay](https://github.com/D33Ai/Triangulating-a-Neural-Forecast/blob/0e4286c7d313150d2f7b932b9238109fc82b08c7/adaptive_fusion/sensor_delay/results/prediction_receipt.json) · [Full scores and paired intervals](results/summary.json) · [Per-stream scores](results/stream_scores.csv)

![Mean displacement error and vertical direction accuracy for the four fitted models across the eight unseen delays](results/delay_results.svg)

## What happened to one forecast?

Before revealing any held-out response, we selected episode 0 of stream 463201 and announced a six-frame telemetry delay. The phase model predicted motion toward smaller x and larger y. Both splines predicted the same directions. Positive y denotes increasing grid coordinate.

| Forecast change in grid cells | Signed x | Signed y | Error in the two-coordinate change |
| --- | ---: | ---: | ---: |
| Phase-aware forecast | −0.143 | +4.092 | 0.092 |
| Classical time-lag spline | −0.143 | +4.031 | 0.081 |
| Period-matched classical spline | −0.143 | +4.041 | 0.080 |
| Observed in frozen neural forecast | **−0.063** | **+4.047** | |

## Results on withheld delays

The primary score is the average Euclidean distance between predicted and observed displacement vectors. Lower values indicate a better prediction of how the neural forecast changed. Each of the eight delay values contributes equal weight to the overall score.

| Predictor | Inside fitted range (2, 4, 6, 8, 10, 12 frames) | Beyond fitted range (14, 15 frames) | All eight delays | Vertical direction correct¹ |
| --- | ---: | ---: | ---: | ---: |
| Phase-aware, three Fourier harmonics | 0.3555 | **0.3519** | **0.3546** | 98.02% |
| Classical time-lag spline | 0.3430 | 1.0703 | 0.5249 | 97.84% |
| Period-matched classical spline | **0.3404** | 0.5028 | 0.3810 | 96.84% |
| Linear interpolation in lag | 0.3619 | 1.0456 | 0.5329 | **98.26%** |
| Always predict zero change | 3.0461 | 1.3480 | 2.6216 | 0.00% |

¹ Vertical direction is scored on the 30,381 of 32,768 cases in which the observed vertical change reached 0.25 cells in absolute value. All cases enter the displacement metric. The linear lag control scored highest on direction alone. The phase model's average absolute error in displacement magnitude was 0.330 cells, compared with 0.503 for the ordinary spline and 0.353 for the period-matched spline.

The phase model reduced mean vector error by 0.1703 cells relative to the ordinary spline (95% paired interval 0.1647–0.1758). Relative to the spline given the same period, it reduced error by 0.0265 cells (0.0248–0.0281), or 6.9%. Both comparisons met the prospective pooled decision rule.

Inside the training range, the ordinary spline led the phase model by 0.0124 cells on average (0.0105–0.0144). At 14 and 15 frames, the phase model led the ordinary spline by 0.7185 cells (0.6959–0.7401) and the period-matched spline by 0.1510 cells (0.1424–0.1591). The pooled outcome depends on how often these longer delays occur. The intervals resample 32 entire streams in pairs, conditional on one fitted training set and one frozen forecaster.

## Matched intervention and baselines

- Fit on 16,384 episodes at delays 1, 3, 5, 7, 9, 11 and 13. Evaluate 4,096 fresh episodes at eight different delays, giving 32,768 paired replays. The simulator has a finite set of clean trajectories. Fresh seeds produce new draws from that same law.
- Give all four fitted predictors the same six noisy coordinate pairs from frames 0, 1 and 2 and the proposed delay. At inference they cannot read the older telemetry record, latent positions, endpoint, or either frozen reference output. The replay shifts only telemetry and reuses the same measurement whenever two windows overlap.
- All four methods share the same ridge regression at seven training delays, with the same 301 state features derived from the nominal motion and noise laws. These include posterior probabilities of motion phases and sensor residuals. The comparison changes only the rule for predicting a response at an untrained lag.
- The phase model uses a 16-frame harmonic basis. A natural cubic spline uses raw frame lag with linear end-tangent extrapolation. The periodic cubic spline receives the same 16-frame period as the harmonic model. The ordinary linear rule supplies a simpler comparator. The physical cycle is known by construction. Fresh measurement noise and sample overlap can break exact periodicity of the observed response.
- The frozen fusion gives telemetry 98.24% of the vertical weight and 3.81% of the horizontal weight. Across the eight delays, the mean absolute observed change was 2.617 cells vertically and 0.076 horizontally. Since the current camera signal stays fixed and the fusion is additive, each coordinate's change equals the change in the recurrent output times its fixed weight. A full two-model replay verifies the optimized computation.

## Interpretation

In this simulator, knowledge of the cycle helped predict how far the frozen target would move at the two longer delays. The additional advantage of three harmonics over a periodic spline was smaller and was also concentrated at those delays. The result concerns response to an announced intervention under one motion law. Both periodic predictors run on classical hardware. Physical quantum effects, cross-sensor interference, internal neural reasoning and generalization to other systems are outside the evidence from this test.

A further test would withhold the cycle length as well as delay values and estimate the period from training observations alone. A frozen reference trained across multiple speeds or grid sizes would allow independent variation of period and delay.

## Reproduction

A second seal-and-score run reproduced all five prediction arrays and the observed displacement array bit for bit. An independent full CNN and recurrent-model replay of all eight delays for 128 episodes (stream 463224) differed from the archived displacements by at most 1.18 × 10⁻¹⁵ cells. The primary errors and paired intervals for all three delay groups were also recomputed from the archived arrays and agreed within 10⁻¹².

From the repository root, use the pinned requirements. The published receipt hashes the inputs, fitted coefficient array, prediction arrays, protocol and scripts. The archived prediction arrays support scoring without a refit. The following commands generate an independent replay in a new directory.

```sh
python -m pip install -r requirements.txt
python adaptive_fusion/sensor_delay/run.py seal --out /tmp/heldout-delay-replay
python adaptive_fusion/sensor_delay/run.py score --out /tmp/heldout-delay-replay
```

To score the exact sealed arrays, make a new directory, copy [predictions.npz](results/predictions.npz) and [prediction_receipt.json](results/prediction_receipt.json) into it, then run the score command with that directory. The scoring stage checks the paper protocol and source hashes, every prediction array and the current input digest for each stream before evaluating its delayed response. Array digests of a fresh floating-point fit can depend on the NumPy and BLAS build.

| Artifact | Contents |
| --- | --- |
| [Prediction arrays](results/predictions.npz) | Keys phase, lag_spline, periodic_spline, lag_linear and zero. Each array has shape (32, 128, 8, 2), ordered by stream, episode, held-out delay, and (x,y). |
| [Observed responses](results/observed.npz) | Key delta_xy, the measured change in the frozen model's forecast for each sealed prediction. Same shape and order. |
| [Summary](results/summary.json) | All scores, per-delay contrasts, cluster intervals, direction counts and the preselected example. |
| [Training and prediction](surrogates.py) · [Reference replays](reference.py) · [Scoring](score.py) · [Driver](run.py) | Shared features, delay rules, simulator, frozen-network replay, metrics and figure generation. |
