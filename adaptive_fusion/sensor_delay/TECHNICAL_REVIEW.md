# Technical review of the held-out sensor-delay experiment

**Assessment, December 4, 2026.** The archived evidence supports a benchmark-specific contribution. Before applying a known telemetry delay, the investigators predicted the signed movement of one frozen neural forecast. Within the fitted lag range, both cubic splines produced lower mean displacement error than the three-harmonic model at all six unseen delays. At the two unseen delays beyond that range, the harmonic model gave the closest predictions. This review is an internal, AI-assisted computational and literature assessment. External peer review is pending.

[Scientific report](report/Sensor_Delay_Report.pdf) · [Protocol](PROTOCOL.md) · [Scoring tables and sample-level data](README.md) · [Executable audit](review/verify.py) · [Audit results](review/checks.json)

## What the experiment measures

The puck is held on exactly the same path. Only the time stamps supplying the recurrent network's telemetry change. The target is the difference between two predictions made by the original frozen network pair, in grid cells. A low response error means the surrogate anticipated the neural forecast's reaction. Measuring whether the resulting forecast placed the puck closer to its true endpoint would require a separate score.

In the example fixed before replay, the harmonic model anticipated a six-frame-delay response of (−0.143, +4.092) cells. The reference moved (−0.063, +4.047). The ordinary spline predicted (−0.143, +4.031) and was slightly closer on that episode. The example illustrates a signed prediction. The comparative conclusion uses all cases.

## What was checked

| Check | Evidence and assessment |
| --- | --- |
| Order of operations | The [protocol commit](https://github.com/D33Ai/Triangulating-a-Neural-Forecast/commit/1adc391b2f886db4f8c3f80c30c23cd46430fcec) precedes the [source and prediction receipt](https://github.com/D33Ai/Triangulating-a-Neural-Forecast/commit/0e4286c7d313150d2f7b932b9238109fc82b08c7), which precedes the [scored archive](https://github.com/D33Ai/Triangulating-a-Neural-Forecast/commit/03aa292ef9567efe7fe7d620c76b08764b3c22a6). Five prediction arrays and five protocol/source files match the sealed hashes. |
| Information access | Shared inputs are current noisy histories from both sensors and the proposed delay. No older telemetry or held-out frozen-model response enters the surrogate. The two replay windows reuse identical noisy readings at overlapping timestamps. All fitted predictors share simulator-informed state features and the same seven training-delay response fits. |
| Reference calculation | A fresh replay ran both released neural networks on three held-out streams (3,072 interventions). Direct subtraction of the two full forecasts agreed with the archived displacements within 1.3 × 10⁻¹⁵ grid cells per coordinate. |
| Aggregation and uncertainty | Recomputed Euclidean errors and 5,000 paired whole-stream bootstrap intervals from the released arrays. Positive pooled differences favored the harmonic model in 32 of 32 streams for both spline comparisons. Each episode contributes eight related interventions. Whole-stream resampling preserves their dependence. |
| More than one metric | On the prespecified vector error, smaller is better. On vertical direction alone the ordinary linear-lag model scored highest (98.26% versus 98.02% for the harmonic model, restricted to 30,381 cases with an observed vertical shift of at least 0.25 cells). |
| Scope of replication | Fresh simulation seeds provide new episodes under one finite motion and noise law. A second execution reproduced prediction and observed arrays bit for bit in the tested environment. Bootstrap intervals condition on this one trained response estimator and one frozen neural pair. |

## What the comparison with prior work supports

This was a targeted comparison of adjacent research on seasonality, perturbation fidelity and asynchronous sensors. It supports a claim about this benchmark. It cannot establish field-wide priority.

| Established work | What this experiment contributes |
| --- | --- |
| Harvey, Koopman & Riani (1997), *Modeling and Seasonal Adjustment of Weekly Observations*, develops trigonometric and periodic-spline models. De Livera, Hyndman & Snyder (2011), *Forecasting Time Series With Complex Seasonal Patterns Using Exponential Smoothing*, incorporates Fourier seasonality in forecasting. [Harvey et al.](https://doi.org/10.1080/07350015.1997.10524713) · [De Livera et al.](https://doi.org/10.1198/jasa.2011.tm09771) | Both rules receive identical fitted responses at seven lags. The periodic spline controls for knowledge of the cycle. This comparison quantifies when the chosen three-harmonic representation improves signed displacement prediction beyond that control. |
| Yeh et al. (2019), *On the (In)fidelity and Sensitivity of Explanations*, tests how closely explanations track changes in a model's output under perturbations. [NeurIPS paper](https://proceedings.neurips.cc/paper_files/paper/2019/hash/a7471fdc77b3435276507cc8f2dc2569-Abstract.html) | The released predictions specify a two-dimensional response to a preannounced delay for each episode. Numerical forecasts can be checked against later replays on genuinely withheld lag values. |
| Kuhse et al. (2024), *Sync or Sink? The Robustness of Sensor Fusion Against Temporal Misalignment*, evaluates the effect of misaligning a subset of sensors in camera–LiDAR fusion. [IEEE RTAS paper](https://doi.org/10.1109/RTAS61025.2024.00018) | This test adds a prospective magnitude and direction prediction for each timing intervention and compares matched lag rules under controlled physics. Its synthetic setup is narrower than a real camera–LiDAR evaluation. |

## Why the headline changes with the comparator

The harmonic model's pooled advantage over the raw-lag spline was 0.1703 cells (95% paired interval 0.1647–0.1758). The advantage over the period-matched spline was 0.0265 cells (0.0248–0.0281). Supplying the spline with the same period therefore closed **84.5% of the original absolute error gap**. This arithmetic describes three fitted estimators and does not identify a universal causal fraction.

Delays 14 and 15 are one and two frames beyond the largest training delay. On a 16-frame circle they lie on the unobserved arc between the knots at 13 and 1 (equivalent to 17). The ordinary spline extends its last tangent there. The two periodic models can connect the segments on both sides. New measurement noise and shared samples at short delays mean the observed neural response need not repeat perfectly after a physical cycle.

**Post-hoc sensitivity to the delay mix.** The published primary metric gives the two boundary delays 25% of the weight. Giving equal weight to delays within each group but changing the proportion of boundary delays changes the pooled ranking. For the archived group means, the estimated harmonic-versus-spline tie occurs at 1.70% boundary cases for the ordinary spline and 9.04% for the periodic spline. Compute the tie by solving (1 − p) times the interior mean gain plus p times the boundary mean gain equal to zero. These are descriptive break-even points for this archive. Deployment frequencies and their uncertainty would need separate measurement.

## Scientific interpretation and next discriminating test

For this additive forecaster the camera contribution cancels in the paired response. The recurrent model supplies about 98% of the vertical weight. This explains why vertical changes dominate and why the experiment gives little evidence about interactions between the sensors. The test establishes predictive fidelity to this output intervention. It leaves the network's internal reasoning and its physical endpoint accuracy as separate questions. All methods used classical computation.

The next discriminating experiment would withhold the period from the **entire feature pipeline** as well as the lag rules. Estimate it from permitted training observations, compare equally informed periodic and ordinary lag models across several training seeds, and seal predictions for new motion speeds, cycle lengths, and delay ranges before replay. A surviving advantage would extend the result beyond a known simulator cycle. Testing a genuine sensor interaction would require a frozen target whose response to one feed can change with the other.
