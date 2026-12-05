# Prospective protocol for a one-sensor delay

Base revision: `639900cc08f8a53bec6bbad9847ea224c4c79288`. This is a follow-up on the public reflecting-puck study. Test outcomes will be generated only after the split, estimators and scoring rule are fixed and the test predictions are sealed.

## Intervention and information

Use the released seed-11 CNN and recurrent world model with their published per-axis fusion weights. At times 0, 1 and 2, the reference receives the unchanged camera window and either the current telemetry window or the recorded telemetry from times −d, 1−d and 2−d. Define its observed response as the delayed fused forecast minus the undelayed fused forecast, in (x,y) grid cells. The two replays have identical physical motion and share all noise samples at common timestamps. The frozen forecaster interprets both windows as current.

Extend the original reflecting law backward to frame −15. Sample current readings using the original seed sequence and two further independent random streams for earlier telemetry noise. Only current noisy readings of both feeds and the proposed integer delay enter the predictors. Past telemetry, latent states, future endpoints, and outputs of the reference forecaster on test cases are unavailable at prediction time. Scoring concerns the forecast change, with no claim of recovering the physical endpoint.

## Frozen design

- Fit once on 16,384 independent simulated episodes using seed 463100. For each, generate training labels at delays 1, 3, 5, 7, 9, 11 and 13 frames.
- Test on 32 fresh streams (seeds 463201 through 463232), each containing 128 independent episodes. Within an episode reuse the entire sensor record for all eight interventions.
- Hold out 2, 4, 6, 8, 10 and 12 frames for interpolation. Hold out 14 and 15 frames beyond the fitted lag range. All are shorter than one 16-frame cycle. Zero delay is an implementation check.
- Give all predictors the same nonlinear state features from the three noisy current samples, the published sensor likelihoods and motion law, and the same ridge-fitted signed response at each of the seven training delays. Share the fit and fixed ridge penalty (1.0 on the unnormalized Gram matrix) across delay heads. No model selection on test seeds or delays.
- **Phase model.** Use the known 16-frame period, a constant, and sine/cosine pairs at the first three harmonics to interpolate the seven fitted responses.
- **Classical time-lag model (primary comparator).** Natural cubic interpolation of the same seven fitted responses as a function of raw lag, extending linearly along the end tangent beyond the fitted range.
- **Period-matched classical control.** Ordinary periodic cubic spline through the same knots, closing the known cycle at frame 17 using the frame-1 knot. This grants the classical lag rule the same delay periodicity as the Fourier rule.
- **Additional controls.** Piecewise-linear interpolation with linear tails, and a predictor of zero displacement.

## Scoring and decision

The primary metric is mean Euclidean distance between the predicted and observed signed two-coordinate changes, in cells. Equal weight for each episode and each of the eight delay values. A win on the primary contrast requires a positive lower bound for the 95% paired bootstrap interval of raw-lag spline error minus Fourier error. A representation-specific claim additionally requires beating the period-matched spline. Report both signs and intervals even if unfavorable. The two delay subsets and individual delays are descriptive.

Also report absolute error in displacement magnitude, coordinate-wise MAE, and vertical direction accuracy for effects with absolute observed vertical movement at least 0.25 cells (a zero prediction misses). The vertical axis is chosen because the frozen fusion gives nearly all its vertical weight to telemetry. Report one prespecified example: first stream, first episode, six-frame delay.

Use 5,000 paired bootstrap resamples of whole streams, seed 463210. Intervals condition on the single training set, frozen networks and finite simulator. A gap between the periodic models and the raw-lag model can reflect knowledge of the cycle. Comparing the two periodic heads addresses whether this specific harmonic parameterization adds value. Since the visual input stays fixed, its contribution cancels in the measured forecast change. This comparison cannot establish a cross-sensor interference mechanism.

## Execution order

1. Fit the lag responses using training labels only. Produce both coordinates for every held-out intervention and write a digest of the prediction arrays, inputs and fitted weights.
2. Record that receipt on the experiment branch before computing any held-out response. In a separate scoring invocation, verify the digest, reproduce the same sensor readings, and then query the frozen pair for the observed shifts.
3. Publish the summary, per-delay and per-stream comparisons, prespecified example, a figure, and reproducible scripts on the experiment branch.
