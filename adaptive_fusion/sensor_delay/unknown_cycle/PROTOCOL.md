# Unknown-cycle delay challenge | prospective pilot, December 5, 2026

## Estimand and decision

For a fixed puck trajectory, predict the signed two-coordinate change in the released frozen forecast when its last three telemetry readings are delayed by d frames. The camera input stays current. Score mean Euclidean distance between the predicted and observed **change**, in grid cells. A positive gain means the comparator's error exceeds the harmonic head's error. The primary contrast is the learned clock, 48 calibration frames, seven-coefficient harmonic versus seven-coefficient cyclic cubic spline, averaged equally over six unseen periods and the original eight held-out delays. Call the harmonic advantage supported in this pilot only if its paired percentile 95% interval lies strictly above zero AND all five training fits favor harmonics. Report any other outcome, including reversals. Secondary comparisons are descriptive and unadjusted.

## Information boundary

Use the released nine-cell grid, two sensor noise laws, seed-11 frozen camera CNN, recurrent world model and fusion weights. Vary speed via continuous triangular reflection, travel 16 grid cells per physical cycle, independent uniform starting phase per coordinate, round positions to the same nine categories before corrupting. This extends the original discrete law. The frozen target was trained at the original speed; output-response fidelity is the object measured here.

The features receive only noisy three-frame current camera/telemetry coordinates, a separate noisy calibration run from the same speed and the query delay. Calibration is from a different trajectory with independent phase and noise. A 48-frame calibration run is an added measurement compared with December 4. Both axes share speed. No period, true speed, simulator phase, hidden telemetry record, case/stratum ID, neural output or later readings of the current trajectory enter the feature or inference code. The generator uses period labels to create cases and the scorer uses them for diagnostics. Unknown means the case's true cycle is withheld; the period-seeking models have a periodic inductive bias and a broad search range of 5–64 frames. Fit-time teacher labels are derived solely from training observations. No transductive pooling across held-out episodes. A 12-frame test may use a student trained with a 48-frame teacher; the direct numerical estimate on that test uses 12 frames.

## Fixed design

| Component | Locked choice |
| --- | --- |
| Training | 5 independent fits at seeds 832901..832905; 3,072 episodes each, equally split over periods 12, 16, 20, 24 frames. Seven training delays 1,3,5,7,9,11,13. |
| Evaluation | Periods 10,14,18,22,28,32 frames. Six independently seeded streams per length, 48 episodes each. Stream seeds 941201..941236 in period-major order. Every fit predicts the same 1,728 episodes. |
| Primary lag mix | 2,4,6,8,10,12 (inside fitted lag range) and 14,15 (boundary), equal weight per delay. 13,824 primary interventions. |
| Additional stress | Delays 18 and 21 excluded from primary metric, 3,456 additional interventions. Periods 10,28,32 are outside the fitted period range. |
| Clocks | Numerical floating-mean single-frequency fit from four observed calibration channels. Fit the frequency continuously via a 513-point frequency search and local quadratic refinement. Learned clock predicts log frequency from observed normalized squared increments up to half the prefix and log variance/first-increment energy. Train 12- and 48-frame students against training-only 48-frame numerical estimates. Linear and 64 random tanh features, projection seed 910531, ridge 0.001. |
| Matched rules | Cross both clocks with both contexts (48,12) and harmonic, periodic cubic spline, ordinary natural cubic spline, piecewise-linear lag rules. Each gets the same state, scalar clock estimate, training targets, seven lag basis functions and fit budget. Every method learns state-conditioned coefficients. A zero-displacement reference checks scale. |
| State | 12 current coordinates, 8 first differences, inferred frequency, training-only standardization, 32 fixed random tanh features (830271), intercept. Raw heads receive the same frequency as a state feature. Seven Fourier terms (constant plus three sine/cosine pairs) or seven uniform cyclic cubic basis functions. Normalize periodic bases on a phase grid for comparable functional penalties, shared ridge strength 0.0001. The raw spline and linear rules share seven fitted knot values and extrapolate with their respective end tangents. |
| Inference | Percentile paired 5,000-draw bootstrap. Resample the five training fits, and independently resample whole test streams within each fixed period. Use common indices across predictors, retain all delays/episodes within a sampled stream. Report per-fit gains. Periods, target weights, motion law and model settings are fixed; five fits limit inference on training variability. |
| Diagnostics | Report period estimation errors, primary scores by period, observed delay and inside/outside training ranges, short-context sensitivity, longer delays and clock-by-head comparisons. Retain signed 2D arrays. Preselected example: first fit, period 18, first stream in that stratum, episode 0, delay 14. |

## Seal and replay order

1. Commit protocol before accessing held-out responses. Freeze scripts, seeds and settings before making predictions. Verify the released input digests and check full-versus-optimized target on a separate audit sample.
2. Fit on the seven training-delay responses only. Generate only visible held-out observations. Archive float32 predictions and estimated periods; hash files, input arrays, protocol and source. Commit receipt on the research branch before producing held-out targets. The deterministic generator is public. The seal is a prospective process check, not a cryptographic secret.
3. Verify source, all prediction files, receipt, and regenerated observations before generating outcomes. Calculate scores from the sealed precisions, with float64 targets. Independently reproduce or audit from the persisted arrays. Preserve main and report all prespecified comparisons.

No tuning or model selection on the evaluation set. The prior benchmark and this variable-speed benchmark use different information and data distributions. Their absolute error levels are not a longitudinal performance comparison.
