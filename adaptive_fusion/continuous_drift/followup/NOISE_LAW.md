# Can received readings reveal that a sensor's error distribution has changed?

**On 24 fresh streams with wider sensor noise, inferring the noise law reduced endpoint error by 36.3% compared with keeping the original law.** The adaptive numerical forecast scored 1.0287 cells² versus 1.6140. Every stream improved. The paired mean decrease was 0.5853 cells² (95% stream bootstrap interval 0.5038–0.6677). A forecaster given the correct wide law scored 1.0305. Their mean difference was 0.0018 cells² in favor of adaptation, with a 95% interval of −0.0002 to +0.0044.

The [first experiment](README.md) found that wider weak-sensor noise reversed the numerical filter ranking. This narrower diagnosis was designed after discovering that failure. Its [protocol](LAW_PROTOCOL.md) was committed before scoring a further 24 streams × 256 episodes, using seeds disjoint from every preceding training and evaluation stream.

| Actual weak noise | Fixed nominal | Fixed midpoint | Fixed wide | Adaptive nominal/wide | Trained mask-only neural |
|---|---:|---:|---:|---:|---:|
| Nominal | 0.6916 | 0.7384 | 0.8001 | 0.6929 | 0.9974 |
| Midpoint, absent from adaptive candidates | 1.2125 | 0.9014 | 0.9219 | 0.9198 | 1.2669 |
| Wide | 1.6140 | 1.0467 | 1.0305 | 1.0287 | 1.5078 |

Values are mean squared endpoint error in cells². Each fixed numerical forecaster uses its column's weak error law throughout. The adaptive method's library contains exactly two laws. The neural comparator uses the three readouts trained in the first experiment, averaging their individual losses.

![Noise-law forecast scores and evidence accumulation on a prespecified stream](figures/noise_law.svg)

**How small was the cost when the original law was right?** The adaptive method scored 0.0013 cells² worse on nominal streams (0.19% higher error, paired interval for that cost 0.0002–0.0028). On wide streams it recovered essentially all of the gap to the fixed wide-law model. The numerical model knows the task dynamics and its candidate error distributions in advance. The gain measures the value of choosing between those supplied alternatives using observed tracks.

**What happens when neither candidate is exactly right?** In the midpoint condition, each weak reading was generated from an equal mixture of the nominal and wide error distributions. By the final episode, the adaptive method favored wide in 24/24 streams. It still scored 0.0184 cells² worse than the fixed midpoint model (95% interval for the excess 0.0068–0.0296). A high posterior probability can mean that one offered model fits better than the other even when both omit the true distribution. The true midpoint mixes errors per reading; the selector infers one stream-wide law. These are different probabilistic models.

## Inference, controls and provenance

For each candidate law, the filter estimates time-varying camera and telemetry quality independently on a 7×7 grid per axis. It sums over the 18 equally weighted motion states, obtaining both an endpoint prediction and the likelihood of the delivered observations. Starting with equal odds, it accumulates the two-axis evidence for nominal versus wide, then averages the candidates' forecasts using their updated probabilities. Both missing sensors contribute neutral evidence. No endpoint, true reliability or fault label enters this update.

Every arm at a given seed shares latent trajectories, all four quality curves, outage masks and measurement uniforms. Only the weak noise law changes. That law is constant over the stream; the strengths and outages remain time-varying. No new model was trained on the diagnosis seeds. The wider law was part of the simulator library before this investigation, which makes this a closed-set adaptation test. It does not establish identification of arbitrary distributions, calibration under unmodeled faults, or tracking of midstream law changes.

Recursive Bayesian model averaging is an established method. The contribution is the paired, reproducible measurement of how much of an observed failure it recovers, and the explicit midpoint case in which its posterior becomes confident about an incomplete candidate set. A direct next test would introduce midstream law switches after strong evidence has accumulated and evaluate adaptation delay against a filter that allows switching. [Raftery, Kárný and Ettler, 2010](https://pubmed.ncbi.nlm.nih.gov/20607102/)

[Prediction and generator code](law_check.py) · [Scoring runner](run_law.py) · [Full results](results/law_summary.json) · [Per-stream scores](results/law_streams.csv) · [Stream posterior summaries](results/law_posteriors.csv) · [Plotted trajectories](results/law_trace.csv) · [Independent scalar verification](test_law.py)

To reproduce after installing the dependencies listed in the [main follow-up](README.md), run the following from the repository root. The first command uses only QA seeds.

```sh
exp=adaptive_fusion/continuous_drift/followup
python "$exp/test_law.py" -v
python "$exp/run_law.py" --out /tmp/followup-replay/results --readouts "$exp/results/readouts.csv"
python "$exp/law_plot.py" --results /tmp/followup-replay/results --out /tmp/followup-replay/figures
```
