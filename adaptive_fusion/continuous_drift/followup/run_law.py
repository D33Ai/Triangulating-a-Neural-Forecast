"""Run the noise-law diagnosis on its predeclared fresh streams."""
import argparse
import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits
from runner import HERE, load_heads, loss, interval, write_csv
from law_check import LAWS, generate_check, predict

SEEDS = tuple(range(1506001, 1506025))
N = 256


def run(out, readouts):
    out.mkdir(parents=True, exist_ok=True)
    heads = load_heads(readouts)
    scores, trace, summaries = [], [], []
    for seed in SEEDS:
        for law in LAWS:
            received, _, target = generate_check(seed, N, law)
            received.setflags(write=False)
            forecasts, wide = predict(received)
            # The mask-only head ignores q by design. Pass neutral arrays to avoid
            # sharing latent qualities or recomputing an unused adaptive filter.
            neutral = np.full((N, 2), 0.5)
            errors = {m:loss(y, target) for m,y in forecasts.items()}
            errors["mask_only"] = np.mean([loss(h.predict(received, neutral, neutral)["mask_only"], target)
                                            for h in heads], axis=0)
            for method, error in errors.items():
                scores.append(dict(seed=seed, law=law, method=method, mse=float(error.mean())))
            summaries.append(dict(seed=seed, law=law, p_wide_final=float(wide[-1]),
                                  p_wide_mean=float(wide.mean())))
            if seed == SEEDS[0]:
                trace.extend(dict(seed=seed, law=law, episode=i, p_wide=float(p))
                             for i,p in enumerate(wide))
    write_csv(out/"law_streams.csv", scores)
    write_csv(out/"law_trace.csv", trace)
    write_csv(out/"law_posteriors.csv", summaries)
    result = {}
    for law in LAWS:
        vec = {m: np.array([r["mse"] for r in scores if r["law"] == law and r["method"] == m])
               for m in (*LAWS, "adaptive", "mask_only")}
        deltas = {}
        for a in (*LAWS, "mask_only"):
            d = vec[a] - vec["adaptive"]
            deltas[a+"_minus_adaptive"] = dict(mean=float(d.mean()), ci95=interval(d),
                                                relative_pct=float(100*d.mean()/vec[a].mean()),
                                                streams_improved=int((d>0).sum()))
        post = np.array([r["p_wide_final"] for r in summaries if r["law"] == law])
        result[law] = dict(mse={m:float(v.mean()) for m,v in vec.items()}, paired=deltas,
                           final_wide_probability_mean=float(post.mean()),
                           final_wide_over_half=int((post > 0.5).sum()))
    (out/"law_summary.json").write_text(json.dumps(dict(seeds=list(SEEDS), episodes=N,
        primary="wide/nominal_minus_adaptive", scenarios=result), indent=2)+"\n")
    print(result["wide"]["paired"]["nominal_minus_adaptive"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=HERE/"results")
    parser.add_argument("--readouts", type=Path, default=HERE/"results"/"readouts.csv")
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        run(args.out, args.readouts)
