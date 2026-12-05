"""Observation-only model averaging across candidate weak-noise laws."""
from functools import lru_cache

import numpy as np
from scipy.special import expit

import data
from estimators import SLOW_MSD, diffusion_kernel
from filters import CONTAMINATION, ENDPOINT, _emission_table, _observations
from generator import _generate, generate


LAWS = ("nominal", "midpoint", "wide")
GRID = np.linspace(0, 1, 7)


def _weak_law(law):
    # All three laws use offsets -3,...,+3. The nominal law has zero tails.
    nominal = np.pad(data.WEAK, 1)
    if law == "nominal":
        return nominal
    if law == "wide":
        return data.SHIFTED_WEAK
    if law == "midpoint":
        return 0.5 * (nominal + data.SHIFTED_WEAK)
    raise ValueError(f"law must be one of {LAWS}")


def generate_check(seed, n, law):
    """Reuse the follow-up's independent strengths, paths, outages and uniforms."""
    if law in ("nominal", "wide"):
        return generate(seed, n, "independent" if law == "nominal" else "shifted")
    return _generate(seed, n, "independent", _weak_law(law))


@lru_cache(maxsize=3)
def _tracks(law):
    alphabet = data.SIZE + 1
    good = _emission_table(data.RELIABLE, CONTAMINATION)
    weak = _emission_table(_weak_law(law), CONTAMINATION)
    q = GRID[None, :, None]
    codes = np.arange(alphabet ** 3)
    table = np.ones((len(codes), len(GRID), len(ENDPOINT)))
    for frame, divisor in enumerate((alphabet ** 2, alphabet, 1)):
        symbol = (codes // divisor) % alphabet
        table *= q * good[frame, symbol, None] + (1 - q) * weak[frame, symbol, None]
    return table


def _fixed_law(codes, law, transition):
    """Marginalize shared motion, then filter independent camera/telemetry q."""
    count = len(GRID) ** 2
    prior = np.full((2, count), 1 / count)
    forecast = np.empty((len(codes), 2))
    log_evidence = np.empty(len(codes))
    table = _tracks(law)
    for start in range(0, len(codes), 256):
        batch = codes[start:start + 256]
        camera = table[batch[:, 0]]
        telemetry = table[batch[:, 1]].swapaxes(-1, -2)
        mass = (camera @ telemetry).reshape(len(batch), 2, count)
        moment = ((camera * ENDPOINT) @ telemetry).reshape(mass.shape)
        for offset, (likelihood, numerator) in enumerate(zip(mass, moment)):
            joint = prior * likelihood
            total = joint.sum(axis=1)
            forecast[start + offset] = (prior * numerator).sum(axis=1) / total
            # Each axis has 18 equiprobable fresh motion states per episode.
            log_evidence[start + offset] = np.log(total / len(ENDPOINT)).sum()
            prior = (joint / total[:, None]) @ transition
    return forecast, log_evidence


def predict(observed):
    """Return fixed-law and adaptive endpoints, and causal stream-level P(wide).

    Reinitialize per stream. The two candidate laws share a uniform prior;
    the midpoint is an evaluation control outside the adaptive candidate set.
    """
    delivered = _observations(observed)
    alphabet = data.SIZE + 1
    codes = np.einsum("nsfa,f->nsa", delivered, [alphabet ** 2, alphabet, 1])
    kernel = diffusion_kernel(len(GRID), SLOW_MSD)
    transition = np.kron(kernel, kernel)
    forecasts, log_likelihood = {}, {}
    for law in LAWS:
        forecasts[law], log_likelihood[law] = _fixed_law(codes, law, transition)
    log_odds = np.cumsum(log_likelihood["wide"] - log_likelihood["nominal"])
    wide = expit(log_odds)
    forecasts["adaptive"] = (1 - wide[:, None]) * forecasts["nominal"] + wide[:, None] * forecasts["wide"]
    return forecasts, wide
