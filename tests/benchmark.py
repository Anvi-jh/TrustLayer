"""Plant known traps in synthetic data and count how often TrustLayer catches them.

Clean datasets are included to measure false alarms.
Run:  python -m tests.benchmark
"""
import numpy as np
import pandas as pd

from trustlayer.checks import validate

RUNS = 100


def frame(group, value, **extra):
    return pd.DataFrame({"group": group, "value": value, **extra})


def clean(rng):
    g = np.repeat(["A", "B"], 200)
    return frame(g, rng.normal(50, 10, 400) + (g == "A") * 6, region=rng.choice(["N", "S"], 400))


def simpson(rng):
    # A is worse inside both segments, but mostly sits in the high-value segment.
    rows = []
    for g, seg, n, mean in [("A", "premium", 170, 78), ("B", "premium", 30, 83),
                            ("A", "basic", 30, 40), ("B", "basic", 170, 45)]:
        rows.append(frame([g] * n, rng.normal(mean, 6, n), segment=[seg] * n))
    return pd.concat(rows, ignore_index=True)


def outlier(rng):
    g = np.repeat(["A", "B"], 100)
    value = rng.normal(50, 5, 200)
    value[rng.choice(100, 3, replace=False)] = 600
    return frame(g, value)


def small_sample(rng):
    g = np.repeat(["A", "B"], 7)
    return frame(g, rng.normal(50, 10, 14) + (g == "A") * 6)


def pure_noise(rng):
    return frame(np.repeat(["A", "B"], 100), rng.normal(50, 10, 200))


def biased_missing(rng):
    data = clean(rng)
    data.loc[rng.choice(200, 70, replace=False), "value"] = np.nan
    return data


TRAPS = {"Simpson's paradox": (simpson, "Hidden factor"), "Outliers": (outlier, "Outliers"),
         "Small sample": (small_sample, "Sample size"), "Pure noise": (pure_noise, "Significance"),
         "Biased missing data": (biased_missing, "Missing data")}


def flagged(data):
    result = validate(data, "value", "group", ["A", "B"])
    return {c["check"] for c in result["checks"] if c["status"] != "pass"}, result["score"]


def run():
    caught = {name: sum(check in flagged(make(np.random.default_rng(seed)))[0] for seed in range(RUNS))
              for name, (make, check) in TRAPS.items()}
    alarms = sum(flagged(clean(np.random.default_rng(seed)))[1] < 80 for seed in range(RUNS))
    return caught, alarms


if __name__ == "__main__":
    caught, alarms = run()
    for name, count in caught.items():
        print(f"{name:22s} caught {count}/{RUNS}")
    print(f"{'Total':22s} caught {sum(caught.values())}/{RUNS * len(caught)}")
    print(f"False alarms on clean data: {alarms}/{RUNS}")
