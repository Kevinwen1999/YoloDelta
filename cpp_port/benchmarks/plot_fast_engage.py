"""Plot acquisition runs produced by run-fast-engage.ps1; requires matplotlib."""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evidence", type=Path)
    args = parser.parse_args()
    cases = [
        ("matched", "1 ms output delay / 0 ms modeled", "#2377a4"),
        ("delay24", "24 ms output delay / 0 ms modeled", "#cc493b"),
        ("delay24-modeled24", "24 ms output delay / 24 ms modeled", "#238b57"),
        ("delay24-response40", "24 ms delay, unmodeled / 40 ms response", "#9b69b5"),
    ]
    fig, axes = plt.subplots(2, 1, figsize=(11, 7.5), sharex=True)
    for name, label, color in cases:
        with (args.evidence / f"case-{name}" / "run.json").open(encoding="utf-8-sig") as stream:
            data = json.load(stream)
        start = data["samples"][0]["time_ms"]
        events = sorted(data["samples"] + data["movements"], key=lambda e: e["time_ms"])
        events = [e for e in events if start <= e["time_ms"] <= start + 1000]
        times = [e["time_ms"] - start for e in events]
        errors = [e["error_px"] for e in events]
        for index, axis in enumerate(axes):
            if index == 1 and name == "delay24-response40":
                continue
            axis.step(times, errors, where="post", color=color, label=label, linewidth=1.4)
    for axis in axes:
        axis.axhspan(-2, 2, color="#d7e9df", alpha=.65)
        axis.axhline(0, color="#555555", linewidth=.7)
        axis.axvspan(0, max(0, 500 - start), color="#dddddd", alpha=.18)
        axis.grid(alpha=.2)
        axis.set_ylabel("Signed target error (px)")
        axis.set_xlim(0, 1000)
    axes[0].set_ylim(-210, 420)
    axes[0].set_title("Full acquisition")
    axes[0].legend(fontsize=8.5, loc="upper right")
    axes[1].set_ylim(-30, 30)
    axes[1].set_title("Near-center detail; green band is ±2 px")
    axes[1].set_xlabel("Time after first available observation (ms)")
    fig.suptitle("Far engage: 400 px initial error, stationary target, perfect detections", fontsize=13)
    fig.text(.5, .014, "Gray interval: simulation time below 500 ms, excluded by the previous response summary. "
             "Controller response is 80 ms except the purple trace; simulated camera only.",
             ha="center", fontsize=8)
    fig.tight_layout(rect=(0, .04, 1, .96))
    fig.savefig(args.evidence / "acquisition.png", dpi=160)
    fig.savefig(args.evidence / "acquisition.svg")


if __name__ == "__main__":
    main()
