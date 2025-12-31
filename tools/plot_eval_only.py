import argparse
import csv
import os
from typing import List, Optional, Sequence

import numpy as np


def _gaussian_kde(xs: np.ndarray, samples: np.ndarray) -> np.ndarray:
    if samples.size == 0:
        return np.zeros_like(xs)
    if samples.size == 1:
        return np.zeros_like(xs)
    std = float(np.std(samples, ddof=1))
    if std <= 0.0:
        return np.zeros_like(xs)
    n = float(samples.size)
    bandwidth = 1.06 * std * (n ** (-1.0 / 5.0))
    if bandwidth <= 0.0:
        return np.zeros_like(xs)
    diffs = (xs[:, None] - samples[None, :]) / bandwidth
    kernel = np.exp(-0.5 * diffs * diffs)
    coef = 1.0 / (bandwidth * np.sqrt(2.0 * np.pi))
    return coef * np.mean(kernel, axis=1)


def _plot_metric(
    ax,
    *,
    vals_fds: List[float],
    vals_adap: List[float],
    vals_ddqn: Optional[List[float]] = None,
    title: str,
) -> None:
    if not vals_fds or not vals_adap:
        return
    fds = np.array(vals_fds, dtype=np.float64)
    adap = np.array(vals_adap, dtype=np.float64)
    ddqn = None
    if vals_ddqn:
        ddqn = np.array(vals_ddqn, dtype=np.float64)
        xmin = float(min(np.min(fds), np.min(adap), np.min(ddqn)))
        xmax = float(max(np.max(fds), np.max(adap), np.max(ddqn)))
    else:
        xmin = float(min(np.min(fds), np.min(adap)))
        xmax = float(max(np.max(fds), np.max(adap)))
    xs = np.linspace(xmin, xmax, 300)

    color_adap = "tab:blue"
    color_fds = "tab:orange"
    color_ddqn = "tab:green"

    ax.hist(adap, bins=15, density=True, alpha=0.35, color=color_adap, label="DQN TLCS")
    ax.hist(fds, bins=15, density=True, alpha=0.35, color=color_fds, label="FDS TLCS")
    ax.plot(xs, _gaussian_kde(xs, adap), color=color_adap, linewidth=1.6)
    ax.plot(xs, _gaussian_kde(xs, fds), color=color_fds, linewidth=1.6)
    if ddqn is not None:
        ax.hist(ddqn, bins=15, density=True, alpha=0.35, color=color_ddqn, label="Ours")
        ax.plot(xs, _gaussian_kde(xs, ddqn), color=color_ddqn, linewidth=1.6)
    ax.set_title(title)
    ax.set_xlabel(title)
    ax.set_ylabel("density")
    ax.grid(False)
    ax.legend()


def plot_hist_compare(
    vals_fds: List[float],
    vals_adap: List[float],
    title: str,
    out_png: str,
    vals_ddqn: Optional[List[float]] = None,
) -> None:
    import matplotlib.pyplot as plt

    if not vals_fds or not vals_adap:
        return
    fig, ax = plt.subplots(1, 1, figsize=(6, 4))
    _plot_metric(ax, vals_fds=vals_fds, vals_adap=vals_adap, vals_ddqn=vals_ddqn, title=title)
    fig.tight_layout()
    fig.savefig(out_png, dpi=150)
    plt.close(fig)


def plot_eval_panels(
    *,
    fds_nwt_abs: List[float],
    adap_nwt_abs: List[float],
    fds_vqs: List[float],
    adap_vqs: List[float],
    ddqn_nwt_abs: Optional[List[float]] = None,
    ddqn_vqs: Optional[List[float]] = None,
    out_png: str,
) -> None:
    import matplotlib.pyplot as plt

    if not fds_nwt_abs or not adap_nwt_abs:
        return
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    _plot_metric(
        axes[0],
        vals_fds=fds_nwt_abs,
        vals_adap=adap_nwt_abs,
        vals_ddqn=ddqn_nwt_abs,
        title="Cumulative Negative Wait Time",
    )
    _plot_metric(
        axes[1],
        vals_fds=fds_vqs,
        vals_adap=adap_vqs,
        vals_ddqn=ddqn_vqs,
        title="Cumulative Vehicle Queue Size",
    )
    fig.tight_layout()
    fig.savefig(out_png, dpi=150)
    plt.close(fig)


def _read_csv(path: str) -> dict:
    with open(path, newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        rows = list(reader)
    if not rows:
        raise RuntimeError(f"No rows found in {path}")

    def col_floats(name: str) -> List[float]:
        vals = []
        for row in rows:
            raw = row.get(name, "")
            if raw == "" or raw is None:
                continue
            vals.append(float(raw))
        return vals

    return {
        "fds_nwt_abs": col_floats("fds_nwt_abs"),
        "adap_nwt_abs": col_floats("adap_nwt_abs"),
        "fds_vqs": col_floats("fds_vqs"),
        "adap_vqs": col_floats("adap_vqs"),
        "ddqn_nwt_abs": col_floats("ddqn_nwt_abs"),
        "ddqn_vqs": col_floats("ddqn_vqs"),
    }


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Plot eval histograms from eval.csv only (no SUMO).")
    p.add_argument("--csv", default=os.path.join("results", "eval", "eval.csv"))
    p.add_argument("--outdir", default=os.path.join("results", "eval"))
    return p.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    csv_path = os.path.abspath(args.csv)
    outdir = os.path.abspath(args.outdir)
    os.makedirs(outdir, exist_ok=True)

    data = _read_csv(csv_path)
    ddqn_nwt = data["ddqn_nwt_abs"] or None
    ddqn_vqs = data["ddqn_vqs"] or None

    plot_hist_compare(
        data["fds_nwt_abs"],
        data["adap_nwt_abs"],
        "Cumulative Negative Wait Time",
        os.path.join(outdir, "eval_nwt.png"),
        vals_ddqn=ddqn_nwt,
    )
    plot_hist_compare(
        data["fds_vqs"],
        data["adap_vqs"],
        "Cumulative Vehicle Queue Size",
        os.path.join(outdir, "eval_vqs.png"),
        vals_ddqn=ddqn_vqs,
    )
    plot_eval_panels(
        fds_nwt_abs=data["fds_nwt_abs"],
        adap_nwt_abs=data["adap_nwt_abs"],
        fds_vqs=data["fds_vqs"],
        adap_vqs=data["adap_vqs"],
        ddqn_nwt_abs=ddqn_nwt,
        ddqn_vqs=ddqn_vqs,
        out_png=os.path.join(outdir, "eval_hist.png"),
    )
    print(f"Saved plots to {outdir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
