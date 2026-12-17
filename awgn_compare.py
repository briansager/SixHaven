"""SixHaven — Day 4: Uncoded Modulation Comparison (QPSK vs. 16-QAM vs. 64-QAM)."""

from __future__ import annotations

import csv
import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sionna.phy.channel import AWGN
from sionna.phy.mapping import BinarySource, Demapper, Mapper
from sionna.phy.utils import compute_ber, ebnodb2no


def run_modulation_sweep(
    num_bits_per_symbol: int,
    ebno_db_values: list[float],
    batch_size: int,
    num_symbols: int,
    coderate: float,
    binary_source: BinarySource,
    awgn_channel: AWGN,
) -> list[float]:
    """Run an uncoded QAM AWGN BER sweep for a single modulation order."""
    mapper = Mapper("qam", num_bits_per_symbol)
    demapper = Demapper("app", "qam", num_bits_per_symbol)
    num_bits = num_symbols * num_bits_per_symbol

    ber_curve: list[float] = []
    with torch.no_grad():
        for ebno_db in ebno_db_values:
            no = ebnodb2no(ebno_db, num_bits_per_symbol, coderate)
            bits = binary_source([batch_size, num_bits])
            tx_symbols = mapper(bits)
            rx_symbols = awgn_channel(tx_symbols, no)
            llrs = demapper(rx_symbols, no)

            # Hard decision: LLR > 0 -> bit 1, else 0
            bits_hat = (llrs > 0).to(bits.dtype)
            ber_curve.append(float(compute_ber(bits, bits_hat).item()))

    return ber_curve


def main() -> None:
    start_time = time.perf_counter()

    # --- 1. Simulation Config (CPU-friendly) ---
    seed = 42
    torch.manual_seed(seed)

    coderate = 1.0  # uncoded baseline
    batch_size = 128
    num_symbols = 1024
    ebno_db_values = [float(db) for db in range(-2, 19)]  # -2.0 to 18.0 dB in 1.0 dB steps
    device = "cuda" if torch.cuda.is_available() else "cpu"

    modulations = [
        {"name": "QPSK", "key": "qpsk_ber", "num_bits_per_symbol": 2},
        {"name": "16-QAM", "key": "qam16_ber", "num_bits_per_symbol": 4},
        {"name": "64-QAM", "key": "qam64_ber", "num_bits_per_symbol": 6},
    ]

    total_bits_per_point = {
        mod["name"]: batch_size * num_symbols * mod["num_bits_per_symbol"]
        for mod in modulations
    }

    # --- 2. Shared PHY Blocks ---
    binary_source = BinarySource()
    awgn_channel = AWGN()

    # --- 3. Run Sweeps for Each Modulation ---
    ber_by_mod: dict[str, list[float]] = {}
    for mod in modulations:
        ber_by_mod[mod["name"]] = run_modulation_sweep(
            num_bits_per_symbol=mod["num_bits_per_symbol"],
            ebno_db_values=ebno_db_values,
            batch_size=batch_size,
            num_symbols=num_symbols,
            coderate=coderate,
            binary_source=binary_source,
            awgn_channel=awgn_channel,
        )

    rows: list[dict[str, float]] = []
    for idx, ebno_db in enumerate(ebno_db_values):
        rows.append(
            {
                "ebno_db": ebno_db,
                "qpsk_ber": ber_by_mod["QPSK"][idx],
                "qam16_ber": ber_by_mod["16-QAM"][idx],
                "qam64_ber": ber_by_mod["64-QAM"][idx],
            }
        )

    # --- 4. Print Aligned Console Table ---
    print("SixHaven — Uncoded QAM Comparison over AWGN (Sionna 2.0)")
    print(f"Device               : {device}")
    print(
        "Total bits per point : "
        + ", ".join(f"{name}={bits:,}" for name, bits in total_bits_per_point.items())
    )
    print()
    header = (
        f"{'Eb/N0 (dB)':>12} | "
        f"{'QPSK BER':>14} | "
        f"{'16-QAM BER':>14} | "
        f"{'64-QAM BER':>14}"
    )
    separator = f"{'-' * 12}-+-{'-' * 14}-+-{'-' * 14}-+-{'-' * 14}"
    print(header)
    print(separator)
    for row in rows:
        print(
            f"{row['ebno_db']:>12.1f} | "
            f"{row['qpsk_ber']:>14.6e} | "
            f"{row['qam16_ber']:>14.6e} | "
            f"{row['qam64_ber']:>14.6e}"
        )

    # --- 5. Export CSV & JSON ---
    output_dir = Path("outputs")
    output_dir.mkdir(parents=True, exist_ok=True)

    csv_path = output_dir / "awgn_mod_comparison.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f, fieldnames=["ebno_db", "qpsk_ber", "qam16_ber", "qam64_ber"]
        )
        writer.writeheader()
        writer.writerows(rows)

    metadata = {
        "project": "SixHaven",
        "channel": "AWGN",
        "modulations": [
            {
                "name": mod["name"],
                "num_bits_per_symbol": mod["num_bits_per_symbol"],
            }
            for mod in modulations
        ],
        "device": device,
        "total_bits_per_point": total_bits_per_point,
        "batch_size": batch_size,
        "num_symbols": num_symbols,
        "coderate": coderate,
        "seed": seed,
    }

    json_path = output_dir / "awgn_mod_comparison.json"
    with json_path.open("w", encoding="utf-8") as f:
        json.dump({"metadata": metadata, "results": rows}, f, indent=2)

    # --- 6. Generate Monochrome Editorial Comparison Plot ---
    plot_path = output_dir / "awgn_mod_comparison.png"
    ebno_arr = np.array(ebno_db_values, dtype=float)

    curve_styles = [
        {
            "name": "QPSK",
            "color": "#000000",
            "linestyle": "-",
            "marker": "o",
            "markersize": 5.2,
            "linewidth": 1.6,
            "zorder": 4,
        },
        {
            "name": "16-QAM",
            "color": "#333333",
            "linestyle": "--",
            "marker": "s",
            "markersize": 5.0,
            "linewidth": 1.6,
            "zorder": 3,
        },
        {
            "name": "64-QAM",
            "color": "#0047AB",
            "linestyle": ":",
            "marker": "^",
            "markersize": 5.6,
            "linewidth": 1.8,
            "zorder": 2,
        },
    ]

    fig, ax = plt.subplots(figsize=(8.6, 5.4), dpi=300)
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#FFFFFF")

    for style in curve_styles:
        vals = np.array(ber_by_mod[style["name"]], dtype=float)
        plot_vals = np.where(vals > 0.0, vals, np.nan)
        ax.semilogy(
            ebno_arr,
            plot_vals,
            color=style["color"],
            linestyle=style["linestyle"],
            linewidth=style["linewidth"],
            marker=style["marker"],
            markersize=style["markersize"],
            markerfacecolor=style["color"],
            markeredgecolor=style["color"],
            label=style["name"],
            zorder=style["zorder"],
        )

    ax.set_xlim(ebno_arr[0] - 0.4, ebno_arr[-1] + 0.4)
    ax.set_ylim(1e-5, 1e0)
    ax.set_xticks(ebno_arr)

    ax.set_title(
        "SixHaven — Uncoded QAM Comparison over AWGN (Sionna 2.0, CPU)",
        fontsize=12.5,
        fontweight="bold",
        color="#000000",
        pad=14,
    )
    ax.set_xlabel("Eb/N0 (dB)", fontsize=11, color="#000000", labelpad=8)
    ax.set_ylabel("Bit Error Rate (BER)", fontsize=11, color="#000000", labelpad=8)

    for spine_name in ("bottom", "left"):
        ax.spines[spine_name].set_color("#000000")
        ax.spines[spine_name].set_linewidth(1.1)
    for spine_name in ("top", "right"):
        ax.spines[spine_name].set_color("#D0D0D0")
        ax.spines[spine_name].set_linewidth(0.8)

    ax.tick_params(
        axis="both",
        which="major",
        colors="#000000",
        labelsize=9.0,
        length=5,
        width=1.0,
    )
    ax.tick_params(
        axis="y",
        which="minor",
        colors="#555555",
        length=3,
        width=0.7,
    )

    ax.grid(
        True,
        which="major",
        linestyle="--",
        linewidth=0.7,
        color="#CCCCCC",
        alpha=0.9,
        zorder=1,
    )
    ax.grid(
        True,
        which="minor",
        axis="y",
        linestyle=":",
        linewidth=0.5,
        color="#E2E2E2",
        alpha=0.8,
        zorder=1,
    )

    legend = ax.legend(
        loc="lower left",
        frameon=True,
        facecolor="#FFFFFF",
        edgecolor="#000000",
        framealpha=1.0,
        fontsize=9.5,
    )
    legend.get_frame().set_linewidth(0.8)

    fig.tight_layout()
    fig.savefig(plot_path, dpi=300, facecolor="#FFFFFF")
    plt.close(fig)

    elapsed = time.perf_counter() - start_time
    print()
    print(f"Saved CSV  : {csv_path}")
    print(f"Saved JSON : {json_path}")
    print(f"Saved Plot : {plot_path}")
    print(f"Total runtime: {elapsed:.2f} s")


if __name__ == "__main__":
    main()
