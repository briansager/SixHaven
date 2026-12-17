"""SixHaven — Day 3: Uncoded QPSK AWGN SNR Sweep, Export & Monochrome BER Plot."""

from __future__ import annotations

import csv
import json
import math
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


def main() -> None:
    start_time = time.perf_counter()

    # --- 1. Simulation Config (CPU-friendly) ---
    seed = 42
    torch.manual_seed(seed)

    num_bits_per_symbol = 2  # QPSK
    coderate = 1.0  # uncoded baseline
    batch_size = 128
    num_symbols = 1024
    total_bits_per_point = batch_size * num_symbols * num_bits_per_symbol
    ebno_db_values = [float(db) for db in range(-2, 13)]  # -2.0 to 12.0 dB in 1.0 dB steps
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # --- 2. Build the PHY Blocks (Sionna 2.0 / PyTorch) ---
    binary_source = BinarySource()
    mapper = Mapper("qam", num_bits_per_symbol)
    awgn_channel = AWGN()
    demapper = Demapper("app", "qam", num_bits_per_symbol)

    # --- 3. Run the SNR Sweep ---
    results: list[dict[str, float]] = []

    with torch.no_grad():
        for ebno_db in ebno_db_values:
            no = ebnodb2no(ebno_db, num_bits_per_symbol, coderate)

            bits = binary_source([batch_size, num_symbols * num_bits_per_symbol])
            tx_symbols = mapper(bits)
            rx_symbols = awgn_channel(tx_symbols, no)
            llrs = demapper(rx_symbols, no)

            # Hard decision: LLR > 0 -> bit 1, else 0
            bits_hat = (llrs > 0).to(bits.dtype)

            sim_ber = float(compute_ber(bits, bits_hat).item())
            ebno_lin = 10.0 ** (ebno_db / 10.0)
            theory_ber = 0.5 * math.erfc(math.sqrt(ebno_lin))

            results.append(
                {
                    "ebno_db": ebno_db,
                    "simulated_ber": sim_ber,
                    "theoretical_ber": theory_ber,
                }
            )

    # --- 4. Print Aligned Console Table ---
    print("SixHaven — Uncoded QPSK over AWGN (Sionna 2.0)")
    print(f"Device               : {device}")
    print(f"Total bits per point : {total_bits_per_point:,}")
    print()
    header = f"{'Eb/N0 (dB)':>12} | {'Simulated BER':>15} | {'Theoretical BER':>15}"
    separator = f"{'-' * 12}-+-{'-' * 15}-+-{'-' * 15}"
    print(header)
    print(separator)
    for row in results:
        print(
            f"{row['ebno_db']:>12.1f} | "
            f"{row['simulated_ber']:>15.6e} | "
            f"{row['theoretical_ber']:>15.6e}"
        )

    # --- 5. Export CSV & JSON ---
    output_dir = Path("outputs")
    output_dir.mkdir(parents=True, exist_ok=True)

    csv_path = output_dir / "qpsk_awgn_sweep.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f, fieldnames=["ebno_db", "simulated_ber", "theoretical_ber"]
        )
        writer.writeheader()
        writer.writerows(results)

    metadata = {
        "project": "SixHaven",
        "modulation": "QPSK",
        "channel": "AWGN",
        "device": device,
        "total_bits_per_point": total_bits_per_point,
        "batch_size": batch_size,
        "num_symbols": num_symbols,
        "num_bits_per_symbol": num_bits_per_symbol,
        "coderate": coderate,
        "seed": seed,
    }

    json_path = output_dir / "qpsk_awgn_sweep.json"
    with json_path.open("w", encoding="utf-8") as f:
        json.dump({"metadata": metadata, "results": results}, f, indent=2)

    # --- 6. Generate Monochrome Editorial BER Plot ---
    plot_path = output_dir / "qpsk_awgn_ber.png"
    ebno_arr = np.array([r["ebno_db"] for r in results], dtype=float)
    sim_arr = np.array([r["simulated_ber"] for r in results], dtype=float)
    theory_arr = np.array([r["theoretical_ber"] for r in results], dtype=float)

    # Mask zero-error points so log-scale plotting stays clean without warnings
    sim_plot = np.where(sim_arr > 0.0, sim_arr, np.nan)

    fig, ax = plt.subplots(figsize=(8.0, 5.2), dpi=300)
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#FFFFFF")

    # Theoretical curve (dashed cobalt blue accent)
    ax.semilogy(
        ebno_arr,
        theory_arr,
        color="#0047AB",
        linestyle="--",
        linewidth=1.8,
        label="Theoretical QPSK BER",
        zorder=2,
    )

    # Simulated curve (solid black line with circular markers)
    ax.semilogy(
        ebno_arr,
        sim_plot,
        color="#000000",
        linestyle="-",
        linewidth=1.6,
        marker="o",
        markersize=5.5,
        markerfacecolor="#000000",
        markeredgecolor="#000000",
        label="Simulated BER (Sionna 2.0)",
        zorder=3,
    )

    # Axes styling (stark monochrome light-mode)
    ax.set_xlim(ebno_arr[0] - 0.3, ebno_arr[-1] + 0.3)
    ax.set_ylim(1e-5, 1e0)
    ax.set_xticks(ebno_arr)

    ax.set_title(
        "SixHaven — Uncoded QPSK over AWGN (Sionna 2.0, CPU)",
        fontsize=12.5,
        fontweight="bold",
        color="#000000",
        pad=14,
    )
    ax.set_xlabel("Eb/N0 (dB)", fontsize=11, color="#000000", labelpad=8)
    ax.set_ylabel("Bit Error Rate (BER)", fontsize=11, color="#000000", labelpad=8)

    # Crisp black spines and ticks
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
        labelsize=9.5,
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

    # Subtle gray dashed gridlines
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

    # Editorial legend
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
