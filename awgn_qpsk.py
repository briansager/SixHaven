import math
import torch
from sionna.phy.mapping import BinarySource, Mapper, Demapper
from sionna.phy.channel import AWGN
from sionna.phy.utils import ebnodb2no, compute_ber

# --- 1. Simulation Config (CPU-friendly) ---
torch.manual_seed(42)
num_bits_per_symbol = 2   # 2 = QPSK
coderate = 1.0            # uncoded baseline
batch_size = 128          # small enough to run fast on CPU
num_symbols = 1024        # total bits per run = 128 * 1024 * 2 = 262,144 bits
ebno_db = 4.0             # SNR point to test (in dB)

# --- 2. Build the PHY Blocks ---
binary_source = BinarySource()
mapper = Mapper("qam", num_bits_per_symbol)
awgn_channel = AWGN()
demapper = Demapper("app", "qam", num_bits_per_symbol)

# --- 3. Run the Link Chain ---
no = ebnodb2no(ebno_db, num_bits_per_symbol, coderate)

bits = binary_source([batch_size, num_symbols * num_bits_per_symbol])
tx_symbols = mapper(bits)
rx_symbols = awgn_channel(tx_symbols, no)
llrs = demapper(rx_symbols, no)

# Hard decision: LLR > 0 -> bit 1, else 0
bits_hat = (llrs > 0).to(bits.dtype)

# --- 4. Compute Simulated vs. Theoretical BER ---
sim_ber = compute_ber(bits, bits_hat).item()

ebno_lin = 10 ** (ebno_db / 10.0)
theory_ber = 0.5 * math.erfc(math.sqrt(ebno_lin))

print(f"Project          : SixHaven (Day 2 - QPSK AWGN)")
print(f"Device           : {'cuda' if torch.cuda.is_available() else 'cpu'}")
print(f"Total bits sent  : {bits.numel():,}")
print(f"Eb/N0            : {ebno_db:.1f} dB")
print(f"Simulated BER    : {sim_ber:.6e}")
print(f"Theoretical BER  : {theory_ber:.6e}")
