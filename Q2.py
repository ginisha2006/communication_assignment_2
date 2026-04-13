"""
Question 2
"""

import numpy as np
import scipy.io as sio
import matplotlib.pyplot as plt
from scipy.signal import lfilter, correlate

# Load dataset

print("Loading cazac_radar_dataset.mat")
data = sio.loadmat('cazac_radar_dataset.mat')
possible_keys = [k for k in data.keys() if not k.startswith('_')]
print(f" Keys in file: {possible_keys}")

s = data['s'].flatten().astype(complex)   # transmitted reference (complex)
r = data['r'].flatten().astype(complex)   # received signal (complex)

print(f" Reference sequence s: length = {len(s)}, dtype = {s.dtype}")
print(f" Received signal r: length = {len(r)}, dtype = {r.dtype}")

N_clutter = 500   # first 500 samples are clutter only (n0 > 500)

# Q2.2: Estimate AR(1) parameter α̂ from clutter-only samples
v_clutter = r[:N_clutter]
R0 = np.mean(np.abs(v_clutter)**2)  # R̂_v[0]
R1 = np.mean(v_clutter[1:] * np.conj(v_clutter[:-1])) # R̂_v[1]
alpha_hat = R1 / R0

print(f"\nQ2.2 — AR(1) parameter estimate:")
print(f"  R̂_v[0] = {R0:.6f}")
print(f"  R̂_v[1] = {R1:.6f}")
print(f"  α̂  = {alpha_hat:.6f}  (|α̂| = {np.abs(alpha_hat):.4f})")

assert np.abs(alpha_hat) < 1.0, "AR process is not stable, check your data."

# Plot PSD of clutter to confirm it is colored
fig, ax = plt.subplots(figsize=(8, 4))
freqs = np.fft.fftfreq(N_clutter)
PSD   = np.abs(np.fft.fft(v_clutter))**2 / N_clutter
ax.semilogy(np.fft.fftshift(freqs), np.fft.fftshift(PSD), lw=1.2, color='steelblue')
ax.set_xlabel('Normalised frequency', fontsize=12)
ax.set_ylabel('Power spectral density', fontsize=12)
ax.set_title('Q2.2 — PSD of clutter segment (confirms low-frequency dominance)', fontsize=12)
ax.grid(True, which='both', alpha=0.4)
plt.tight_layout()
plt.savefig('Q2_2_clutter_PSD.png', dpi=150)
plt.close('all')
print("Saved: Q2_2_clutter_PSD.png")


# Q2.3: Design FIR pre-whitening filter

hw = np.array([1.0, -alpha_hat])   # complex FIR filter coefficients
print(f"\nQ2.3 — Pre-whitening FIR filter:")
print(f" H_w(z) = 1 - ({alpha_hat:.4f})·z⁻¹")
print(f" h_w[n] = δ[n] - α̂·δ[n-1]")


# Q2.4: Two parallel receiver architectures

def apply_filter(h, x):
    """Apply FIR filter h to complex signal x correctly."""
    return lfilter(h, [1.0], x)

# Receiver A: Naive Matched Filter — cross-correlate raw r with raw s
corr_A = correlate(r, s, mode='full')

# Correct lag axis from correlate output length
# correlate(a, b, 'full') gives length len(a)+len(b)-1
# lags go from -(len(s)-1) to +(len(r)-1)
lags = np.arange(-(len(s) - 1), len(r))

# Receiver B: Whitened Matched Filter
# Apply pre-whitening to BOTH r and s, then cross-correlate
r_white = apply_filter(hw, r)
s_white = apply_filter(hw, s)
corr_B  = correlate(r_white, s_white, mode='full')

print("\nQ2.4 — Cross-correlations computed.")
print(f" Correlation length: {len(corr_A)},  lag axis length: {len(lags)}")

# Q2.4: Correlation output summary 

# Print peak and noise floor magnitude for both receivers
# Noise floor excludes ±50 samples around peak (consistent with Q2.5)
window = 50
print("\nQ2.4 — Correlation output summary:")

for label, corr in [("Receiver A (Naive MF)", corr_A),("Receiver B (Whitened MF)", corr_B)]:
    mag = np.abs(corr)
    peak_idx = np.argmax(mag)
    peak_mag = mag[peak_idx]
    peak_lag = lags[peak_idx]

    # Exclude ±50 samples around peak for noise floor estimate
    noise_mask = np.ones(len(mag), dtype=bool)
    lo = max(0, peak_idx - window)
    hi = min(len(mag), peak_idx + window + 1)
    noise_mask[lo:hi] = False
    noise_floor_mag = np.mean(mag[noise_mask])

    print(f"\n  {label}:")
    print(f" Peak correlation magnitude = {peak_mag:.4f}")
    print(f" Peak at lag k = {peak_lag}")
    print(f" Mean noise floor magnitude = {noise_floor_mag:.4f}")
    print(f" Peak-to-noise floor ratio (linear) = {peak_mag/noise_floor_mag:.4f}")


# Q2.5: Peak detection and output SNR for both receivers

def analyse_receiver(corr, lags, name, window=50):
    """Find detection peak and compute output SNR in dB."""
    mag_sq = np.abs(corr)**2
    mag_dB = 10 * np.log10(mag_sq + 1e-30)

    peak_idx = np.argmax(mag_sq)
    peak_lag = lags[peak_idx]
    peak_power = mag_sq[peak_idx]

    # Noise floor: exclude ±window samples around peak
    noise_mask = np.ones(len(mag_sq), dtype=bool)
    lo = max(0, peak_idx - window)
    hi = min(len(mag_sq), peak_idx + window + 1)
    noise_mask[lo:hi] = False
    noise_floor = np.mean(mag_sq[noise_mask])

    SNR_dB = 10 * np.log10(peak_power / noise_floor)

    print(f"\n  {name}:")
    print(f" Peak lag (sample delay n₀) = {peak_lag}")
    print(f" Peak power = {peak_power:.4e}")
    print(f" Noise floor power = {noise_floor:.4e}")
    print(f" Output SNR = {SNR_dB:.2f} dB")

    return peak_lag, SNR_dB, mag_dB

print("\nQ2.5 — Detection results:")
peak_A, SNR_A, dB_A = analyse_receiver(corr_A, lags, "Receiver A (Naive MF)")
peak_B, SNR_B, dB_B = analyse_receiver(corr_B, lags, "Receiver B (Whitened MF)")

# Plot 1: Full lag range which shows overall noise floor behaviour
fig, axes = plt.subplots(2, 1, figsize=(11, 7), sharex=True)

axes[0].plot(lags, dB_A, 'b', lw=0.6, alpha=0.75)
axes[0].axvline(peak_A, color='r', lw=1.8, ls='--', label=f'n₀ = {peak_A}')
axes[0].set_ylabel('Correlation magnitude (dB)', fontsize=11)
axes[0].set_title(f'Receiver A — Naive Matched Filter  (SNR = {SNR_A:.1f} dB)', fontsize=12)
axes[0].legend(fontsize=10); axes[0].grid(True, alpha=0.4)
axes[0].set_ylim([np.percentile(dB_A, 1) - 5, np.max(dB_A) + 5])

axes[1].plot(lags, dB_B, 'g', lw=0.6, alpha=0.75)
axes[1].axvline(peak_B, color='r', lw=1.8, ls='--', label=f'n₀ = {peak_B}')
axes[1].set_ylabel('Correlation magnitude (dB)', fontsize=11)
axes[1].set_title(f'Receiver B — Whitened Matched Filter  (SNR = {SNR_B:.1f} dB)', fontsize=12)
axes[1].set_xlabel('Lag (samples)', fontsize=11)
axes[1].legend(fontsize=10); axes[1].grid(True, alpha=0.4)
axes[1].set_ylim([np.percentile(dB_B, 1) - 5, np.max(dB_B) + 5])

plt.suptitle('Q2.5 — Cross-correlation outputs (full range)', fontsize=13, y=1.01)
plt.tight_layout()
plt.savefig('Q2_5_receiver_full.png', dpi=150)
plt.close('all')
print("\nSaved: Q2_5_receiver_full.png")

# ── Plot 2: Zoomed ±300 samples around peak which clearly shows the spike
zoom = 300   # number of samples to show either side of peak

# Find peak index in lag array for both (should be same n0)
peak_idx_A = np.argmax(np.abs(corr_A)**2)
peak_idx_B = np.argmax(np.abs(corr_B)**2)

lo_A = max(0, peak_idx_A - zoom);  hi_A = min(len(lags), peak_idx_A + zoom)
lo_B = max(0, peak_idx_B - zoom);  hi_B = min(len(lags), peak_idx_B + zoom)

fig, axes = plt.subplots(2, 1, figsize=(11, 7))

axes[0].plot(lags[lo_A:hi_A], dB_A[lo_A:hi_A], 'b', lw=1.0)
axes[0].axvline(peak_A, color='r', lw=2.0, ls='--', label=f'Detection peak  n₀ = {peak_A}')
axes[0].set_ylabel('Correlation magnitude (dB)', fontsize=11)
axes[0].set_title(f'Receiver A — Naive Matched Filter  (SNR = {SNR_A:.1f} dB)', fontsize=12)
axes[0].legend(fontsize=10); axes[0].grid(True, alpha=0.4)

axes[1].plot(lags[lo_B:hi_B], dB_B[lo_B:hi_B], 'g', lw=1.0)
axes[1].axvline(peak_B, color='r', lw=2.0, ls='--', label=f'Detection peak  n₀ = {peak_B}')
axes[1].set_ylabel('Correlation magnitude (dB)', fontsize=11)
axes[1].set_title(f'Receiver B — Whitened Matched Filter  (SNR = {SNR_B:.1f} dB)', fontsize=12)
axes[1].set_xlabel('Lag (samples)', fontsize=11)
axes[1].legend(fontsize=10); axes[1].grid(True, alpha=0.4)

plt.suptitle(f'Q2.5 — Zoomed view (±{zoom} samples around detected peak)', fontsize=13, y=1.01)
plt.tight_layout()
plt.savefig('Q2_5_receiver_zoomed.png', dpi=150)
plt.close('all')
print("Saved: Q2_5_receiver_zoomed.png")

print("\n All Q2 computations complete.")

