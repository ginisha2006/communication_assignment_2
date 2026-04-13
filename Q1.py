"""
Question 1
"""

import numpy as np
import scipy.io as sio
import matplotlib.pyplot as plt
from scipy.special import erf, erfc

# helper functions
def Q_func(x):
    return 0.5 * erfc(x / np.sqrt(2))

def normpdf(x):
    return np.exp(-0.5 * x**2) / np.sqrt(2 * np.pi)

B = 8
N_levels = 2**B   # 256

# Q1.2: Theoretical noise curves (fully vectorized, no loop needed)

gamma_vals = np.linspace(0.05, 6.0, 600)
sigma = 1.0

Vmax_vec = gamma_vals * sigma
Delta_vec = 2 * Vmax_vec / N_levels

# All array operations — no for loop
Pq_gran = (Delta_vec**2 / 12.0) * erf(gamma_vals / np.sqrt(2))
Pq_ol = 2 * ((sigma**2 + Vmax_vec**2) * Q_func(gamma_vals) - sigma * Vmax_vec * normpdf(gamma_vals))
Pq_tot = Pq_gran + Pq_ol

idx_opt = np.argmin(Pq_tot)
gamma_opt = gamma_vals[idx_opt]
print(f"Theoretical optimal loading factor  γ_opt = {gamma_opt:.3f}")

fig, ax = plt.subplots(figsize=(9, 5))
ax.semilogy(gamma_vals, Pq_gran, 'b-',  lw=2,   label='$P_{q,gran}$ (granular)')
ax.semilogy(gamma_vals, Pq_ol,   'r--', lw=2,   label='$P_{q,ol}$ (overload)')
ax.semilogy(gamma_vals, Pq_tot,  'k-',  lw=2.5, label='$P_{q,tot}$ (total)')
ax.axvline(gamma_opt, color='green', lw=1.5, ls=':', label=f'$\\gamma_{{opt}}$ = {gamma_opt:.2f}')
ax.set_xlabel('Loading factor  $\\gamma = V_{max}/\\sigma$', fontsize=13)
ax.set_ylabel('Quantisation noise power (normalised)', fontsize=13)
ax.set_title('Q1.2 — Theoretical quantisation noise vs loading factor (8-bit ADC)', fontsize=13)
ax.legend(fontsize=11); ax.grid(True, which='both', alpha=0.4); ax.set_xlim([0, 6])
plt.tight_layout()
plt.savefig('Q1_2_theoretical_noise.png', dpi=150)
plt.close("all")
print("Saved: Q1_2_theoretical_noise.png")

# Q1.3: Simulate quantizer on real OFDM dataset (vectorized sweep)

print("\nLoading ofdm_dataset.mat ...")
raw = sio.loadmat('ofdm_dataset.mat')
key = [k for k in raw.keys() if not k.startswith('_')][0]
signal = raw[key].flatten().real.astype(np.float64)
print(f"Signal length = {len(signal)},  key = '{key}'")

sigma_emp = np.std(signal)
signal_power = np.mean(signal**2)
print(f" Empirical σ = {sigma_emp:.6f}")

gamma_sweep = np.linspace(0.1, 6.0, 200)
sig_col = signal[:, np.newaxis] # shape (N, 1)
Vmax_row = (gamma_sweep * sigma_emp)[np.newaxis, :] # shape (1, M)
Delta_row = 2 * Vmax_row / N_levels # shape (1, M)

clipped = np.clip(sig_col, -Vmax_row, Vmax_row) # shape (N, M)
k = np.floor((clipped + Vmax_row) / Delta_row).astype(np.int32)
k = np.clip(k, 0, N_levels - 1)
quantised = -Vmax_row + (k + 0.5) * Delta_row # shape (N, M)

noise_power = np.mean((sig_col - quantised)**2, axis=0) # shape (M,)

with np.errstate(divide='ignore', invalid='ignore'):
    SQNR_emp = 10 * np.log10(signal_power / noise_power)

# Theoretical SQNR (vectorized)
Vmax_th  = gamma_sweep * sigma_emp
Delta_th = 2 * Vmax_th / N_levels
Pq_g_th  = (Delta_th**2 / 12.0) * erf(gamma_sweep / np.sqrt(2))
Pq_o_th  = 2 * ((sigma_emp**2 + Vmax_th**2) * Q_func(gamma_sweep) - sigma_emp * Vmax_th * normpdf(gamma_sweep))
Pq_t_th  = Pq_g_th + Pq_o_th
with np.errstate(divide='ignore', invalid='ignore'):
    SQNR_the = 10 * np.log10(signal_power / Pq_t_th)

idx_emp_opt = np.nanargmax(SQNR_emp)
gamma_emp_opt = gamma_sweep[idx_emp_opt]
print(f"Empirical optimal loading factor γ_opt = {gamma_emp_opt:.3f}")
print(f"Max empirical SQNR = {SQNR_emp[idx_emp_opt]:.2f} dB")

# Plots 
fig, ax = plt.subplots(figsize=(9, 5))
ax.plot(gamma_sweep, SQNR_the, 'b-',  lw=2, label='Theoretical SQNR (Gaussian assumption)')
ax.plot(gamma_sweep, SQNR_emp, 'r--', lw=2, label='Empirical SQNR (real OFDM dataset)')
ax.axvline(gamma_emp_opt, color='green', lw=1.5, ls=':', label=f'Empirical $\\gamma_{{opt}}$ = {gamma_emp_opt:.2f}')
ax.set_xlabel('Loading factor  $\\gamma = V_{max}/\\sigma$', fontsize=13)
ax.set_ylabel('SQNR (dB)', fontsize=13)
ax.set_title('Q1.3 — Theoretical vs Empirical SQNR for 8-bit Uniform Quantizer', fontsize=13)
ax.legend(fontsize=11); ax.grid(True, alpha=0.4); ax.set_xlim([0, 6])
plt.tight_layout()
plt.savefig('Q1_3_SQNR_comparison.png', dpi=150)
plt.close("all")
print("Saved: Q1_3_SQNR_comparison.png")

fig, ax = plt.subplots(figsize=(7, 4))
ax.hist(signal / sigma_emp, bins=120, density=True, alpha=0.6, color='steelblue', label='Empirical PDF (normalised)')
x_range = np.linspace(-5, 5, 400)
ax.plot(x_range, normpdf(x_range), 'r-', lw=2, label='Gaussian N(0,1)')
ax.set_xlabel('Normalised amplitude  $x/\\sigma$', fontsize=12)
ax.set_ylabel('Probability density', fontsize=12)
ax.set_title('Q1.3 — Empirical vs Theoretical PDF of OFDM signal', fontsize=12)
ax.legend(fontsize=11); ax.grid(True, alpha=0.4)
plt.tight_layout()


plt.savefig('Q1_3_histogram.png', dpi=150)
plt.close("all")
print("Saved: Q1_3_histogram.png")

print("\nDone with Q1.")
