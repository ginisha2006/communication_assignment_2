"""
Question 3
"""

import numpy as np
import matplotlib.pyplot as plt

# Parameters
T = 1
beta = 0.5

# Frequency domain: H_RC(f)
f = np.linspace(-2, 2, 1000)

H = np.zeros_like(f)

for i in range(len(f)):
    if abs(f[i]) <= (1 - beta) / (2 * T):
        H[i] = T
    elif abs(f[i]) <= (1 + beta) / (2 * T):
        H[i] = (T / 2) * (1 + np.cos((np.pi * T / beta) * (abs(f[i]) - (1 - beta) / (2 * T))))
    else:
        H[i] = 0

# Time domain: h_RC(t) 
t = np.linspace(-5, 5, 2000)

h = np.zeros_like(t)

for i in range(len(t)):
    if t[i] == 0:
        h[i] = 1
    elif abs(2 * beta * t[i] / T) == 1:
        # handle singularity at t = ±T/(2β)
        h[i] = (beta / 2) * np.sin(np.pi / (2 * beta)) / (np.pi / (2 * beta))
    else:
        h[i] = (np.sin(np.pi * t[i] / T) / (np.pi * t[i] / T)) * \
               (np.cos(np.pi * beta * t[i] / T) / (1 - (2 * beta * t[i] / T) ** 2))

# Plotting

plt.figure(figsize=(12, 5))

# Frequency response
plt.subplot(1, 2, 1)
plt.plot(f, H)
plt.title("Raised Cosine Frequency Response $H_{RC}(f)$")
plt.xlabel("Frequency (f)")
plt.ylabel("Amplitude")
plt.grid(True)

# Time response
plt.subplot(1, 2, 2)
plt.plot(t, h)
plt.title("Raised Cosine Impulse Response $h_{RC}(t)$")
plt.xlabel("Time (t)")
plt.ylabel("Amplitude")
plt.grid(True)

plt.tight_layout()
plt.show() 