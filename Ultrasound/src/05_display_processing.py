"""
Display processing: linear vs log, dynamic range, gain (offset)
----------------------------------------------------------------

The beamformed envelope covers a huge amplitude range — bright specular
reflectors can be 10^3 - 10^4 times stronger than diffuse tissue.
A monitor can only show ~256 gray levels, so we have to compress
that range for display. The standard recipe has three knobs:

    img_dB = 20 * log10( env / env_max )      # log compression
    img    = clip( img_dB + gain,  -DR, 0 )   # gain shifts, DR clips
    img    = ( img + DR ) / DR                # rescale to [0, 1]

* log compression      -- converts multiplicative amplitude range
                          (10^N) into an additive one (20 N dB).
* dynamic range DR     -- width of the display window in dB.
                          Small DR = high contrast, but weak
                          echoes disappear.
                          Large DR = every echo visible, but
                          shadows and cysts get filled with noise.
* gain (display offset)-- shifts the whole window up/down in dB.
                          Equivalent to overall brightness.

Outputs:
    figures/dp_linear_vs_log.png
    figures/dp_dynamic_range_grid.png
    figures/dp_gain_grid.png
    figures/dp_histograms.png
    figures/dp_dr_sweep.gif
    figures/dp_gain_sweep.gif
"""

import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter

OUT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIG_DIR = os.path.join(OUT_DIR, "figures")
NPZ     = os.path.join(OUT_DIR, "ultrasound_arrays.npz")

data     = np.load(NPZ)
envelope = data["envelope"]
line_x   = data["line_x"]
z_axis   = data["z_axis"]

extent = [line_x.min()*1e3, line_x.max()*1e3,
          z_axis.max()*1e3, z_axis.min()*1e3]

env_max = envelope.max()
env_n   = envelope / (env_max + 1e-12)                  # normalise to 1
env_dB  = 20.0 * np.log10(env_n + 1e-6)                 # -120..0 dB
print(f"envelope range: {env_n.min():.2e} .. {env_n.max():.2e}  "
      f"({env_dB.min():.1f} dB .. {env_dB.max():.1f} dB)")


# ---------------------------------------------------------------------------
# Helper: apply gain (dB) then clip to [-DR, 0], normalise to [0,1]
# ---------------------------------------------------------------------------
def compress(env_dB, DR, gain=0.0):
    img = env_dB + gain
    img = np.clip(img, -DR, 0.0)
    return (img + DR) / DR


# ===========================================================================
# 1. LINEAR vs LOG display of the same envelope
# ===========================================================================
fig, ax = plt.subplots(1, 3, figsize=(15, 6))

# (a) linear display, full range
ax[0].imshow(env_n, aspect='auto', cmap='gray', extent=extent, vmin=0, vmax=1)
ax[0].set_title('Linear, full range (0..max)\n→ only the brightest 1% shows')

# (b) linear display, aggressive gain (multiply)
ax[1].imshow(np.clip(env_n * 200, 0, 1), aspect='auto', cmap='gray',
             extent=extent, vmin=0, vmax=1)
ax[1].set_title('Linear × 200 gain\n→ bright pixels saturate, faint stay black')

# (c) log-compressed at 50 dB
ax[2].imshow(compress(env_dB, DR=50), aspect='auto', cmap='gray',
             extent=extent, vmin=0, vmax=1)
ax[2].set_title('20·log10 compression, 50 dB DR\n→ every echo visible')

for a in ax:
    a.set_xlabel('x [mm]'); a.set_ylabel('depth [mm]')

plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, 'dp_linear_vs_log.png'), dpi=140)
plt.close(fig)


# ===========================================================================
# 2. DYNAMIC RANGE GRID
# ===========================================================================
DRs = [15, 30, 45, 60, 80, 100]
fig, axes = plt.subplots(2, 3, figsize=(15, 12))
for ax, DR in zip(axes.ravel(), DRs):
    ax.imshow(compress(env_dB, DR=DR), aspect='auto', cmap='gray',
              extent=extent, vmin=0, vmax=1)
    ax.set_title(f'DR = {DR} dB', fontsize=11)
    ax.set_xlabel('x [mm]'); ax.set_ylabel('depth [mm]')

fig.suptitle('Effect of dynamic range (gain = 0 dB)\n'
             'small DR: high contrast, weak echoes clipped to black • '
             'large DR: all echoes visible, background fills with noise/speckle',
             fontsize=12)
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, 'dp_dynamic_range_grid.png'), dpi=140)
plt.close(fig)


# ===========================================================================
# 3. GAIN (display offset) GRID, at a fixed DR
# ===========================================================================
DR_fixed = 50
gains = [-30, -15, 0, +15, +30, +45]
fig, axes = plt.subplots(2, 3, figsize=(15, 12))
for ax, g in zip(axes.ravel(), gains):
    ax.imshow(compress(env_dB, DR=DR_fixed, gain=g),
              aspect='auto', cmap='gray',
              extent=extent, vmin=0, vmax=1)
    ax.set_title(f'gain = {g:+d} dB', fontsize=11)
    ax.set_xlabel('x [mm]'); ax.set_ylabel('depth [mm]')

fig.suptitle(f'Effect of display gain (DR = {DR_fixed} dB)\n'
             'negative gain darkens & extinguishes weak echoes • '
             'positive gain brightens until strong echoes saturate to white',
             fontsize=12)
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, 'dp_gain_grid.png'), dpi=140)
plt.close(fig)


# ===========================================================================
# 4. HISTOGRAMS: linear amplitude vs dB
# ===========================================================================
fig, ax = plt.subplots(1, 2, figsize=(13, 5))
ax[0].hist(env_n.ravel(), bins=120, color='steelblue')
ax[0].set_yscale('log')
ax[0].set_xlabel('normalised amplitude'); ax[0].set_ylabel('pixels (log scale)')
ax[0].set_title('Linear envelope histogram — 99% of pixels sit near 0')

ax[1].hist(env_dB.ravel(), bins=120, color='crimson')
ax[1].set_xlabel('amplitude [dB]'); ax[1].set_ylabel('pixels')
ax[1].set_title('After 20·log10 — pixels spread evenly over ~90 dB')
ax[1].axvspan(-DR_fixed, 0, color='gold', alpha=0.15,
              label=f'{DR_fixed} dB display window')
ax[1].legend()
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, 'dp_histograms.png'), dpi=140)
plt.close(fig)


# ===========================================================================
# 5. ANIMATIONS: sweep DR and gain
# ===========================================================================
def make_sweep(values, gain_or_dr, filename, title_fmt):
    fig, ax = plt.subplots(figsize=(6, 8))
    def render(i):
        v = values[i]
        if gain_or_dr == 'DR':
            img = compress(env_dB, DR=v, gain=0)
        else:
            img = compress(env_dB, DR=DR_fixed, gain=v)
        ax.clear()
        ax.imshow(img, aspect='auto', cmap='gray',
                  extent=extent, vmin=0, vmax=1)
        ax.set_xlabel('x [mm]'); ax.set_ylabel('depth [mm]')
        ax.set_title(title_fmt.format(v))
    anim = FuncAnimation(fig, render, frames=len(values), interval=100)
    anim.save(os.path.join(FIG_DIR, filename),
              writer=PillowWriter(fps=10))
    plt.close(fig)

dr_vals   = np.round(np.linspace(10, 100, 30)).astype(int)
gain_vals = np.round(np.linspace(-40, 50, 30)).astype(int)

make_sweep(dr_vals,   'DR',   'dp_dr_sweep.gif',
           'DR = {:d} dB   (gain = 0)')
make_sweep(gain_vals, 'gain', 'dp_gain_sweep.gif',
           f'DR = {DR_fixed} dB   gain = ' + '{:+d} dB')

print('all figures written to', FIG_DIR)
