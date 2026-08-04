"""
Delay-and-Sum beamforming, visualized
-------------------------------------

Given raw RF channel data s_e(t), the DAS beamformer for a scan line
at lateral position x0 evaluates every output depth z by

    y(z) = sum_e  w_e * s_e( tau_e(z) )

where the per-element round-trip time to the focus point (x0, z) is

    tau_e(z) = ( |focus - tx_center| + |focus - r_e| ) / c
             =   z / c              +   sqrt((x0-x_e)^2 + z^2) / c

Two animations:

  figures/das_depth_sweep.gif
      3 panels:
        (left)   raw RF image with the current tau_e(z) curve overlaid
                 and colored dots showing the sample of each element
                 the beamformer is picking right now.
        (middle) the *shifted* traces for the current focus: after we
                 subtract tau_e(z) from each element, the target's
                 hyperbola flattens to a straight line and the samples
                 line up.  Apodization is drawn as a bar chart.
        (right)  the output beamformed RF line being drawn top->bottom
                 as z sweeps.

  figures/das_align_and_sum.gif
      For ONE focus (right on a scatterer), animates the alignment:
      the raw hyperbola slowly flattens to a horizontal line, and the
      per-element traces slide until they stack coherently.
"""

import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import gridspec
from matplotlib.animation import FuncAnimation, PillowWriter

OUT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIG_DIR = os.path.join(OUT_DIR, 'figures')
os.makedirs(FIG_DIR, exist_ok=True)


# ---------------------------------------------------------------------------
# Setup — reuse the 4-scatterer scene from the previous script so the
# viewer can follow the story from one animation to the next.
# ---------------------------------------------------------------------------
c, f0, fs = 1540.0, 3.5e6, 40e6
n_elem, pitch = 32, 0.5e-3
elem_x = (np.arange(n_elem) - (n_elem - 1) / 2) * pitch
scat = np.array([
    [-4e-3, 10e-3, 1.0],
    [ 3e-3, 17e-3, 1.0],
    [-2e-3, 25e-3, 1.0],
    [ 5e-3, 33e-3, 1.0],
])
tx_x = 0.0
scan_x = 0.0                                   # focus laterally at x=0

zmax   = 42e-3
t_max  = 2 * zmax / c
n_samp = int(np.ceil(t_max * fs))
t_axis = np.arange(n_samp) / fs

# Pulse
pulse_cyc = 2.0
tp_len = int(np.ceil(pulse_cyc / f0 * fs))
tp     = (np.arange(tp_len) - tp_len/2) / fs
sigma  = (pulse_cyc / f0) / (2 * np.sqrt(2 * np.log(2)))
pulse  = np.exp(-tp**2/(2*sigma**2)) * np.cos(2*np.pi*f0*tp)
pulse /= np.max(np.abs(pulse))

# Build channel data
channels = np.zeros((n_elem, n_samp), dtype=np.float32)
tof_go   = np.hypot(scat[:, 0] - tx_x, scat[:, 1]) / c
tof_back = np.hypot(scat[:, 0][None, :] - elem_x[:, None],
                    scat[:, 1][None, :]) / c
tof_scat = tof_go[None, :] + tof_back
for e in range(n_elem):
    for s in range(scat.shape[0]):
        c0 = int(round(tof_scat[e, s] * fs))
        a  = c0 - tp_len//2
        b  = a + tp_len
        if 0 <= a and b <= n_samp:
            channels[e, a:b] += scat[s, 2] * pulse


# ---------------------------------------------------------------------------
# DAS beamforming per depth
# ---------------------------------------------------------------------------
z_axis = c * t_axis / 2.0                       # depth grid
def tau_of_z(z):
    """per-element round trip time to focus (scan_x, z)."""
    tof_tx = np.hypot(scan_x - tx_x, z) / c
    tof_rx = np.hypot(scan_x - elem_x, z) / c
    return tof_tx + tof_rx                      # (n_elem,)

apod = np.hanning(n_elem)                       # simple Hann apodization

def gather_and_sum(z):
    """Return (samples per element, apodized samples, sum)."""
    tau = tau_of_z(z)
    idx = np.clip(np.round(tau * fs).astype(np.int64), 0, n_samp - 1)
    samp = channels[np.arange(n_elem), idx]
    return tau, samp, apod * samp, np.sum(apod * samp)

# Pre-compute the full beamformed line
bf_line = np.zeros(n_samp)
for k, z in enumerate(z_axis):
    _, _, _, bf_line[k] = gather_and_sum(z)


# ===========================================================================
# ANIMATION 1: depth sweep
# ===========================================================================
fig = plt.figure(figsize=(16, 6.5))
gs  = gridspec.GridSpec(1, 3, width_ratios=[1.15, 1.0, 0.55], wspace=0.28)
ax_rf   = fig.add_subplot(gs[0])
ax_pick = fig.add_subplot(gs[1])
ax_bf   = fig.add_subplot(gs[2])

n_frames = 90
# only sweep from the first echo depth onward
z_start = 6e-3
z_stop  = zmax * 0.95
z_frames = np.linspace(z_start, z_stop, n_frames)

def render(i):
    z = z_frames[i]
    tau, samp, apod_samp, s = gather_and_sum(z)

    # --- left: RF image + current tau curve + picked dots -----------
    ax_rf.clear()
    ax_rf.imshow(channels.T, aspect='auto', cmap='RdBu_r',
                 extent=[0, n_elem, t_axis[-1]*1e6, 0],
                 vmin=-1, vmax=1)
    ax_rf.plot(np.arange(n_elem)+0.5, tau*1e6, color='lime', lw=1.4,
               label=r'$\tau_e(z)$ for current focus')
    ax_rf.scatter(np.arange(n_elem)+0.5, tau*1e6, c=samp, cmap='RdBu_r',
                  vmin=-1, vmax=1, s=25, edgecolors='k', linewidths=0.4,
                  zorder=5)
    ax_rf.set_xlabel('rx element'); ax_rf.set_ylabel('fast time [µs]')
    ax_rf.set_title(f'raw RF channel data | focus at z = {z*1e3:5.1f} mm')
    ax_rf.legend(loc='upper right', fontsize=8)

    # --- middle: gathered samples + apod window ---------------------
    ax_pick.clear()
    ax_pick.bar(np.arange(n_elem), samp, color='steelblue', alpha=0.4,
                label='raw picked sample')
    ax_pick.bar(np.arange(n_elem), apod_samp, color='crimson', alpha=0.8,
                label='× apodization')
    ax_pick.plot(np.arange(n_elem), apod, 'k--', lw=1, alpha=0.5,
                 label='Hann window')
    ax_pick.set_ylim(-1.2, 1.2)
    ax_pick.axhline(0, color='k', lw=0.4)
    ax_pick.set_xlabel('rx element')
    ax_pick.set_title(f'gathered samples → sum = {s:+.2f}')
    ax_pick.legend(loc='upper right', fontsize=8)
    ax_pick.grid(alpha=0.3)

    # --- right: output line being drawn -----------------------------
    ax_bf.clear()
    # only draw what we've computed up to this depth
    mask = z_axis <= z
    ax_bf.plot(bf_line * mask, z_axis*1e3, 'k', lw=1.0)
    ax_bf.axhline(z*1e3, color='lime', lw=1.2)
    ax_bf.set_ylim(zmax*1e3, 0); ax_bf.set_xlim(-8, 8)
    ax_bf.set_ylabel('depth z [mm]'); ax_bf.set_xlabel('BF amplitude')
    ax_bf.set_title('beamformed RF line')
    ax_bf.grid(alpha=0.3)

anim = FuncAnimation(fig, render, frames=n_frames, interval=70)
gif1 = os.path.join(FIG_DIR, 'das_depth_sweep.gif')
anim.save(gif1, writer=PillowWriter(fps=16))
plt.close(fig)
print('wrote', gif1)


# ===========================================================================
# ANIMATION 2: align-and-sum for a single focus
# ---------------------------------------------------------------------------
# Focus on scatterer #3 (closest to x=0 lateral) — flatten its hyperbola
# gradually and show the per-element traces sliding into alignment.
# ===========================================================================
target = scat[2]                                # (-2 mm, 25 mm)
scan_x_a = target[0]
z_focus  = target[1]
# what each element's target tau looks like at that focus
tof_tx_f = np.hypot(scan_x_a - tx_x, z_focus) / c
tof_rx_f = np.hypot(scan_x_a - elem_x, z_focus) / c
tau_full = tof_tx_f + tof_rx_f                  # true delays to be undone
tau_ref  = tau_full.min()                       # reference (min delay)

fig = plt.figure(figsize=(14, 6))
gs  = gridspec.GridSpec(1, 2, width_ratios=[1.1, 1.0], wspace=0.25)
ax_img = fig.add_subplot(gs[0])
ax_sum = fig.add_subplot(gs[1])

n_frames2 = 45
alphas = np.linspace(0.0, 1.0, n_frames2)       # 0 = raw, 1 = fully aligned

def render2(i):
    a = alphas[i]
    # partially delay each channel by a*(tau_full - tau_ref)
    shifts = np.round(a * (tau_full - tau_ref) * fs).astype(int)
    shifted = np.zeros_like(channels)
    for e in range(n_elem):
        sh = shifts[e]
        if sh > 0:
            shifted[e, :n_samp-sh] = channels[e, sh:]
        else:
            shifted[e] = channels[e]

    ax_img.clear()
    ax_img.imshow(shifted.T, aspect='auto', cmap='RdBu_r',
                  extent=[0, n_elem, t_axis[-1]*1e6, 0],
                  vmin=-1, vmax=1)
    ax_img.axhline(tau_ref*1e6, color='lime', lw=1.0, alpha=0.7)
    ax_img.set_xlabel('rx element'); ax_img.set_ylabel('time [µs]')
    ax_img.set_title(f'per-element traces after applying '
                     f'{a*100:3.0f}% of the delay')

    summed = shifted.sum(axis=0)
    ax_sum.clear()
    ax_sum.plot(t_axis*1e6, summed, 'k', lw=0.9)
    ax_sum.axvline(tau_ref*1e6, color='lime', lw=1.0, alpha=0.7,
                   label='target arrival')
    ax_sum.set_xlim(0, t_axis[-1]*1e6)
    ax_sum.set_ylim(-n_elem*0.6, n_elem*0.6)
    ax_sum.set_xlabel('time [µs]'); ax_sum.set_ylabel('sum across elements')
    ax_sum.set_title('coherent sum (peak grows as traces align)')
    ax_sum.legend(loc='upper right', fontsize=9); ax_sum.grid(alpha=0.3)

anim2 = FuncAnimation(fig, render2, frames=n_frames2, interval=110)
gif2 = os.path.join(FIG_DIR, 'das_align_and_sum.gif')
anim2.save(gif2, writer=PillowWriter(fps=12))
plt.close(fig)
print('wrote', gif2)

print('\nAll done.')
