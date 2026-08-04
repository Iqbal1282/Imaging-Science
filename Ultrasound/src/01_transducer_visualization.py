"""
Ultrasound TX / RX visualization
--------------------------------

Shows the physics of a single transmit-receive event on a linear array:

  1. Every element fires a short pulse -> a spherical wavelet.
  2. Wavelets sum into an outgoing wavefront that propagates into tissue.
  3. The wavefront hits a point scatterer -> the scatterer re-radiates
     as a secondary spherical wave (Huygens' principle).
  4. The echo reaches each element at a different time -> hyperbolic
     arrival curve in the (element, time) diagram.
  5. Delay-and-sum: shift each element's trace back by its expected
     travel time and add them; the target lights up.

Outputs:
    figures/tx_rx_snapshots.png   -- 6 time snapshots
    figures/tx_rx_animation.gif   -- ~4 second animation
    figures/tx_rx_arrivals.png    -- element vs time arrival diagram

Dependencies: numpy, matplotlib
"""

import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import patches
from matplotlib.animation import FuncAnimation, PillowWriter

OUT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIG_DIR = os.path.join(OUT_DIR, "figures")
os.makedirs(FIG_DIR, exist_ok=True)

# ---------------------------------------------------------------------------
# Physical setup (mm units for display; SI internally)
# ---------------------------------------------------------------------------
c        = 1540.0            # m/s
f0       = 3.5e6             # Hz
n_elem   = 24
pitch    = 0.6e-3            # m (a bit wider than reality so we can see them)
elem_x   = (np.arange(n_elem) - (n_elem - 1) / 2) * pitch
elem_z   = np.zeros(n_elem)

# Point scatterer we are trying to image
target = np.array([2e-3, 25e-3])   # (x, z)

# Field of view for the movie
xmin, xmax = -12e-3, 12e-3
zmin, zmax =  -2e-3, 40e-3

# Round trip time to target
tof_go   = np.hypot(target[0] - 0.0, target[1]) / c      # focus point at x=0
tof_back = np.hypot(elem_x - target[0], target[1]) / c
tof_total = tof_go + tof_back                             # per element


# ---------------------------------------------------------------------------
# Helper: draw the array
# ---------------------------------------------------------------------------
def draw_array(ax):
    for x in elem_x:
        rect = patches.Rectangle((x*1e3 - 0.25, -1.5), 0.5, 1.5,
                                 facecolor='0.15', edgecolor='k', lw=0.4)
        ax.add_patch(rect)
    ax.plot([elem_x[0]*1e3-1, elem_x[-1]*1e3+1], [-1.5, -1.5], 'k', lw=1)


def draw_target(ax):
    ax.plot(target[0]*1e3, target[1]*1e3, marker='x',
            color='crimson', ms=10, mew=2, label='scatterer')


# ---------------------------------------------------------------------------
# Wavefront rendering
# ---------------------------------------------------------------------------
def draw_tx_wavelets(ax, t, alpha=0.9):
    """Each element emits a spherical wavelet of radius c*t.
    Envelope of these wavelets is the outgoing plane / focused wavefront."""
    r = c * t
    if r <= 0:
        return
    theta = np.linspace(0, np.pi, 60)
    for x in elem_x:
        xs = x*1e3 + r*1e3 * np.cos(theta)
        zs = 0    + r*1e3 * np.sin(theta)
        ax.plot(xs, zs, color='steelblue', lw=0.4, alpha=alpha*0.5)
    # And the envelope (a flat wavefront) — where all wavelets touch
    ax.plot([elem_x[0]*1e3, elem_x[-1]*1e3], [r*1e3, r*1e3],
            color='steelblue', lw=2, alpha=alpha, label='TX wavefront')


def draw_echo(ax, t, t_hit, alpha=0.9):
    """After the wave hits the scatterer at t=t_hit, the scatterer
    re-emits as a spherical wave of radius c*(t - t_hit)."""
    if t < t_hit:
        return
    r = c * (t - t_hit)
    theta = np.linspace(0, 2*np.pi, 200)
    xs = target[0]*1e3 + r*1e3 * np.cos(theta)
    zs = target[1]*1e3 + r*1e3 * np.sin(theta)
    # only draw the upper half (echo going back toward array)
    mask = zs <= target[1]*1e3 + 0.1
    ax.plot(xs[mask], zs[mask], color='crimson', lw=2, alpha=alpha,
            label='RX echo')


def style(ax, title):
    ax.set_xlim(xmin*1e3, xmax*1e3)
    ax.set_ylim(zmax*1e3, zmin*1e3)                  # depth downwards
    ax.set_aspect('equal')
    ax.set_xlabel('x [mm]'); ax.set_ylabel('depth z [mm]')
    ax.set_title(title, fontsize=10)
    ax.grid(alpha=0.2)


# ---------------------------------------------------------------------------
# STATIC: 6 snapshots
# ---------------------------------------------------------------------------
t_hit = tof_go                       # when wave reaches target
t_end = tof_total.max() * 1.05
times = np.linspace(t_end * 0.15, t_end, 6)

fig, axes = plt.subplots(2, 3, figsize=(15, 9))
for ax, tt in zip(axes.ravel(), times):
    draw_array(ax)
    draw_target(ax)
    draw_tx_wavelets(ax, tt)
    draw_echo(ax, tt, t_hit)
    # mark receive elements that have "heard" the echo already
    heard = tof_total <= tt
    ax.scatter(elem_x[heard]*1e3, np.full(heard.sum(), -1.5),
               s=40, marker='v', c='crimson', zorder=5)
    style(ax, f't = {tt*1e6:5.1f} µs')

# single shared legend
h_ax = axes[0, 0]
h_ax.legend(loc='lower right', fontsize=8)
fig.suptitle('Transmit → propagate → scatter → receive '
             '(red ▼ = element has recorded the echo)', fontsize=13)
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, 'tx_rx_snapshots.png'), dpi=140)
plt.close(fig)


# ---------------------------------------------------------------------------
# ANIMATION
# ---------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(8, 7))
n_frames = 90

def render(i):
    ax.clear()
    tt = t_end * (i + 1) / n_frames
    draw_array(ax)
    draw_target(ax)
    draw_tx_wavelets(ax, tt)
    draw_echo(ax, tt, t_hit)
    heard = tof_total <= tt
    ax.scatter(elem_x[heard]*1e3, np.full(heard.sum(), -1.5),
               s=40, marker='v', c='crimson', zorder=5)
    style(ax, f't = {tt*1e6:5.2f} µs   |   '
              f'elements w/ echo: {heard.sum()}/{n_elem}')

anim = FuncAnimation(fig, render, frames=n_frames, interval=45)
gif_path = os.path.join(FIG_DIR, 'tx_rx_animation.gif')
anim.save(gif_path, writer=PillowWriter(fps=20))
plt.close(fig)
print('animation written:', gif_path)


# ---------------------------------------------------------------------------
# ARRIVAL DIAGRAM: element index vs time
# ---------------------------------------------------------------------------
# Simulate a short RF trace on every element: the pulse arrives at tof_total.
fs = 40e6
n_samp = int(t_end * fs) + 200
t_axis = np.arange(n_samp) / fs

# Gaussian-modulated cosine
tp_len = int(3.0 / f0 * fs)
tp = (np.arange(tp_len) - tp_len/2) / fs
sigma = 1.0 / (2 * np.pi * f0 * 0.5)
pulse = np.exp(-tp**2 / (2*sigma**2)) * np.cos(2*np.pi*f0*tp)
pulse /= np.max(np.abs(pulse))

channels = np.zeros((n_elem, n_samp))
for k, tt in enumerate(tof_total):
    c0 = int(round(tt * fs))
    a  = c0 - tp_len//2
    b  = a + tp_len
    if a < 0 or b > n_samp:
        continue
    channels[k, a:b] += pulse

# Beamformed: shift each channel back by tof_total and sum
bf = np.zeros(n_samp)
for k, tt in enumerate(tof_total):
    shift = int(round(tt * fs)) - int(round(tof_total.min() * fs))
    trace = np.roll(channels[k], -shift)
    trace[-shift:] = 0
    bf += trace

fig, ax = plt.subplots(1, 2, figsize=(14, 5.5))

# left: element vs time image (hyperbolic arrival)
extent = [0, n_elem, t_axis[-1]*1e6, 0]
ax[0].imshow(channels.T, aspect='auto', cmap='RdBu_r',
             extent=extent, vmin=-1, vmax=1)
# overlay the theoretical arrival curve
ax[0].plot(np.arange(n_elem)+0.5, tof_total*1e6, 'yellow', lw=1.2,
           label='predicted arrival τ(e)')
ax[0].set_xlabel('element index')
ax[0].set_ylabel('time [µs]')
ax[0].set_title('RX channel data: hyperbolic arrival across elements')
ax[0].legend(loc='upper right', fontsize=9)

# right: after delay-and-sum, the pulse aligns and adds coherently
ax[1].plot(t_axis*1e6, bf, 'k', lw=0.9)
ax[1].axvline(tof_total.min()*1e6, color='crimson', ls='--', lw=1,
              label=f'target at {tof_total.min()*1e6:.1f} µs')
ax[1].set_xlabel('time [µs]'); ax[1].set_ylabel('amplitude')
ax[1].set_title('After delay-and-sum: echo arrivals stack into one pulse')
ax[1].grid(alpha=0.3); ax[1].legend()

plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, 'tx_rx_arrivals.png'), dpi=140)
plt.close(fig)

print('done. See figures/tx_rx_snapshots.png, tx_rx_animation.gif, '
      'tx_rx_arrivals.png')
