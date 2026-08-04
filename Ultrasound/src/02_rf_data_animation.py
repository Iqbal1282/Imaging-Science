"""
Animated ultrasound: pulse -> echoes -> RF data
------------------------------------------------

Ties the physical wave picture to the raw RF data in one live view.

Panels:
  (left)   physical scene: linear array + tissue + a moving pulse ring
           (with real Gaussian pulse envelope), scatterers, and echo
           rings coming back from each one
  (right)  RF channel data (element vs time) filling in row-by-row
           as echoes hit each element
  (bottom) single-element RF trace being drawn as time advances

Outputs:
  figures/rf_build_animation.gif   -- main animation
  figures/rf_multi_scatterer.png   -- static snapshot at end
  figures/rf_pulse_echo_zoom.gif   -- close-up of a single element's pulse arrivals
"""

import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import patches, gridspec
from matplotlib.animation import FuncAnimation, PillowWriter

OUT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIG_DIR = os.path.join(OUT_DIR, "figures")
os.makedirs(FIG_DIR, exist_ok=True)

# ---------------------------------------------------------------------------
# Physical parameters
# ---------------------------------------------------------------------------
c        = 1540.0            # m/s
f0       = 3.5e6             # Hz
fs       = 40e6              # sample rate
n_elem   = 32
pitch    = 0.5e-3
elem_x   = (np.arange(n_elem) - (n_elem - 1) / 2) * pitch

# 4 point scatterers at various (x,z)
scat = np.array([
    [-4e-3,  10e-3, 1.0],
    [ 3e-3,  17e-3, 1.0],
    [-2e-3,  25e-3, 1.0],
    [ 5e-3,  33e-3, 1.0],
])

# TX from centre of array (virtual point source at x=0, z=0)
tx_x = 0.0

# Field of view
xmin, xmax = -12e-3, 12e-3
zmin, zmax = -2e-3, 42e-3

# Pulse (Gaussian-modulated cosine, ~2 cycles)
pulse_cyc = 2.0
tp_len = int(np.ceil(pulse_cyc / f0 * fs))
tp     = (np.arange(tp_len) - tp_len/2) / fs
sigma  = (pulse_cyc / f0) / (2 * np.sqrt(2 * np.log(2)))
pulse  = np.exp(-tp**2/(2*sigma**2)) * np.cos(2*np.pi*f0*tp)
pulse /= np.max(np.abs(pulse))
pulse_extent = c * (tp_len / fs)     # spatial width of pulse ring

# Time base
t_max = 2 * zmax / c
n_samp = int(np.ceil(t_max * fs))
t_axis = np.arange(n_samp) / fs

# ---------------------------------------------------------------------------
# Pre-compute the FULL RF channel data (so animation is just a reveal)
# ---------------------------------------------------------------------------
channels = np.zeros((n_elem, n_samp), dtype=np.float32)
tof_go   = np.hypot(scat[:, 0] - tx_x, scat[:, 1]) / c            # (Ns,)
tof_back = np.hypot(scat[:, 0][None, :] - elem_x[:, None],
                    scat[:, 1][None, :]) / c                       # (Ne, Ns)
tof      = tof_go[None, :] + tof_back                              # (Ne, Ns)

for e in range(n_elem):
    for s in range(scat.shape[0]):
        c0 = int(round(tof[e, s] * fs))
        a  = c0 - tp_len//2
        b  = a + tp_len
        if a < 0 or b > n_samp:
            continue
        channels[e, a:b] += scat[s, 2] * pulse


# ---------------------------------------------------------------------------
# Drawing helpers
# ---------------------------------------------------------------------------
def draw_array(ax):
    for x in elem_x:
        ax.add_patch(patches.Rectangle((x*1e3 - 0.15, -1.2), 0.3, 1.2,
                                       fc='0.15', ec='k', lw=0.3))

def gauss_env(r_arr, r_center, width):
    """Gaussian ring intensity to draw the pulse as a soft band."""
    return np.exp(-((r_arr - r_center)**2) / (2*(width/3)**2))


# ---------------------------------------------------------------------------
# Animation: 3 panels
# ---------------------------------------------------------------------------
fig = plt.figure(figsize=(15, 8))
gs = gridspec.GridSpec(2, 2, width_ratios=[1.05, 1.4],
                       height_ratios=[3, 1], hspace=0.28, wspace=0.22)
ax_scene = fig.add_subplot(gs[:, 0])
ax_rf    = fig.add_subplot(gs[0, 1])
ax_trace = fig.add_subplot(gs[1, 1])

# Grid for scene rendering (background intensity from pulse rings)
gx, gz = np.meshgrid(np.linspace(xmin, xmax, 320),
                     np.linspace(zmin, zmax, 400))
r_tx = np.hypot(gx - tx_x, gz)             # dist from tx source
r_scat = [np.hypot(gx - s[0], gz - s[1]) for s in scat]

show_elem = n_elem // 2  # trace to plot bottom-right

n_frames = 140

def render(i):
    ax_scene.clear(); ax_rf.clear(); ax_trace.clear()
    tt = t_max * (i + 1) / n_frames

    # --- scene: intensity map for outgoing pulse + all echoes ---------
    field = gauss_env(r_tx, c*tt, pulse_extent)                # outgoing
    for s_idx, s in enumerate(scat):
        t_hit = tof_go[s_idx]
        if tt >= t_hit:
            field = np.maximum(
                field,
                0.9 * gauss_env(r_scat[s_idx],
                                c*(tt - t_hit), pulse_extent))
    ax_scene.imshow(field, extent=[xmin*1e3, xmax*1e3,
                                   zmax*1e3, zmin*1e3],
                    cmap='inferno', vmin=0, vmax=1, aspect='equal')

    draw_array(ax_scene)
    ax_scene.plot(scat[:, 0]*1e3, scat[:, 1]*1e3, 'x',
                  color='cyan', ms=9, mew=2)
    # highlight the "shown" element on the array
    ax_scene.plot(elem_x[show_elem]*1e3, 0, 'v',
                  color='lime', ms=10, mec='k')
    ax_scene.set_xlim(xmin*1e3, xmax*1e3)
    ax_scene.set_ylim(zmax*1e3, zmin*1e3)
    ax_scene.set_xlabel('x [mm]'); ax_scene.set_ylabel('depth z [mm]')
    ax_scene.set_title(f't = {tt*1e6:5.1f} µs   |   '
                       'orange = TX pulse   |   '
                       'echoes emerge from × when pulse arrives')

    # --- RF channel image, only reveal up to sample idx ---------------
    idx_now = int(np.clip(tt * fs, 0, n_samp))
    partial = np.zeros_like(channels)
    partial[:, :idx_now] = channels[:, :idx_now]
    ax_rf.imshow(partial.T, aspect='auto', cmap='RdBu_r',
                 extent=[0, n_elem, t_axis[-1]*1e6, 0],
                 vmin=-1, vmax=1)
    ax_rf.axhline(tt*1e6, color='lime', lw=1.2)
    ax_rf.set_xlabel('rx element index')
    ax_rf.set_ylabel('fast time [µs]')
    ax_rf.set_title('RF channel data (echoes fill in as they arrive)')

    # arrival curve overlay for each scatterer already emitting
    for s_idx in range(scat.shape[0]):
        if tt >= tof_go[s_idx]:
            ax_rf.plot(np.arange(n_elem)+0.5, tof[:, s_idx]*1e6,
                       lw=0.8, color='cyan', alpha=0.7)

    # --- single-element trace filling in -------------------------------
    trace = channels[show_elem].copy()
    trace[idx_now:] = 0
    ax_trace.plot(t_axis*1e6, trace, 'k', lw=0.7)
    ax_trace.axvline(tt*1e6, color='lime', lw=1.2)
    ax_trace.set_xlim(0, t_axis[-1]*1e6)
    ax_trace.set_ylim(-1.2, 1.2)
    ax_trace.set_xlabel('fast time [µs]'); ax_trace.set_ylabel('amp')
    ax_trace.set_title(f'RF trace at element {show_elem} (green ▼ in scene)')
    ax_trace.grid(alpha=0.3)

anim = FuncAnimation(fig, render, frames=n_frames, interval=60)
gif_path = os.path.join(FIG_DIR, 'rf_build_animation.gif')
anim.save(gif_path, writer=PillowWriter(fps=18))
plt.close(fig)
print('wrote', gif_path)

# ---------------------------------------------------------------------------
# Static snapshot at end (frame -1)
# ---------------------------------------------------------------------------
fig = plt.figure(figsize=(15, 7))
gs = gridspec.GridSpec(1, 2, width_ratios=[1, 1.3], wspace=0.25)
ax_l = fig.add_subplot(gs[0])
ax_r = fig.add_subplot(gs[1])

ax_l.plot(scat[:, 0]*1e3, scat[:, 1]*1e3, 'x', color='crimson', ms=12, mew=2,
          label='point scatterers')
draw_array(ax_l)
# draw arrival ray from each scatterer to a couple of elements to show geometry
for e in [0, n_elem//2, n_elem-1]:
    for s in scat:
        ax_l.plot([tx_x*1e3, s[0]*1e3, elem_x[e]*1e3],
                  [0, s[1]*1e3, 0], color='0.6', lw=0.4)
ax_l.set_xlim(xmin*1e3, xmax*1e3); ax_l.set_ylim(zmax*1e3, zmin*1e3)
ax_l.set_aspect('equal')
ax_l.set_xlabel('x [mm]'); ax_l.set_ylabel('depth z [mm]')
ax_l.set_title('4 scatterers + TX→scatterer→RX rays for 3 elements')
ax_l.legend(loc='lower right', fontsize=8)

ax_r.imshow(channels.T, aspect='auto', cmap='RdBu_r',
            extent=[0, n_elem, t_axis[-1]*1e6, 0], vmin=-1, vmax=1)
for s_idx in range(scat.shape[0]):
    ax_r.plot(np.arange(n_elem)+0.5, tof[:, s_idx]*1e6,
              color='yellow', lw=1.0, alpha=0.9)
ax_r.set_xlabel('rx element index'); ax_r.set_ylabel('fast time [µs]')
ax_r.set_title('Full RF channel data — one hyperbola per scatterer')

plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, 'rf_multi_scatterer.png'), dpi=140)
plt.close(fig)


# ---------------------------------------------------------------------------
# Zoom animation: single element trace with pulse arrivals highlighted
# ---------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(11, 4.5))
show_e = n_elem // 2
arrivals = tof[show_e]                          # per scatterer

n_frames2 = 100
def render2(i):
    ax.clear()
    tt = t_max * (i + 1) / n_frames2
    idx_now = int(tt * fs)
    ax.plot(t_axis*1e6, np.where(np.arange(n_samp) <= idx_now,
                                 channels[show_e], 0),
            'k', lw=0.9)
    for s_idx, ta in enumerate(arrivals):
        if tt >= ta:
            ax.axvline(ta*1e6, color='crimson', lw=0.7, ls='--',
                       alpha=0.7)
            ax.text(ta*1e6, 1.1, f'S{s_idx+1}', color='crimson',
                    fontsize=8, ha='center')
    ax.axvline(tt*1e6, color='lime', lw=1.2, label='now')
    ax.set_xlim(0, t_axis[-1]*1e6)
    ax.set_ylim(-1.3, 1.3)
    ax.set_xlabel('fast time [µs]'); ax.set_ylabel('amplitude')
    ax.set_title(f'Element {show_e}: pulse-echoes arriving from each scatterer '
                 f'(t = {tt*1e6:5.1f} µs)')
    ax.legend(loc='upper right', fontsize=8)
    ax.grid(alpha=0.3)

anim2 = FuncAnimation(fig, render2, frames=n_frames2, interval=60)
gif2 = os.path.join(FIG_DIR, 'rf_pulse_echo_zoom.gif')
anim2.save(gif2, writer=PillowWriter(fps=18))
plt.close(fig)
print('wrote', gif2)

print('\nAll done.')
