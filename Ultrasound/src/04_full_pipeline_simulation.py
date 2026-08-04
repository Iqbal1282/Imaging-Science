"""
Ultrasound Image Formation - End-to-End Simulation
===================================================

A minimal but physically-motivated pipeline that shows every stage of
B-mode ultrasound image formation for a linear-array transducer:

    (1) Phantom + transducer geometry
    (2) Forward model: transmit + receive time-of-flight (TOF) for each
        scatterer, per element, producing raw RF channel data
    (3) Delay-and-sum receive beamforming -> RF scan lines
    (4) Envelope detection (Hilbert) -> log compression -> B-mode image

Every stage is plotted and each figure is saved as a PNG so you can see
what the signal looks like at that step.

Author: educational demo, single-file, dependencies = numpy, scipy, matplotlib
"""

import os
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import hilbert

# ---------------------------------------------------------------------------
# 0. Output folder
# ---------------------------------------------------------------------------
OUT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIG_DIR = os.path.join(OUT_DIR, "figures")
os.makedirs(FIG_DIR, exist_ok=True)


# ---------------------------------------------------------------------------
# 1. Acquisition parameters (typical abdominal probe numbers)
# ---------------------------------------------------------------------------
c          = 1540.0            # speed of sound in tissue [m/s]
f0         = 3.5e6             # transmit center frequency [Hz]
fs         = 40e6              # RF sampling frequency [Hz]  (>> 2*f0)
bw_frac    = 0.6               # fractional bandwidth of pulse (-6 dB)
pulse_cyc  = 2.5               # number of cycles in the transmit pulse

# Linear array geometry
n_elem     = 96                # number of elements
pitch      = 0.30e-3           # element pitch [m]  (~lambda/2 at 3.5 MHz)
elem_x     = (np.arange(n_elem) - (n_elem - 1) / 2) * pitch   # x coord [m]
elem_z     = np.zeros(n_elem)                                  # array on z=0

# Imaging depth window
depth_min  = 5e-3
depth_max  = 60e-3
t_max      = 2 * depth_max / c                # round trip
n_samples  = int(np.ceil(t_max * fs))
t          = np.arange(n_samples) / fs        # RF time vector

# Scan lines (one per element for a walking-aperture linear scan)
n_lines    = n_elem
line_x     = elem_x.copy()                    # x position of each scan line

# Receive sub-aperture
aper_size  = 32                               # elements used per line
f_number   = 1.5                              # dynamic aperture F-number

wavelength = c / f0
print(f"lambda = {wavelength*1e3:.3f} mm | pitch = {pitch*1e3:.3f} mm "
      f"| samples/line = {n_samples}")


# ---------------------------------------------------------------------------
# 2. Phantom: point scatterers + a cyst
# ---------------------------------------------------------------------------
rng = np.random.default_rng(0)

# 2a. Point targets on axis and off axis (for resolution / PSF)
point_targets = np.array([
    [ 0.000e-3, 12e-3, 1.0],
    [ 0.000e-3, 22e-3, 1.0],
    [ 0.000e-3, 32e-3, 1.0],
    [ 0.000e-3, 42e-3, 1.0],
    [-8.000e-3, 32e-3, 1.0],
    [ 8.000e-3, 32e-3, 1.0],
])

# 2b. Diffuse background scatterers (speckle) + anechoic cyst
n_diffuse = 6000
bg_x = rng.uniform(elem_x.min(), elem_x.max(), n_diffuse)
bg_z = rng.uniform(depth_min, depth_max, n_diffuse)
bg_a = rng.normal(0.0, 0.25, n_diffuse)          # random reflectivity

# knock out a cyst
cyst_c = np.array([-4e-3, 48e-3])
cyst_r = 5e-3
in_cyst = ((bg_x - cyst_c[0])**2 + (bg_z - cyst_c[1])**2) < cyst_r**2
bg_a[in_cyst] = 0.0

# hyperechoic lesion on the right
lesion_c = np.array([6e-3, 48e-3])
lesion_r = 4e-3
in_lesion = ((bg_x - lesion_c[0])**2 + (bg_z - lesion_c[1])**2) < lesion_r**2
bg_a[in_lesion] = rng.normal(1.2, 0.2, in_lesion.sum())

scat_x = np.concatenate([point_targets[:, 0], bg_x])
scat_z = np.concatenate([point_targets[:, 1], bg_z])
scat_a = np.concatenate([point_targets[:, 2], bg_a])

print(f"phantom scatterers: {scat_x.size}  "
      f"(points={point_targets.shape[0]}, diffuse={n_diffuse})")


# ---------------------------------------------------------------------------
# 3. Transmit pulse (Gaussian-modulated cosine)
# ---------------------------------------------------------------------------
tp_len = int(np.ceil(pulse_cyc / f0 * fs))
tp     = (np.arange(tp_len) - tp_len / 2) / fs
sigma_t = (pulse_cyc / f0) / (2 * np.sqrt(2 * np.log(2)))  # ~pulse width
pulse   = np.exp(-tp**2 / (2 * sigma_t**2)) * np.cos(2 * np.pi * f0 * tp)
pulse  /= np.max(np.abs(pulse))


# ---------------------------------------------------------------------------
# 4. Plot the setup: phantom + array + pulse
# ---------------------------------------------------------------------------
fig, ax = plt.subplots(1, 2, figsize=(13, 5))

ax[0].scatter(bg_x*1e3, bg_z*1e3, s=1, c='0.7', label='diffuse')
ax[0].scatter(point_targets[:, 0]*1e3, point_targets[:, 1]*1e3,
              s=40, c='crimson', marker='x', label='point targets')
theta = np.linspace(0, 2*np.pi, 200)
ax[0].plot((cyst_c[0]+cyst_r*np.cos(theta))*1e3,
           (cyst_c[1]+cyst_r*np.sin(theta))*1e3, 'b--', lw=1, label='cyst')
ax[0].plot((lesion_c[0]+lesion_r*np.cos(theta))*1e3,
           (lesion_c[1]+lesion_r*np.sin(theta))*1e3, 'g--', lw=1,
           label='hyperechoic')
ax[0].scatter(elem_x*1e3, elem_z*1e3, s=8, c='k', label='array')
ax[0].invert_yaxis()
ax[0].set_xlabel('x [mm]'); ax[0].set_ylabel('depth z [mm]')
ax[0].set_title('Step 1 — phantom + transducer')
ax[0].set_aspect('equal'); ax[0].legend(loc='lower right', fontsize=8)

ax[1].plot(tp*1e6, pulse, 'k')
ax[1].set_xlabel('time [µs]'); ax[1].set_ylabel('amplitude')
ax[1].set_title(f'Step 1 — transmit pulse ({f0/1e6:.1f} MHz, '
                f'{pulse_cyc:.1f} cycles)')
ax[1].grid(alpha=0.3)

plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "01_phantom_and_pulse.png"), dpi=140)
plt.close(fig)


# ---------------------------------------------------------------------------
# 5. FORWARD MODEL
# ---------------------------------------------------------------------------
# For every scan line we transmit a focused beam whose origin is the scan
# line lateral position (line_x[k]) and then record on all elements of a
# receive sub-aperture centred on that position.
#
# The signal on element (rx) coming from scatterer p is
#
#     s_rx(t) = a_p * pulse( t - (tau_tx_p + tau_rx_p) )
#
# where
#     tau_tx_p = |r_p - tx_center| / c        (plane / focused wave TX)
#     tau_rx_p = |r_p - r_rx|      / c        (spherical wave back to rx)
#
# We simulate a "walking aperture" linear scan: one line per element.
# For the TX we use a virtual point source that is just the scan-line x
# on the array face (unfocused / synthetic transmit) so the physics is
# transparent — you can swap it for a focused delay law easily.
# ---------------------------------------------------------------------------
print("simulating RF channel data ...")

# Pre-compute a Hann apodisation on receive
apod = np.hanning(aper_size)

# Storage for post-beamform RF lines
rf_lines = np.zeros((n_samples, n_lines), dtype=np.float32)

# Also keep the raw channel data of ONE line for visualization
demo_line = n_lines // 2
demo_channels = None

# Precompute scatterer arrays
sx = scat_x.astype(np.float64)
sz = scat_z.astype(np.float64)
sa = scat_a.astype(np.float64)

pulse_len = pulse.size
half_pulse = pulse_len // 2

for k in range(n_lines):
    # --- pick the receive sub-aperture around this line -----------------
    c_elem = k
    e0 = max(0, c_elem - aper_size // 2)
    e1 = min(n_elem, e0 + aper_size)
    e0 = e1 - aper_size                      # keep constant size
    elems = np.arange(e0, e1)
    ex = elem_x[elems]

    # apodisation windowed to the actual aperture
    a_win = apod[: elems.size]

    # --- TX: unfocused, virtual source at (line_x[k], 0) ----------------
    tx_x = line_x[k]
    tau_tx = np.sqrt((sx - tx_x)**2 + sz**2) / c           # (Ns,)

    # --- RX: distance from every scatterer to every element -------------
    # shape (Ne, Ns)
    dx = sx[None, :] - ex[:, None]
    dz = sz[None, :]
    tau_rx = np.sqrt(dx**2 + dz**2) / c

    # total round-trip time per (element, scatterer)
    tau = tau_tx[None, :] + tau_rx                          # (Ne, Ns)

    # F-number based dynamic aperture: turn off elements outside cone
    # angle theta = atan(|dx|/dz) < atan(1/(2*Fnum))
    max_ratio = 1.0 / (2.0 * f_number)
    mask = np.abs(dx) <= max_ratio * dz
    amp  = sa[None, :] * mask * a_win[:, None]              # (Ne, Ns)

    # --- rasterise pulses into channel data -----------------------------
    channels = np.zeros((elems.size, n_samples), dtype=np.float32)

    # sample index of each hit
    idx = np.round(tau * fs).astype(np.int64)               # (Ne, Ns)
    valid = (idx >= 0) & (idx < n_samples) & (amp != 0.0)

    ne_idx, ns_idx = np.where(valid)
    center_samples = idx[ne_idx, ns_idx]
    amps = amp[ne_idx, ns_idx]

    # add pulse waveform (vectorised over samples of the pulse)
    offsets = np.arange(pulse_len) - half_pulse
    for j, off in enumerate(offsets):
        target = center_samples + off
        ok = (target >= 0) & (target < n_samples)
        if not np.any(ok):
            continue
        np.add.at(channels,
                  (ne_idx[ok], target[ok]),
                  amps[ok] * pulse[j])

    # keep the middle-line channel data for visualization
    if k == demo_line:
        demo_channels = channels.copy()
        demo_elems    = elems.copy()

    # --- DELAY-AND-SUM receive beamforming ------------------------------
    # For every output depth z we ask: what time did each rx element see
    # the echo from a point at (line_x[k], z)?  Then sample & sum.
    z_axis = c * t / 2.0                                    # depth per t
    # tx tof to focus point (same virtual source model)
    tof_tx = np.sqrt((line_x[k] - tx_x)**2 + z_axis**2) / c   # = z/c here
    # rx tof from focus to each element
    dx_e = line_x[k] - ex                                   # (Ne,)
    tof_rx = np.sqrt(dx_e[:, None]**2 + z_axis[None, :]**2) / c  # (Ne, Nt)
    tof = tof_tx[None, :] + tof_rx

    samp = np.round(tof * fs).astype(np.int64)
    samp = np.clip(samp, 0, n_samples - 1)

    # dynamic aperture in receive: element only contributes when inside cone
    dyn_mask = np.abs(dx_e[:, None]) <= max_ratio * z_axis[None, :]

    # gather and sum
    gathered = np.take_along_axis(channels, samp, axis=1)
    gathered *= dyn_mask
    gathered *= a_win[:, None]                              # apodisation
    rf_lines[:, k] = gathered.sum(axis=0)

    if (k + 1) % 16 == 0:
        print(f"  line {k+1:3d}/{n_lines}")

print("channel simulation done.")


# ---------------------------------------------------------------------------
# 6. Plot the middle-line raw channel data (sinogram-like view)
# ---------------------------------------------------------------------------
fig, ax = plt.subplots(1, 2, figsize=(13, 5))

extent = [0, aper_size, t[-1]*1e6, 0]
ax[0].imshow(demo_channels.T, aspect='auto', cmap='RdBu_r',
             extent=extent, vmin=-0.5, vmax=0.5)
ax[0].set_xlabel('rx element index (in sub-aperture)')
ax[0].set_ylabel('fast time [µs]')
ax[0].set_title(f'Step 2 — raw RF channel data (line {demo_line})')

# a single element's trace for the same line
mid = aper_size // 2
ax[1].plot(t*1e6, demo_channels[mid], 'k', lw=0.6)
ax[1].set_xlabel('fast time [µs]'); ax[1].set_ylabel('amplitude')
ax[1].set_title(f'Step 2 — single element RF trace (elem {mid})')
ax[1].grid(alpha=0.3)

plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "02_channel_data.png"), dpi=140)
plt.close(fig)


# ---------------------------------------------------------------------------
# 7. B-MODE FORMATION: envelope + log compression
# ---------------------------------------------------------------------------
# Time gain compensation (TGC) — undo geometric attenuation ~ 1/z
z_axis = c * t / 2.0
tgc = np.clip(1.0 + z_axis / 15e-3, 1.0, 5.0)             # gentle linear ramp
rf_tgc = rf_lines * tgc[:, None]

# Envelope detection: |Hilbert(rf)|
envelope = np.abs(hilbert(rf_tgc, axis=0))

# Normalise then log-compress with a dynamic range
env_n = envelope / (envelope.max() + 1e-12)
DR_dB = 45.0
log_img = 20.0 * np.log10(env_n + 1e-6)
log_img = np.clip(log_img, -DR_dB, 0.0)
bmode = (log_img + DR_dB) / DR_dB                          # 0..1


# ---------------------------------------------------------------------------
# 8. Plot: beamformed RF, envelope, B-mode
# ---------------------------------------------------------------------------
extent_img = [line_x.min()*1e3, line_x.max()*1e3,
              z_axis.max()*1e3, z_axis.min()*1e3]

fig, ax = plt.subplots(1, 3, figsize=(16, 6))

ax[0].imshow(rf_lines, aspect='auto', cmap='RdBu_r',
             extent=extent_img, vmin=-np.max(np.abs(rf_lines))*0.5,
             vmax=np.max(np.abs(rf_lines))*0.5)
ax[0].set_xlabel('x [mm]'); ax[0].set_ylabel('depth [mm]')
ax[0].set_title('Step 3 — beamformed RF (per scan line)')

ax[1].imshow(envelope, aspect='auto', cmap='magma',
             extent=extent_img,
             vmin=0, vmax=envelope.max()*0.4)
ax[1].set_xlabel('x [mm]'); ax[1].set_ylabel('depth [mm]')
ax[1].set_title('Step 4 — envelope |Hilbert(RF)|')

ax[2].imshow(bmode, aspect='auto', cmap='gray',
             extent=extent_img, vmin=0, vmax=1)
ax[2].set_xlabel('x [mm]'); ax[2].set_ylabel('depth [mm]')
ax[2].set_title(f'Step 5 — B-mode ({DR_dB:.0f} dB dynamic range)')

plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "03_beamformed_envelope_bmode.png"), dpi=140)
plt.close(fig)


# ---------------------------------------------------------------------------
# 9. Standalone B-mode figure (the "final image")
# ---------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(6.5, 8))
ax.imshow(bmode, aspect='equal', cmap='gray',
          extent=extent_img, vmin=0, vmax=1)
ax.set_xlabel('lateral x [mm]')
ax.set_ylabel('depth z [mm]')
ax.set_title('Simulated B-mode image')
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "04_bmode_final.png"), dpi=160)
plt.close(fig)


# ---------------------------------------------------------------------------
# 10. Save arrays so the user can poke at them later
# ---------------------------------------------------------------------------
np.savez(os.path.join(OUT_DIR, "ultrasound_arrays.npz"),
         rf_lines=rf_lines, envelope=envelope, bmode=bmode,
         t=t, line_x=line_x, z_axis=z_axis,
         scat_x=scat_x, scat_z=scat_z, scat_a=scat_a,
         pulse=pulse, fs=fs, f0=f0, c=c)

print("\nAll done. Figures in:", FIG_DIR)
print("Arrays saved to:      ultrasound_arrays.npz")
