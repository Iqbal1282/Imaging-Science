# Ultrasound Imaging — from Physics to B-mode

An end-to-end, minimal-but-honest simulation of how a medical ultrasound
scanner turns pressure waves into an image, built as a self-contained
tutorial. Every stage is implemented in plain NumPy and visualized with
static plots and animations so you can *see* what the signal looks like
at each step.

```
Ultrasound/
├── README.md                               ← this file
├── src/
│   ├── 01_transducer_visualization.py      TX/RX geometry, wavefronts, arrivals
│   ├── 02_rf_data_animation.py             pulse propagation → RF data build-up
│   ├── 03_beamforming_animation.py         delay-and-sum, animated
│   ├── 04_full_pipeline_simulation.py      full pipeline → real B-mode image
│   └── 05_display_processing.py            log, dynamic range, gain — knob study
├── figures/                                 all figures written by the scripts
└── ultrasound_arrays.npz                    saved arrays from the full pipeline
```

Dependencies: `numpy`, `scipy`, `matplotlib` (Pillow for GIFs).
Run the scripts in order — each one produces the figures used in the
corresponding chapter below.

---

## 1. Why ultrasound imaging works

Ultrasound imaging is *pulse-echo ranging* done in parallel with an
array of transducers. Three ingredients make it work:

1. **A short high-frequency pressure pulse** propagates into tissue at
   the speed of sound `c ≈ 1540 m/s`. The pulse's center frequency
   `f₀` (typically 2–15 MHz) sets the wavelength `λ = c / f₀` and
   therefore the finest detail you can resolve — millimeters at
   3.5 MHz, tenths of a millimeter at 15 MHz.
2. **Tissue is inhomogeneous**. Wherever the acoustic impedance changes
   — cell membranes, connective tissue, blood-vessel walls, tumors —
   a fraction of the pulse is reflected back as an echo. We model this
   as a cloud of *point scatterers* with random reflectivities.
3. **Time is depth**. If we know the pulse left the array at `t = 0`
   and an echo arrives back at time `t`, the reflector sits at depth
   `z = c · t / 2`. Every microsecond of round-trip time equals
   0.77 mm of depth.

The transducer is a *phased array* of many small piezoelectric
elements. Each element can transmit and receive independently, and by
combining the signals from all elements coherently we can steer and
focus the effective beam electronically, with no moving parts.

---

## 2. The transducer, transmit, and receive

**Script:** `src/01_transducer_visualization.py`

For a *linear array* we tile many small elements along a line at a
uniform *pitch* (typically `λ/2 ≈ 0.2–0.4 mm`). When every element
fires the same short pulse at the same time, each element radiates a
spherical *wavelet* (Huygens' principle) and the wavelets sum along the
front:

- Directly ahead of the array, all wavelets are in phase → a nearly
  flat, plane-wave-like *transmit wavefront* travels downward.
- To the sides, path lengths differ and the wavelets interfere → the
  main beam is narrow, with weaker sidelobes.

When that wavefront reaches a scatterer, the scatterer re-radiates as
a new spherical wave. That echo washes back over the array, and each
element records it at a *different time*: the element directly above
the scatterer hears the echo first, and elements farther to the side
hear it slightly later. Those per-element arrival times form a
**hyperbola** in an (element, time) diagram — the fundamental signature
we exploit for beamforming.

![TX→RX snapshots](figures/tx_rx_snapshots.png)

*Six snapshots of one pulse-echo event.* Thin blue arcs are the
spherical wavelets from each element; their envelope (thick blue) is
the outgoing wavefront. It reaches the red × scatterer, which then
emits an expanding red echo. The red ▼ marks on the array count how
many elements have recorded the echo so far.

For a smooth animation see **`figures/tx_rx_animation.gif`**.

![Arrival diagram](figures/tx_rx_arrivals.png)

*Left:* the RF trace on every element as an image. The bright pulse
sits exactly on the theoretical arrival curve `τ(e) = (r_TX + r_RX)/c`
(yellow). The curve is a hyperbola; its minimum is directly above the
target, and its curvature is inversely proportional to the target's
depth (deeper targets → flatter curves).
*Right:* if we shift each element's trace back by its own `τ(e)` and
sum, the 24 pulses stack coherently into a single tall echo. That is
delay-and-sum beamforming in one picture, and it is the coherent gain
that makes weak echoes visible.

---

## 3. Forward modeling and raw RF data

**Script:** `src/02_rf_data_animation.py`

The transmitted pulse is short in time — a Gaussian envelope
multiplying a cosine at `f₀`, a few cycles wide. Call it `p(t)`. For a
single scatterer at position **r**_p with reflectivity `a_p`, the
signal recorded by receive element `e` is

```
s_e(t) = a_p · p( t − τ_e )
τ_e    = ( |r_p − r_TX| + |r_p − r_e| ) / c        (round-trip time)
```

Tissue is *linear* in the small-signal regime, so with many scatterers
the total signal is just the sum:

```
s_e(t) = Σ_p a_p · p( t − τ_e,p )
```

That's the whole forward model. Real ultrasound also includes
attenuation, angle-dependent scattering, multiple reflections, and
finite-element directivity, but the delayed-pulse-sum picture captures
95% of what a B-mode scanner actually sees.

![Multi-scatterer RF](figures/rf_multi_scatterer.png)

*Left:* four point scatterers plus TX→scatterer→RX rays for three
receive elements — one round trip per (scatterer, element) pair.
*Right:* the full RF channel data. Each scatterer contributes exactly
one hyperbolic arc; deeper scatterers give flatter arcs, off-axis
scatterers give tilted arcs. Every yellow curve is a `τ_e` prediction
and lands right on the corresponding pulse.

**Animations:**

- `figures/rf_build_animation.gif` — synchronized view: on the left,
  the orange pulse band propagates down and echoes spread back from
  each scatterer; on the right, the RF channel image fills in row-by-
  row as echoes hit each element. You literally watch the four
  hyperbolas draw themselves.
- `figures/rf_pulse_echo_zoom.gif` — zoom on one element's RF trace,
  with dashed labels marking each scatterer's arrival. RF data is a
  sum of delayed weighted copies of the transmit pulse.

---

## 4. Delay-and-sum receive beamforming

**Script:** `src/03_beamforming_animation.py`

We now invert the forward model to build one output value per point of
the image. To evaluate the image at the focus point `(x₀, z)`:

1. For every receive element `e`, compute the round-trip time you
   *would expect* if there really were a scatterer at `(x₀, z)`:
   ```
   τ_e(z) = (|focus − r_TX| + |focus − r_e|) / c
   ```
2. Read each element's RF trace at that time: `s_e(τ_e(z))`.
3. Apply an *apodization* window `w_e` (Hann is standard) — it
   smoothly turns off elements at the edge of the aperture and
   suppresses sidelobes.
4. Sum:
   ```
   y(z) = Σ_e w_e · s_e( τ_e(z) )
   ```

If the point really is a scatterer, all `N` picked samples are the
same pulse-peak and they add constructively: signal ~ `N`. If not, the
picked samples are random phase and add incoherently: noise ~ `√N`.
So the coherent gain is `√N` in SNR — the whole reason arrays exist.

![Depth-sweep DAS](figures/das_depth_sweep.gif)

*Watch the depth focus slide down.* Left: the green curve is `τ_e(z)`
for the current focus; the dots are the samples being gathered. Every
time the curve lands on a real hyperbola in the RF image, the dots
turn strongly positive/negative in unison and the middle-panel bar
chart adds up to a big number. Right: that number is written into the
beamformed scan line at the current depth. The line ends up with a
tall peak at each true scatterer depth.

![Align-and-sum](figures/das_align_and_sum.gif)

*One focus, showing why the delays matter.* We gradually apply more
and more of the delay correction; the hyperbola in the RF image
flattens to a horizontal line and the summed trace grows from noisy
garbage into a single tall coherent pulse. That growth is the array
gain.

Repeat DAS for every depth → one RF *scan line*. Repeat for every
lateral position → the full RF frame. In `04_full_pipeline_simulation.py`
we use a walking sub-aperture: for each of the 96 scan lines the
receive aperture of 32 neighbouring elements is centred on that line,
with an F-number-based dynamic aperture (`F# = 1.5`) that turns off
elements whose angle to the focus is too steep.

---

## 5. From beamformed RF to a B-mode image

**Script:** `src/04_full_pipeline_simulation.py`

The beamformed RF still oscillates at `f₀`. Displaying it directly is
useless — you want a picture of tissue *reflectivity*, not the carrier
wave. Three small steps do it.

**5a. Time-gain compensation (TGC).** Waves spread and attenuate with
depth, so deep echoes come back weaker than shallow ones. TGC
multiplies each depth by a compensating gain (a simple ramp in this
demo; real scanners let the sonographer adjust it in real time).

**5b. Envelope detection.** Take the analytic signal via the Hilbert
transform and read its magnitude:
```
env(t) = |RF(t) + j · Hilbert{RF}(t)|
```
This throws away the fast carrier oscillation and keeps the slowly
varying pulse *envelope* — the actual amplitude of each echo.

**5c. Log compression.** Reflected amplitudes span an enormous dynamic
range — bright specular reflectors are many thousands of times
stronger than diffuse tissue speckle. A linear grayscale would show
only the specular ones. Convert to dB and clip to a display range
(here 45 dB):
```
img_dB = 20 · log10( env / max(env) )
img    = clip(img_dB, −DR, 0) rescaled to [0, 1]
```

That is the B-mode image.

![Pipeline steps](figures/03_beamformed_envelope_bmode.png)

*Left → right:* beamformed RF for every scan line; envelope
`|Hilbert(RF)|`; final B-mode after log compression at 45 dB dynamic
range.

![Final B-mode](figures/04_bmode_final.png)

*Simulated B-mode of a scatterer phantom.* You can see the diffuse
*speckle* texture that gives tissue its granular appearance, an
*anechoic cyst* (dark disk near left, ~48 mm deep), a *hyperechoic
lesion* (bright disk on the right), and the axial line of *point
targets* whose lateral spread reveals the point-spread function.

Speckle is not noise — it is a fully deterministic interference
pattern of the many sub-wavelength scatterers under the beam. It
carries useful information (elasticity, flow) but it is why B-mode
images look grainy even when everything is working correctly.

---

## 6. Display processing: log, dynamic range, and gain

**Script:** `src/05_display_processing.py`

The envelope image is not directly viewable. Amplitudes span roughly
`10⁻³ .. 1`; a monitor can show ~256 gray levels. Three knobs decide
what you actually see:

```
img_dB = 20 · log10(env / env_max)      # log compression (fixed)
img    = clip(img_dB + gain, −DR, 0)    # gain (offset), DR (window width)
img    = (img + DR) / DR                # rescale to [0, 1] for display
```

### 6a. Why log at all?

![Histograms](figures/dp_histograms.png)

The linear envelope histogram (left, log-scale y-axis) is a spike near
0 with an extremely long tail — 99% of pixels are clustered in the
lowest few percent of amplitude. Any linear grayscale mapping wastes
almost the entire gray ramp on empty space and puts every tissue echo
in the same near-black bin. After `20·log10` (right), the same pixels
spread evenly across ~90 dB — now a single dB window (yellow) picks up
the whole tissue distribution. Log compression is what converts a
*multiplicative* amplitude range (factors of 10) into an *additive*
one (20 dB per decade) that maps naturally onto gray levels.

![Linear vs log](figures/dp_linear_vs_log.png)

Same envelope, three displays. **Linear at full range** shows only the
hyperechoic lesion — everything else is buried. **Linear with 200×
gain** rescues the weakest echoes but saturates all the strong ones
to white. **Log-compressed at 50 dB DR** is the only display that
shows structure at every depth simultaneously. That is why every
clinical B-mode display uses log compression.

### 6b. Dynamic range (DR) — width of the display window

![DR grid](figures/dp_dynamic_range_grid.png)

Six B-modes of the same envelope, only the dynamic range changes:

- **DR = 15 dB** — only the brightest specular echoes survive. Very
  high contrast, looks almost binary. Useful for detecting stones or
  boundaries; useless for tissue characterization.
- **DR = 30–45 dB** — the clinical sweet spot. Speckle, cyst, and
  strong reflectors all readable; noise floor still hidden.
- **DR = 60 dB** — the anechoic cyst gets partially filled in with
  faint speckle; image looks softer.
- **DR = 80–100 dB** — noise floor is inside the display window; the
  image looks washed out and the cyst is barely a shadow. Loss of
  contrast is the price of showing everything.

The rule of thumb: pick the smallest DR that still shows the tissue
detail you need. Cardiac imaging often uses 40–50 dB; abdominal soft
tissue often uses 55–70 dB.

Live sweep of DR: **`figures/dp_dr_sweep.gif`**.

### 6c. Gain — brightness offset in dB

![Gain grid](figures/dp_gain_grid.png)

Same DR (50 dB), gain shifted from −30 to +45 dB. This slides the
display window along the dB axis of the histogram:

- **Negative gain** (−15, −30 dB) — the window shifts to include only
  the strongest echoes. Everything else gets extinguished to black.
- **0 dB gain** — the window sits at the top of the envelope range;
  the typical B-mode look.
- **Positive gain** (+15, +30 dB) — the window shifts down into the
  noise floor. Weak echoes brighten, but strong ones clip to pure
  white and disappear as image content.

Two things to keep straight:

1. *TGC* (time-gain compensation) is a **depth-dependent** gain applied
   to the RF *before* envelope, to undo geometric attenuation. It has
   different values at every depth.
2. *Display gain* is a **single number** applied to the log envelope,
   after all signal processing. It just shifts the display window.

Live sweep of gain: **`figures/dp_gain_sweep.gif`**.

### 6d. The three knobs together

Log compression is the mathematical trick that makes tissue-range
amplitudes visible at all. DR controls how many decades of the log-
envelope fit inside your gray ramp — a *contrast* knob. Gain slides
that ramp up or down the log-amplitude axis — a *brightness* knob.
A sonographer adjusts DR and gain constantly during a scan to bring
whatever they're looking for into the display window.

---

## 7. Reading list — what the pipeline leaves out

This tutorial keeps the code tight; a production imager adds:

- Focused / plane-wave / diverging-wave transmit sequences and
  coherent compounding (for higher frame rates and better SNR).
- Frequency-dependent attenuation (~0.5 dB / cm / MHz in soft tissue),
  which is why 15 MHz probes only see 3–4 cm deep.
- Element directivity, near-field / far-field effects, transducer
  bandwidth and impulse response.
- Nonlinear propagation and harmonic imaging.
- Scan conversion for curved / phased-array geometries.
- Doppler processing for blood velocity.

For serious modeling, look at **Field II** (Jensen, MATLAB) and
**k-Wave** (Treeby & Cox, MATLAB / Python) — full acoustic solvers
that go well beyond the ray-based model here.

---

## 8. Running the code

```bash
pip install numpy scipy matplotlib pillow
python src/01_transducer_visualization.py     # ~5 s
python src/02_rf_data_animation.py            # ~30 s (writes 2 GIFs)
python src/03_beamforming_animation.py        # ~25 s (writes 2 GIFs)
python src/04_full_pipeline_simulation.py     # ~15 s  (must run before 05)
python src/05_display_processing.py           # ~15 s  (reads npz from 04)
```

All figures land in `figures/`. Every knob (probe geometry, pulse,
apodization, dynamic range, phantom layout) sits at the top of each
script — change one, rerun, and see how the image changes.
