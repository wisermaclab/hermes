# HERMES bundle specification

**Schema version 3** (current). Readers also accept versions 1 and 2; see
[Reading older bundles](#reading-older-bundles).

A HERMES bundle is a directory or ZIP that holds raw FMCW ADC data together with
the sensor configuration, the frame timeline and, optionally, the scene,
target, human motion, manifests and diagnostics needed to re-simulate it.
Measured and simulated data use the same layout and the same loader.

## Contents

| File | Required | Purpose |
| --- | --- | --- |
| `bundle.json` | yes | Index of every resource; names the primary ADC. |
| `sensor.json` | yes | Radar hardware, pose, waveform and channel order. |
| `frames.json` | yes | One record per primary ADC frame, with its motion timestamp. |
| Primary ADC `.npz` | yes | The ADC named by `bundle.json` `primary_adc`. |
| Other ADC `.npz` | no | Background, per-solver simulations, processed data. |
| `scene/scene.xml` and assets | no | Static environment (Mitsuba/Sionna XML). |
| Target and motion files | no | Target mesh, AMASS-like motion parameters, evaluated motion mesh. |
| `provenance.json` | no | Software and dependency versions, execution details, input checksums, upstream history. |

Only the three JSON sidecars have fixed names. `bundle.json` gives the path of
everything else.

## bundle.json

```json
{
  "schema_version": 3,
  "profile": "hermes",
  "primary_adc": "capture",
  "adcs": {
    "capture": {"path": "radar_adc.npz", "origin": "measurement"},
    "background": {"path": "background_adc.npz", "origin": "background"},
    "full_rt": {
      "path": "simulated_adc_full_rt.npz",
      "origin": "simulation",
      "solver": "rt",
      "simulation_mode": "full_rt"
    }
  },
  "motion": {
    "parameters": "amass_sequence.npz",
    "evaluated_mesh": "human_motion.npz",
    "placement": {"position_m": [1.6, 0.0, 0.0], "yaw_deg": 0.0},
    "time_window": {"start_s": 0.5, "end_s": 1.5}
  },
  "scene": {
    "file": "scene/scene.xml",
    "assets": ["scene/meshes/room.ply"],
    "metadata": {"coordinate_system": "right-handed world frame, metres"}
  },
  "manifests": {"full_rt": "experiment_manifest_full_rt.json"},
  "diagnostics": {"solver": "solver_diagnostics.npz"}
}
```

`profile` is always `hermes`. Where data came from is recorded per ADC, so one
bundle can hold a measurement, a background and several simulations.

### ADC entries

Each entry in `adcs` has a `path` and an `origin`:

| Origin | Meaning |
| --- | --- |
| `measurement` | Captured by radar hardware. |
| `simulation` | Synthesized by a declared solver or simulation mode. |
| `background` | Background reference for optional subtraction. |
| `processed` | Derived data that is no longer a raw capture or solver output. |

- The primary ADC is a `measurement` or a `simulation`.
- At most one ADC is a `background`.
- Every non-background ADC has the same `[F,M,N,C]` shape as the primary.

### Optional resources

| Field | Contents |
| --- | --- |
| `motion.parameters` | Pickle-free AMASS-like parameters, re-evaluated when a licensed body model is supplied. |
| `motion.evaluated_mesh` | Pre-evaluated mesh sequence for inspection and playback. |
| `motion.placement` | `position_m [3]` (metres) and optional `yaw_deg` (degrees). Applies to `motion.parameters` only. |
| `motion.time_window` | Selected motion window, in seconds after the first pose. |
| `motion.coordinate_settings` | Source-axis declarations and the source-to-radar matrix already applied. |
| `target.mesh`, `target.obj` | Target geometry, already transformed. |
| `target.anchor_m` | Static target anchor position. |
| `target.material_parameters` | Embedded target material; see below. |
| `scene.file`, `scene.assets` | Scene XML and every file it references. |
| `scene.metadata` | Scene annotations and optional static-geometry references. |
| `provenance` | Source names (`provenance.scene`, `provenance.motion`) and upstream transforms. |
| `manifests`, `diagnostics` | Reproducibility and diagnostic sidecars. |

Readers decide what a bundle supports from these fields, not from the ADC
origin. For example, the GUI offers human re-simulation only when
`motion.parameters` is present.

`target.material_parameters` may set `relative_permittivity` (≥ 1),
`conductivity` (≥ 0), `thickness` (≥ 0), `scattering_coefficient` and
`xpd_coefficient` (both in [0, 1]). All values are finite. Validation uses this
material unless the user overrides it.

### Versions and required features

New writers use `schema_version: 3` and emit no `environment` entry or
`environment.json`. Readers reject a v3 descriptor with an `environment` entry.

Version 2 added explicit channel maps, physical TDM slots, custom arrays and
embedded target materials. Bundles that use them list the matching names in
`required_features`: `custom_array`, `explicit_tdm_slots`, `channel_map`,
`target_material`. The list has no duplicates and needs schema version 2 or
later. Readers reject unknown features, and require the declaration whenever
the feature is used, before loading any ADC.

## Conventions

Unless a field name says otherwise, units are Hz, seconds, metres and radians.

### Coordinates and angles

- Scenes and evaluated geometry use a right-handed world frame, in metres.
- Sensor-local axes: +X is boresight, +Y is left, +Z is up.
- `position` places the radar phase centre in the world.
- `orientation` is active yaw, pitch and roll in radians, with local-to-world
  rotation `Rz(yaw) @ Ry(pitch) @ Rx(roll)`. Positive pitch points boresight down.
- Positive azimuth turns from +X toward +Y. Positive elevation points toward +Z.
- Parameterized motion uses `motion.coordinate_frame: "world"` (the default).
  Readers reject any other frame. Adapters convert source axes, handedness and
  units first and record the transform in provenance.

### Mixer and IQ

- The mixer is `adc = tx * conj(rx)`.
- A path coefficient `a` includes `exp(-j*2*pi*fc*tau)`. Its ADC contribution
  is `conj(a) * exp(+j*2*pi*slope*tau*t_fast)`.
- With a positive slope, a stationary target at positive range has a positive
  beat frequency.
- Swapping I and Q gives `j*conj(adc)` and breaks this convention. Producers
  normalize to it and record any IQ transformation. Consumers never infer the
  mixer from the samples.

### Carrier frequency

`carrier_frequency_hz` is the instantaneous frequency at the **first ADC
sample**, declared by `fmcw.carrier_reference: "first_adc_sample"`.

- From a TI profile: `fc = start_frequency_hz + slope_hz_per_s * adc_start_time_s`.
- Synthesis uses `t_fast[n] = n / fs`, and wideband PO offsets the frequency by
  `slope * t_fast[n]` from this reference.
- Wavelength, propagation phase and array phase all use this frequency.
- Convert a sweep-centre frequency before importing. Using it with this time
  axis gives a path-dependent phase error.
- Source waveform fields, such as the start frequency and ADC start delay, are
  kept in `fmcw`. If both are present, an explicit first-sample carrier must
  agree with them to within 1 Hz plus floating-point tolerance.
- A nominal approximation must be declared as such in the waveform provenance.

### Amplitude

- `adc_units` names the amplitude unit, such as `counts` or `volts`. It
  defaults to `counts` when absent.
- Samples are never normalized. Correlation metrics ignore a constant scale;
  energy ratios and absolute comparisons do not.
- Complex ADC modes require a complex array. `real` mode accepts real arrays,
  or complex arrays whose imaginary part is exactly zero. The checker never
  reconstructs quadrature data or changes the sampling mode.

### Channel phase signs

- Stored ADC keeps the board's fixed per-channel signs. Simulation applies them
  once to path coefficients, and angle processing removes them once.
- A producer whose decoder removed the signs restores them before writing.
- `array.phase_signs` holds fixed real ±1 signs only, never complex calibration
  coefficients. Any other calibration needs its own declared convention and
  provenance.

## sensor.json

### Pose and antenna pattern

- `position` is in metres and `orientation` is yaw, pitch, roll in radians.
  `orientation_deg` may mirror it in degrees.
- `pattern_mode` is a digitized pattern, `none` (omnidirectional), or `cosine`.
  Cosine sensors record the full power-pattern width in
  `cosine_3db_beamwidth_deg`.
- To use a subset of a board's antennas, list non-empty, unique, zero-based
  indices in `tx_indices_zero_based` and `rx_indices_zero_based`.

### Channel order

- `channel_map [C,2]` is the authoritative physical, zero-based `(TX,RX)` pair
  for each stored channel. It lists every pair of the selected TX × RX product
  exactly once; sparse products are not supported yet.
- Without `channel_map`, the named `virtual_channel_order` applies.
- Print a board's channel table with `mmwave-prepare-bundle --channel-table BOARD`.
  It lists the zero-based channel, TX and RX indices, the virtual position in
  wavelengths and the fixed phase sign.

### TX schedule

`fmcw.tx_schedule` is `"simultaneous"` (default) or `"tdm"`.

- **Simultaneous:** every selected channel is sampled at once, and
  consecutive slow-time samples are one chirp repetition apart.
- **TDM:** transmitters use consecutive chirp slots, so samples for one TX/RX
  pair are `num_tx * chirp_repetition_time_s` apart.
  `num_chirps_per_frame` counts slow-time samples per transmitter.
- `fmcw.tdm_tx_order` lists the physical zero-based TX indices in slot order,
  once each. Its length is the slot count, `fmcw.num_tx`. Which TX are stored,
  and in what channel order, does not depend on this list.
- Slot `s` of loop `m` starts at `frame_start + (m * len(tdm_tx_order) + s) * PRI`.
- Storing only some channels never shortens the TDM cycle or the Doppler
  interval. `Bundle.sensor().fmcw` keeps the full slot count, and ignoring
  in-cycle TDM timing keeps the full loop interval.

### Explicit arrays

A sensor names a board preset, supplies an `array` object, or both. If both
are present, the `array` is authoritative and the board name is only a label.

- `tx_positions_m [TX,3]` and `rx_positions_m [RX,3]`, finite, in the
  sensor-local frame.
- Optional `channels [TX*RX,2]`: physical zero-based pairs covering the full
  product exactly once.
- Optional `phase_signs [TX*RX]` and combined voltage gain `gain_dbi`.
- Select the stored product with `tx_indices_zero_based` and
  `rx_indices_zero_based`, and declare its order with `channel_map`.
- Explicit arrays require `pattern_mode: "none"`. Gain defaults to 0 dB and TX
  power to 0 dBm; no TI pattern or board gain is inherited.

## frames.json and timing

- `frames.json` is a list, or an object with a `frames` list, with one entry
  per primary ADC frame. Bundle indices run contiguously from zero.
- `motion_time_s` is the frame start on the motion timeline. With
  parameterized motion, each value must fall on that timeline. Motion advances
  in real time within a frame.
- ADC `times [F,M]` are chirp starts (loop starts for TDM), relative to the
  first frame. They must equal
  `motion_time_s[f] - motion_time_s[0] + m * slow_time_interval`, so
  `times[0,0] = 0`. TDM slot offsets come from `tdm_tx_order`.
- Readers check `times` whenever they are present.
- The default tolerance is 1% of the loop interval, with a 1 ns minimum. Set
  `sensor.timestamp_tolerance_s` (or the preparation setting of the same name)
  to override it. Four ULPs of the source clock set a precision floor.
- Comparisons use an absolute tolerance after rebasing, rather than a relative
  tolerance that grows with the clock epoch or run length. The source-clock
  precision floor still applies. Accepted jitter is kept.
- Bundle preparation rebases source timestamps, including absolute epochs, and
  rejects inconsistent frame and chirp times.
- Each motion timeline must cover the last physical chirp start, even for a
  single frame; checking this needs no body model. A bundle with shorter motion
  still loads for display and playback, but `can_resimulate` is false and the
  reasons appear in `Bundle.resimulation_issues` and the integrity report.

## ADC files

Every ADC file is a NumPy `.npz` that loads with `allow_pickle=False`. In a v3
bundle each one is self-contained: it carries its own timing, waveform, array
geometry and conventions, so DSP needs no other bundle file and no board
catalog. This applies to primary, per-solver and background ADC alike.

### Arrays

| Key | Shape | Contents |
| --- | --- | --- |
| `adc` | `[F,M,N,C]` | Raw samples: frames, chirps, fast-time samples, channels. |
| `times` | `[F,M]` | Chirp (or TDM loop) starts, in seconds after the first frame start. |
| `frame_start_times_s` | `[F]` | First chirp time of each frame. |
| `sample_offsets_s` | `[N]` | ADC start delay plus `n / sampling_frequency_hz`. |
| `channel_time_offsets_s` | `[C]` | TDM slot offset of each channel within a loop; zero for simultaneous TX. |
| `frame_motion_times_s` | `[F]` | Frame times on the motion timeline. Absent for backgrounds. |
| `channel_map` | `[C,2]` | Physical zero-based `(TX,RX)` pair of each channel. |
| `virtual_positions_lambda` | `[C,2]` | `[y,z]` (left, up) steering positions in wavelengths. |
| `tx_positions_m`, `rx_positions_m` | `[TX,3]`, `[RX,3]` | Full physical array, `[x,y,z]` in the sensor frame. |
| `channel_phase_signs` | `[C]` | Fixed board sign (+1 or −1) of each channel, still applied in `adc`. |
| `metadata_json` | scalar string | JSON metadata; see below. |

All values are finite. `N` and `M` match the sensor's sample and chirp counts,
and `C` matches the selected channel count. The channel axis follows
`channel_map` (or `virtual_channel_order`); readers never reorder channels.

Sample `[f,m,n,c]` was acquired at:

```text
times[f,m] + channel_time_offsets_s[c] + sample_offsets_s[n]
```

This keeps the full TDM cycle even when only some channels are stored, without
a per-sample timestamp array.

`virtual_positions_lambda` follows the board catalog when one exists; otherwise
it is computed from the physical TX and RX positions at the carrier. The
metadata field `virtual_positions_source` says which.

### Metadata

`metadata_json` follows its own schema, `format: "hermes_adc"`,
`schema_version: 1`, which is versioned separately from the bundle. It holds:

- **Layout:** `axes`, `shape`, `dtype`, and `artifact` (origin, solver).
- **Sensor:** a complete copy of `sensor.json`, including the waveform in
  `sensor.fmcw`, plus `tx_power_dbm` and `combined_antenna_gain_dbi`.
- **Timing:** `time_reference` (`first_frame_start`), `timestamp_kind`
  (`chirp_start`, or `loop_start` for TDM), `timestamp_source`,
  `source_timestamp_origin_s`, `sample_interval_s` and `adc_start_delay_s`.
- **Units and indexing:** `time_units`, `position_units`, `adc_units`, and
  `channel_index_base` (0).
- **Conventions:** `coordinate_system` and `phase_convention` write out the
  axes, angle and mixer rules from [Conventions](#conventions), so a reader can
  recover angle and phase signs without this document. They also define:
  - `azimuth = atan2(y, x)`, `elevation = atan2(z, sqrt(x*x + y*y))`, and
    direction cosines `u = sin(azimuth) * cos(elevation)`, `v = sin(elevation)`;
  - the steering vector `exp(-1j*2*pi*(p_y*u + p_z*v))`, with
    `virtual_positions_lambda` as `(p_y, p_z)`, applied after multiplying each
    channel by `channel_phase_signs[c]`;
  - `t_fast[n] = sample_offsets_s[n] - adc_start_delay_s`, because the carrier
    refers to the first ADC sample;
  - positive Doppler as increasing path length (a receding target).

ADC files written before these definitions were added remain readable.
Bundle finalization adds the definitions without changing any sample.

`timestamp_source` is `provided` or `nominal_waveform`.
`source_timestamp_origin_s`, when known, is the first supplied timestamp on its
original clock; it does not imply UTC. Epoch-valued clocks keep their
floating-point precision floor after rebasing.

A v3 bundle fails to load if `sensor.json` or `frames.json` disagrees with an
embedded snapshot.

### Background ADC

A background may have shape `[F,M,N,C]`, `[1,M,N,C]` or `[M,N,C]`. Without the
frame axis, `times` is `[M]` and `frame_start_times_s` has one entry. A
background without supplied timestamps uses the nominal waveform on its own
clock and claims no alignment with the target motion.

### ADC modes

`fmcw.adc_mode` is `complex1x` (default), `complex2x` or `real`. Declare it
explicitly for hardware captures: complex storage alone does not tell Complex
1x from 2x. Optional `fmcw.if_bandwidth_hz` caps the simulated IF bandwidth;
returns outside it are removed before sampling. The range FFT keeps all bins
for Complex 1x and half for Complex 2x and real.

### Reading in Python

```python
from mmWaveRadar.measurements import load_adc_npz

capture = load_adc_npz("radar_adc.npz")
adc = capture.adc
times = capture.times
waveform = capture.metadata["sensor"]["fmcw"]
```

### MATLAB conversion

```bash
mmwave-adc-to-mat radar_adc.npz radar_adc.mat
```

From a source checkout, run `python tools/adc_to_mat.py` with the same
arguments. Only the `.npz` is needed.

The [standalone converter](../tools/adc_converter/README.md) requires only
NumPy and SciPy. Its Python reader is `hermes_adc.load_adc_npz()`.

The MAT file contains:

- the same numeric arrays, with complex values and axis order preserved, and
  one-dimensional arrays stored as column vectors;
- `metadata`, a MATLAB struct;
- `metadata_json`, the complete JSON metadata, reserialized from the input;
- `adc_shape`, the original shape. MATLAB drops trailing singleton dimensions,
  so use it to restore the shape when, for example, there is one channel.

Channel indices stay zero-based. In the struct, keys that are not valid MATLAB
field names are rewritten, and empty objects, empty lists and nulls all become
`[]`. `metadata_json` keeps the original keys and distinctions.

Options:

- `--format auto` (default) writes MAT v5 and switches to v7.3 when a variable
  nears the 2 GiB v5 limit. `--format 7.3` forces v7.3, which needs
  `pip install 'hdf5storage>=0.2.2,<0.3'`.
- Input arrays are limited to 2 GiB each; raise the limit with, for example,
  `--max-array-gib 8`, or pass `NpzLimits` from Python.
- An existing output is replaced only with `--force`.

## Scenes

- GUI and direct XML preparation exports use `scene/scene.xml`, with files in
  folders beside it, such as `scene/meshes/*.ply`. Other descriptor-declared
  layouts, including hashed scenes, remain readable. Filenames in the XML are
  relative to the XML file, and `scene.assets` lists them as bundle-relative paths.
- Every referenced file stays inside the bundle. XML `<include>` is not
  supported.
- Local XML/ZIP imports check all referenced assets before simulation. Files
  must resolve under the XML's source directory. Absolute filenames are resolved
  before containment checks, so aliases of the source directory are accepted.
  Parent traversal, remote assets and symlinks within relative asset paths are
  rejected. Keep shared meshes inside the source directory before importing them.
- PLY files may be ASCII or binary. Preview and simulation both use Mitsuba's
  transform rules. Materials must be supported radio materials.
- Scene preview is optional. A mesh-preview error does not prevent a bundle's
  ADC and metadata from loading.
- `scene.file` describes the static environment only. Simulation inserts the
  declared target and motion separately, so the scene must not contain another
  copy of the target.
- `sensor.metadata.scene_path` is provenance only and is never used to open a
  scene. A validation `--scene` argument is a user override outside this
  specification.
- When a scene is loaded for simulation, filenames are made absolute only in a
  runtime copy. Published bundles never contain temporary or source-machine
  paths.
- `scene.metadata` may reference static geometry: `environment_mesh_sequence`,
  `environment_obj`, and recognized paths under `geometry_outputs`.

## Target geometry and human motion

A target mesh `.npz` has finite `vertices [V,3]` or `[1,V,3]`, integer
`faces [P,3]`, and optional `times [1]`. An evaluated motion mesh has
`vertices [T,V,3]`, `faces [P,3]` and `times [T]`.

An AMASS-like parameter archive contains:

| Key | Shape | Contents |
| --- | --- | --- |
| `poses` | `[T,3*K]` | Finite axis-angle base-SMPL pose parameters. |
| `trans` | `[T,3]` | Finite body translation in metres. |
| `betas` | `[B]`, `B >= 10` | Finite body-shape parameters. |
| `times` | `[T]` | Strictly increasing source times, in seconds. |
| `faces` | `[P,3]` | Integer base-SMPL topology, indices in `[0,6890)`. |
| `bundle_times` | `[T]`, optional | Strictly increasing bundle-relative timeline; authoritative when present. |

- Licensed body-model files are never included.
- `motion.placement` applies only to parameterized motion. Evaluated meshes
  are already placed in the world.
- `motion.coordinate_settings` records transforms already applied to the
  evaluated mesh. Never apply them again.

## Path safety

Every path in a descriptor is a safe bundle-relative path. Absolute paths,
backslashes, `..`, symlinks that escape the bundle and references outside the
bundle are invalid. ZIP readers apply the same checks before extracting. JSON
Schemas for `bundle.json` and the sidecars are in [`schema/`](schema/).

## Checking and loading

```bash
mmwave-check-bundle /path/to/bundle --all-errors --json
```

```python
from mmWaveRadar.measurements import load_bundle

bundle = load_bundle("hermes-bundle.zip")
print(bundle.data_origin, bundle.available_simulations)
candidate = bundle.load_bundled_simulation("full_rt")
comparison = bundle.compare_adc(candidate)
```

The loader fingerprints the bundle with SHA-256 over each regular file and its
relative path. Passing these checks shows the bundle is internally consistent.
It does not certify physical fidelity, synchronization accuracy, calibration,
provenance claims or redistribution rights.

## Reading older bundles

Readers load versions 1 and 2 as they are, with their original meanings. When
the bundle writer is given legacy inputs, such as an `environment.json` or a
bare ADC file, it publishes them in the v3 layout.

- **ADC files** need only `adc`; optional `times` and the external
  `sensor.json`/`frames.json` keep their original meaning. To make an old ADC
  file self-contained, package it with `mmwave-prepare-bundle`.
- **`environment.json`** is read as before. Its `scene_path` and `scene_file`
  are checked aliases for `scene.file`, and all declarations must point to the
  same file. Human placement is read from `human_position_m` and
  `human_yaw_deg`.
- **TDM markers:** `fmcw.tdm_enabled`, `metadata.tdm_virtual_adc: true` and the
  `source_adc_axes` TDM layout are accepted. The one-based metadata aliases
  `tx_to_enable` and `tdm_tx_order` are read for legacy bundles only; new
  producers must not write them. The writer converts slot-packed layouts into a
  `channel_map`.
- **Carrier frequency:** `center_frequency_hz` is converted by subtracting
  `slope * num_adc_samples / (2 * sampling_frequency)`. `start_frequency_hz`
  uses the declared ADC start delay. For an unlabeled carrier, these fields set
  the first-sample frequency; the old value is kept in
  `fmcw.carrier_conversion` and a warning is issued. If they are missing, the
  bundle still loads for playback and DSP, with a warning, but cannot be
  re-simulated. New writers refuse this ambiguity.
- **Motion window:** a pose-index `motion.frame_window` is accepted in place
  of `motion.time_window`.
- **Scenes:** hashed scene layouts are still read. If an older GUI scene
  embeds the declared `target.obj`, that copy is removed from the environment
  at simulation time; source files are unchanged.
- **Camera images:** the optional `benchmark_metadata.bundle_contents.camera_images`
  extension is a stereo PNG pair keyed `left` and `right`.
- A v1 reader rejects v2 and later bundles rather than ignore array geometry.
  A feature list cannot protect readers that predate feature checks.

## Compatibility policy

- Writers produce schema version 3 and keep reading versions 1 and 2. Bundle
  and ADC schema versions are independent of the HERMES package version.
- Readers preserve declared axes, units, timing, origins and channel order.
- New optional fields are backward compatible.
- A new required field, or a change in a field's meaning, needs a new major
  schema version.
- Dataset names are provenance, never loader dispatch keys.
