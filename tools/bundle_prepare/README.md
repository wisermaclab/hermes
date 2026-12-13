# Bundle preparation

Turn normalized radar ADC and its acquisition metadata into a HERMES bundle.
New here? Start with [bring your own measurement](BRING_YOUR_OWN.md); it
includes a synthetic static-target example that needs no SMPL model. The
[bundle specification](../../validation/BUNDLE_SPEC.md) defines the format.

## Prepare a bundle

Pass the inputs directly:

```bash
mmwave-prepare-bundle \
  --adc /path/to/capture_adc.npz \
  --sensor /path/to/sensor.json \
  --scene /path/to/scene.xml \
  --target-mesh /path/to/plate.npz \
  --target-material /path/to/material.json \
  --output /path/to/capture-bundle.zip
```

- Required: `--adc`, `--output`, and either `--sensor` or `--ti-config` with
  `--board-model`. Scene, target and material are optional.
- Paths are relative to the current directory.
- `--help` lists the timing, background, motion and IQ/phase options.

Or describe them in a JSON file, whose paths are relative to that file:

```bash
mmwave-prepare-bundle --config /path/to/prepare.json
```

Use one style or the other; `--output` and `--force` work with both. From a
source checkout, run `python tools/prepare_bundle.py` from `public/` with the
same arguments.

## What the writer produces

`BundleWriter` is shared by this command, the GUI exporters and the dataset
adapters. It stages the files, normalizes them, checks them and publishes a
directory or ZIP in schema v3:

- **Scenes** keep their folder layout under `scene/`, with the XML renamed to
  `scene/scene.xml`. For example, `meshes/floor.ply` becomes
  `scene/meshes/floor.ply` and stays a relative reference, so Blender
  Mitsuba/Sionna exports (including binary PLY) replay without the original
  folder. External producers get this with
  `BundleWriter.add_scene(..., preserve_layout=True)`. The default hashed
  layout remains for existing callers and standalone OBJ material imports.
- **Environment metadata** from an optional input `environment.json` is merged
  into `bundle.json`: scene notes go to `scene.metadata`, human placement to
  `motion.placement`, and source history to `provenance`. No `environment.json`
  is written.
- **Every ADC file** (primary, per-solver and background) embeds its timing,
  waveform, array geometry and conventions, so it can be used without the rest
  of the bundle.

Older v1/v2 bundles still load unchanged.

## Export ADC to MATLAB

Install the [standalone converter](../adc_converter/README.md) to use this
command without the simulator. Full HERMES installations also include it.

```bash
mmwave-adc-to-mat radar_adc.npz radar_adc.mat

# Large captures (MAT v7.3) need an optional backend:
pip install 'hdf5storage>=0.2.2,<0.3'
mmwave-adc-to-mat radar_adc.npz radar_adc.mat --format 7.3 --max-array-gib 8
```

`--max-array-gib` raises the per-array input limit from its 2 GiB default;
choose a limit large enough for the uncompressed capture.
From a checkout, use `python tools/adc_to_mat.py` with the same arguments.
Complex samples and axis order are preserved, and the metadata becomes a
MATLAB struct. A bare ADC file from an older bundle must first be repackaged
with `mmwave-prepare-bundle`. See
[MATLAB conversion](../../validation/BUNDLE_SPEC.md#matlab-conversion) for
details.

## Check a bundle

```bash
mmwave-check-bundle /path/to/prepared_bundle
```

`integrity.py` checks a finished bundle without running simulation or metrics.
The contract itself is implemented in `contract.py`. Both reference adapters
run this check before publishing.

## Reference adapters

Two reviewed adapters prepare bundles from public mmWave pose datasets that
HERMES uses for validation. They were chosen because their radar, channel and
synchronization layouts differ. Each adapter keeps its dataset's timing,
coordinate transforms, ADC layout, frame mapping and source checks explicit.

| Dataset | Files |
| --- | --- |
| RT-Pose | `rtpose/prepare_rtpose_bundle.py`, `rtpose/rtpose_adc.py`, `rtpose/reconstruct_rtpose_background.py`, `rtpose/fit_rtpose_environment_geometry.py` |
| mmRadPose | `mmradarpose/prepare_mmradarpose_bundle.py`, `mmradarpose/mmradarpose_environment.py` |

Both write body motion only as a canonical `amass_sequence.npz`, with source and
radar-relative timing. Simulation evaluates meshes from it with a licensed
SMPL model when needed; validation reads no baked-mesh archive or alternative
parameter file.

**RT-Pose**

- Reads the selected measured AWR2243 cascade frame itself, so ADC paths and
  decoder programs are not command-line inputs.
- Reuses supplied or dataset-local geometry. Otherwise it reconstructs a
  background from synchronized LiDAR and stereo data, and the bundled fitter
  turns it into simple floor, wall and furniture scatterers plus a portable
  Mitsuba/Sionna scene. This is dataset-specific preprocessing, not part of the
  bundle contract.
- Normalizes the source MIMO receiver permutation. Bundles keep the measured
  TX-slot schedule, but store RX labels in ascending `RX1..RX16` order within
  each TX-major block. `sensor.json` records both RX orders. See
  `rtpose/README.md` for the permutation and the compact half-wavelength
  horizontal subarray.

**mmRadPose**

- Like RT-Pose, takes five inputs. It finds the parsed radar cube and alignment,
  exports one measured ADC frame and writes an `amass_sequence.npz` motion
  window.
- Builds the environment from laser data only: it reuses fitted geometry or
  fits a laser cloud already registered to the radar frame. It never reads
  camera images, and never treats the radar's target-list point clouds as
  laser geometry.

## Other datasets

Any converter works, inside or outside this repository, as long as its output
follows the [bundle specification](../../validation/BUNDLE_SPEC.md) and passes
`mmwave-check-bundle`. See [writing a dataset adapter](ADAPTER_GUIDE.md).

Publishing a reduced public fixture is a separate release step. Removing body
parameters or changing body shape does not by itself grant rights to
redistribute measured radar, source motion, images or other participant data.
