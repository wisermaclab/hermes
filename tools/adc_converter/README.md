# Standalone ADC converter

`hermes-adc-tools` reads self-contained HERMES ADC NPZ files and exports MATLAB
MAT files. Its required dependencies are NumPy and SciPy. Simulation, GUI,
Sionna, Mitsuba, Dr.Jit, and body-model packages are not required.

Build the wheel and source distribution from a HERMES source checkout:

```bash
python -m pip install build
python tools/build_adc_converter.py --outdir dist
python -m pip install dist/hermes_adc_tools-*.whl
```

Convert without installing the simulator:

```bash
mmwave-adc-to-mat radar_adc.npz radar_adc.mat
python -m hermes_adc radar_adc.npz radar_adc.mat
```

For MAT v7.3, install `hdf5storage>=0.2.2,<0.3` or request the wheel's `matlab`
extra, then pass `--format 7.3`. The converter preserves complex samples, axis
order, original shape, and metadata. It does not reconstruct missing sensor
metadata in a legacy bare ADC file.

For an input array over 2 GiB, also raise the per-array reader limit with, for
example, `--max-array-gib 8`.

Both distributions use the same reader, validation, and converter source files.
The standalone source distribution contains those files and builds without a
HERMES checkout. Full HERMES installations retain the same converter command.
