<p align="center">
  <img src="https://raw.githubusercontent.com/oulap/InstantSurfer/main/figures/logo.png" alt="InstantSurfer logo: a noodle-packet with a brain made of instant noodles" width="300">
</p>

# InstantSurfer


InstantSurfer is a multi-task neural network that predicts segmentations, image
reconstructions, and cortical surfaces from any MRI scan.

**Paper:** [Population brain anatomy from heterogeneous imaging](https://doi.org/10.64898/2026.12.30.777611) (bioRxiv, 2026)

![Network overview](https://raw.githubusercontent.com/oulap/InstantSurfer/main/figures/network.png)

## Installation

Choose **one** setup below. The commands use Bash on Linux or macOS.

- [Use FreeSurfer’s `fspython`](#option-a-use-freesurfers-fspython) if you already have
  a recent FreeSurfer installation with a working PyTorch build.
- [Create a virtual environment](#option-b-create-a-virtual-environment) for a
  standalone installation or to choose your own PyTorch build.

### Option A. Use FreeSurfer’s `fspython`

This option reuses FreeSurfer’s PyTorch installation. If FreeSurfer is already
set up in this terminal, skip the next two lines. Otherwise, substitute your
FreeSurfer installation directory below.

```bash
export FREESURFER_HOME=/path/to/freesurfer
source "$FREESURFER_HOME/SetUpFreeSurfer.sh"
```

Check that FreeSurfer’s Python can load PyTorch.

```bash
fspython -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

If the check prints a version number, you can run on CPU. For an NVIDIA GPU,
the second value must be `True`. If the check fails or you need a different
PyTorch build, use [Option B](#option-b-create-a-virtual-environment).

Install InstantSurfer for your account and add the command to your path.

```bash
fspython -m pip install --user instantsurfer
export PATH="$(fspython -m site --user-base)/bin:$PATH"
```

If your system blocks `--user` installs, use Option B. Otherwise, skip to
[Run InstantSurfer](#run-instantsurfer). In a new terminal, repeat the
`export PATH` line if the shell can’t find `instantsurfer` after FreeSurfer setup.

### Option B. Create a virtual environment

**1. Create and activate the environment.** This keeps InstantSurfer and its
dependencies separate from your other Python projects.

```bash
python3 -m venv "$HOME/.venvs/instantsurfer"
source "$HOME/.venvs/instantsurfer/bin/activate"
python -m pip install --upgrade pip
```

In a new terminal, repeat only the `source` line to reactivate the environment.
Run `deactivate` when you’re finished.

**2. Install PyTorch first.** Choose one build for your hardware so pip doesn’t
pick a default build when you install InstantSurfer.

**Linux (CPU only)**

```bash
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
```

**macOS**

```bash
python -m pip install torch
```

**Linux (NVIDIA GPU)**

Use the [PyTorch installation selector](https://pytorch.org/get-started/locally/).
Select Linux, Pip, Python, and a CUDA version supported by your NVIDIA driver.
Run the generated command in the active environment, replacing `pip3` or `pip`
with `python -m pip`.

Check the PyTorch version and CUDA availability.

```bash
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

**3. Install InstantSurfer.** We recommend the release from PyPI.

```bash
python -m pip install instantsurfer
```

For the development version, use the following commands instead.

```bash
git clone https://github.com/oulap/InstantSurfer.git
cd InstantSurfer
python -m pip install .
```

If you plan to edit the code, replace the last line with
`python -m pip install -e .` so changes take effect without reinstalling.

### Run InstantSurfer

After either setup, put your MRI scans in `in/`. The first command displays
help. The second processes each scan independently and writes results to `out/`.

```bash
instantsurfer --help
instantsurfer run --i in/ --o out/ --device cpu
```

To use an NVIDIA GPU, change `--device cpu` to `--device cuda` if the PyTorch
check printed `True`. The first run downloads about 1.2 GB of
[model and atlas data](#model--atlas-data) unless you supply a local copy.

## Model / atlas data

The ~1.7 GB `data_v1.0` directory (model weights, fsaverage, atlases, lookup tables)
is not bundled in the package. It is located at run time in this order:

1. the `--data-dir` flag,
2. the `INSTANTSURFER_DATA_DIR` environment variable,
3. a per-user cache (`~/.cache/instantsurfer/data_v1.0`), downloaded on first use from
   [Hugging Face](https://huggingface.co/oulapu/InstantSurfer).

To use an existing local copy without downloading:

```bash
instantsurfer run --i in/ --o out/ --data-dir /path/to/data_v1.0
# or
export INSTANTSURFER_DATA_DIR=/path/to/data_v1.0
```

## Usage

![Output overview](https://raw.githubusercontent.com/oulap/InstantSurfer/main/figures/overview.png)

There are two subcommands; `session` can also combine earlier `run` outputs.

### `instantsurfer run`

```bash
instantsurfer run --i INPUT_DIR --o OUTPUT_DIR [--device cuda|cpu] \
    [--mode invivo|exvivo|cerebrum|left-hemi|right-hemi] \
    [--threads N] [--data-dir DIR]
```

- takes all the scans (`.nii`/`.nii.gz`/`.mgz`/`.mgh`) in the input directory and
  analyzes them independently.
- each image creates a separate subdirectory under the output directory.
- each output directory resembles a FreeSurfer output directory.
- all surfaces are already in correspondence with fsaverage.
- (spherical registrations are provided for convenience but they are identity
  transforms.)

### `instantsurfer session`

```bash
instantsurfer session --i INPUT_DIR --o OUTPUT_DIR [--device cuda|cpu] \
    [--threads N] [--data-dir DIR]
```

- the scans in the input directory are assumed to have been acquired in the
  same session (invivo only).
- a single FreeSurfer-like output directory is produced (no subdirectories
  per scan!).
- the output is an average of the top 3 scans in the input directory, based on
  auto QC scores.
- as in `run`, surfaces are already in correspondence.

#### Combining earlier `run` outputs

```bash
instantsurfer session --combine_runs SUBJECT_DIR [--device cuda|cpu] \
    [--threads N] [--data-dir DIR]
```

- merges scans of one subject that were already processed with `instantsurfer run`,
  without re-running the networks (so it is fast and runs fine with `--device cpu`).
- every `run` output found anywhere under `SUBJECT_DIR` (e.g.
  `SUBJECT_DIR/SER_601/IS_scan1/`, `SUBJECT_DIR/SER_701/IS_scan2/`) is used; the runs
  must be invivo, with both hemispheres.
- the merged output is written to `SUBJECT_DIR/IS_session`, with the same layout as
  `session`.
- `run` does not save everything the session merge uses (soft segmentations, raw
  atlas coordinates, full-precision synthetic images), so these are rebuilt from the
  saved files. The ROI volumes in `aseg.stats.csv` (like the ICV) are the mean of the
  merged runs' own volumes, which were computed from their soft segmentations. The
  result is close to, but not identical to, running `session` on the same scans.

Use `--threads -1` to use all available cores (careful not to abuse cluster nodes).

## Questions and feedback

Questions, ideas and general discussion go in
[GitHub Discussions](https://github.com/oulap/InstantSurfer/discussions). Please use
[Issues](https://github.com/oulap/InstantSurfer/issues) for bug reports.

## Citation

If you use InstantSurfer, please cite our [bioRxiv preprint](https://doi.org/10.64898/2026.12.30.777611):

```bibtex
@article{puonti_instantsurfer,
  title   = {Population brain anatomy from heterogeneous imaging},
  author  = {Puonti, Oula and Nielsen, Jesper D. and Zemlyanker, Dina and Williams-Ramirez, Jonathan and Cerri, Stefano and Munk, Asbj{\o}rn and Billot, Benjamin and Zhou, Zhen and Siebner, Hartwig R. and Thielscher, Axel and Nielsen, Mads and Alexander, Daniel C. and Rosen, Matthew S. and Aganj, Iman and Sorby-Adams, Annabel and Kimberly, W. Taylor and Iglesias, Juan Eugenio},
  journal = {bioRxiv},
  year    = {2026},
  doi     = {10.64898/2026.12.30.777611},
  url     = {https://doi.org/10.64898/2026.12.30.777611}
}
```

## License

The code and model weights are released under the
[MGB Open Access License 1.0](https://github.com/oulap/InstantSurfer/blob/main/LICENSE), for non-commercial research use only. InstantSurfer is
not cleared for clinical use. The FreeSurfer files in the downloaded data keep their own license;
see [THIRD_PARTY_NOTICES.md](https://github.com/oulap/InstantSurfer/blob/main/THIRD_PARTY_NOTICES.md).
