from InstantSurfer.constants import labels_for_mode
import os
import re
import csv
import glob
import numpy as np
import torch


#####
# torch.cuda.empty_cache() synchronizes the device and hands every cached block back
# to the driver, so the next allocation has to go through cudaMalloc again. The
# pipeline calls it a dozen times per scan, which was worth it under the old
# fragmentation-prone allocator settings. With expandable_segments the allocator
# already reuses one growable segment and the calls buy nothing but the sync, so they
# are skipped. Set INSTANTSURFER_FORCE_EMPTY_CACHE=1 to get the old behaviour back
# (useful for A/B timing, or if a card still runs out).
_EMPTY_CACHE_ENABLED = None


def _empty_cache_enabled():
    if not torch.cuda.is_available():
        return False
    if os.environ.get('INSTANTSURFER_FORCE_EMPTY_CACHE', '') == '1':
        return True
    alloc_conf = os.environ.get('PYTORCH_CUDA_ALLOC_CONF', '').lower()
    return 'expandable_segments:true' not in alloc_conf


def maybe_empty_cache():
    """Release cached GPU blocks, unless the allocator makes that pointless."""
    global _EMPTY_CACHE_ENABLED
    if _EMPTY_CACHE_ENABLED is None:
        _EMPTY_CACHE_ENABLED = _empty_cache_enabled()
    if _EMPTY_CACHE_ENABLED:
        torch.cuda.empty_cache()


#####
def read_fs_lut(lutfile):
    lut = {}
    with open(lutfile, "r") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) < 2:
                continue
            label = int(parts[0])
            name = parts[1]
            lut[label] = name
    return lut



######
def write_roi_volumes(vols, filename, mode, FSlut, C, icv=None):
    with open(filename, 'w') as csvfile:
        writer = csv.writer(csvfile)
        llist = labels_for_mode(C, mode)
        row1 = []
        row2 = []
        if mode=='invivo':
            row1.append('Intracranial_vol')
            row2.append(str(icv))
        for l in range(len(llist)):
            lab = int(llist[l])
            if (lab > 0) and (lab != 24) and (lab < 900) and (lab != 99):
                row1.append(FSlut[lab] + ' (' + str(lab) + ')')
                row2.append(str(vols[l]))
        writer.writerow(row1)
        writer.writerow(row2)


###########
def apply_affine(X, M):
    Y = torch.zeros_like(X)
    Y[..., 0] = M[0, 0] * X[..., 0] + M[0, 1] * X[..., 1] + M[0, 2] * X[..., 2] + M[0, 3]
    Y[..., 1] = M[1, 0] * X[..., 0] + M[1, 1] * X[..., 1] + M[1, 2] * X[..., 2] + M[1, 3]
    Y[..., 2] = M[2, 0] * X[..., 0] + M[2, 1] * X[..., 1] + M[2, 2] * X[..., 2] + M[2, 3]
    return Y

#########
# Extensions accepted by the input globs in inference.py / inference_session.py.
IMAGE_EXTENSIONS = ('.nii.gz', '.nii', '.mgz', '.mgh')


def find_input_scans(inputdir):
    """Sorted list of the scans in `inputdir`, by accepted image extension."""
    inputs = []
    for ext in IMAGE_EXTENSIONS:
        inputs += glob.glob(os.path.join(inputdir, '*' + ext))
    if not inputs:
        raise Exception('Input directory does not contain any '
                        + ', '.join('*' + e for e in IMAGE_EXTENSIONS) + ' files')
    return sorted(inputs)


def strip_image_extension(path):
    """Return the basename of an input scan without its image extension."""
    base = os.path.basename(path)
    for ext in IMAGE_EXTENSIONS:
        if base.endswith(ext):
            return base[:-len(ext)]
    return base

#########
def prepare_outputdirs(subjectdir):
    mri_dir = os.path.join(subjectdir, 'mri')
    surf_dir = os.path.join(subjectdir, 'surf')
    stats_dir = os.path.join(subjectdir, 'stats')
    transform_dir = os.path.join(subjectdir, 'mri', 'transforms')
    script_dir = os.path.join(subjectdir, 'scripts')
    for dirname in [subjectdir, mri_dir, surf_dir, stats_dir, transform_dir, script_dir]:
        os.makedirs(dirname, exist_ok=True)
    return mri_dir, surf_dir, stats_dir, transform_dir, script_dir

##########
def link_fsaverage_files(target_dir, data_dir):
    """Symlink fsaverage sphere surfaces and label files into a FreeSurfer-like output dir.

    Mirrors the post-processing the old bash wrappers did: the spherical
    registrations are provided for convenience (they are identity transforms) and
    all label files are linked so the output resembles a FreeSurfer subject dir.
    """
    fsav_surf = os.path.join(data_dir, 'fsaverage', 'surf')
    fsav_label = os.path.join(data_dir, 'fsaverage', 'label')
    surf_out = os.path.join(target_dir, 'surf')
    label_out = os.path.join(target_dir, 'label')
    os.makedirs(surf_out, exist_ok=True)
    os.makedirs(label_out, exist_ok=True)
    for src in glob.glob(os.path.join(fsav_surf, '*sphere*')):
        dst = os.path.join(surf_out, os.path.basename(src))
        if os.path.islink(dst) or os.path.exists(dst):
            os.remove(dst)
        os.symlink(src, dst)
    for src in glob.glob(os.path.join(fsav_label, '*.*')):
        dst = os.path.join(label_out, os.path.basename(src))
        if os.path.islink(dst) or os.path.exists(dst):
            os.remove(dst)
        os.symlink(src, dst)


##########
def print_to_screen_and_file(filename, *args, **kwargs):
    print(*args, **kwargs)
    with open(filename, "a", encoding="utf-8") as f:
        print(*args, file=f, **kwargs)

########
def write_mni_affine(T, filename):
    with open(filename, 'w') as f:
        f.write("MNI Transform File\n")
        f.write("% avi2talxfm\n\n")
        f.write("Transform_Type = Linear;\n")
        f.write("Linear_Transform =\n")
        for i in range(3):
            row = T[i, :]
            line = " ".join(f"{v:.6f}" for v in row)
            if i < 2:
                f.write(f"{line}\n")
            else:
                f.write(f"{line};\n")

#########
# Per-ROI Dice columns emitted by the auto-QC network, in output order.
QC_COLUMN_NAMES = ['Dice of general white matter', 'Dice of general grey matter', 'Dice of general CSF',
                   'Dice of cerebellum', 'Dice of brainstem', 'Dice of thalamus',
                   'Dice of putamen+pallidum', 'Dice of hippocampus+amygdala']
SURF_QC_COLUMN_NAME = 'Average surface error across all surfaces'


def write_qc(qc, filename, surface_qc=None):
    """One scan's QC scores as a two-row csv (header, values)."""
    with open(filename, 'w') as csvfile:
        writer = csv.writer(csvfile)
        row1 = []
        row2 = []
        for l in range(len(qc)):
            row1.append(QC_COLUMN_NAMES[l])
            row2.append(str(qc[l]))
        if surface_qc is not None:
            row1.append(SURF_QC_COLUMN_NAME)
            row2.append(str(surface_qc))
        writer.writerow(row1)
        writer.writerow(row2)


#########
def write_qc_table(names, rows, filename, columns=None):
    """QC scores for several scans as a csv: one header row, then one row per scan."""
    if columns is None:
        columns = QC_COLUMN_NAMES
    with open(filename, 'w') as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(['MRI Scan'] + list(columns))
        for name, values in zip(names, rows):
            writer.writerow([name] + [str(v) for v in np.atleast_1d(values)])

#########
def write_surf_stats(areas_white, areas_pial, gray_vols, thick_av, thick_stddev, parcel_avs, parcel_stddevs, shift, lut, filename):
    with open(filename, 'w') as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(['Parcel', 'Area white surface', 'Area pial surface', 'Gray matter volume', 'Average thickness', 'Std. Dev. thickness'])
        writer.writerow(['Whole', str(areas_white[1:].sum()), str(areas_pial[1:].sum()), str(gray_vols[1:].sum()), str(thick_av), str(thick_stddev)])
        for l in range(1, len(parcel_avs)):
            if parcel_avs[l]>0:
                lab = l + shift
                labname = lut[lab]
                writer.writerow([labname + ' (' + str(lab) + ')', str(areas_white[l]), str(areas_pial[l]), str(gray_vols[l]), str(parcel_avs[l]), str(parcel_stddevs[l])])


#########
# Name of the folder, inside a subject directory, that combining its runs writes to.
COMBINED_RUNS_DIRNAME = 'IS_session'
_RUN_OUTPUT_MARKERS = (os.path.join('mri', 'aseg.auto.mgz'), os.path.join('stats', 'qc.csv'),
                       os.path.join('surf', 'lh.white'), os.path.join('surf', 'rh.white'))


def find_run_outputs(subjectdir):
    """Sorted list of the ``run`` output directories anywhere below `subjectdir`.

    A run output is recognised by its files rather than its name. The combined output
    itself and the copied ``input`` folders are skipped.
    """
    runs = []
    for root, dirs, _ in os.walk(subjectdir):
        dirs[:] = [d for d in dirs if d not in (COMBINED_RUNS_DIRNAME, 'input')]
        if all(os.path.isfile(os.path.join(root, m)) for m in _RUN_OUTPUT_MARKERS):
            runs.append(root)
            dirs[:] = []  # a run's own mri/surf/stats hold nothing more to find
    if not runs:
        raise Exception('No InstantSurfer run outputs (with both hemispheres) found under ' + subjectdir)
    return sorted(runs)


def run_output_name(rundir):
    """Scan name of a run output directory: 'IS_' prefix and any image extension dropped."""
    base = os.path.basename(os.path.normpath(rundir))
    if base.startswith('IS_'):
        base = base[len('IS_'):]
    return strip_image_extension(base)


def read_qc_row(filename):
    """Per-ROI Dice scores from a single scan's qc.csv (read by position, not header)."""
    with open(filename, 'r') as csvfile:
        rows = list(csv.reader(csvfile))
    return np.array([float(v) for v in rows[1][:len(QC_COLUMN_NAMES)]], dtype=np.float32)


def read_icv(filename):
    """The intracranial volume from an aseg.stats.csv, or None if it has none."""
    with open(filename, 'r') as csvfile:
        header, values = list(csv.reader(csvfile))[:2]
    if 'Intracranial_vol' not in header:
        return None
    return float(values[header.index('Intracranial_vol')])


def read_roi_volumes(filename, C, mode='invivo'):
    """Inverse of write_roi_volumes: per-channel volumes, in the order of labels_for_mode.

    Columns are matched by the label number in their '<name> (<label>)' header. The
    labels write_roi_volumes leaves out (background, 24, 99, >= 900) come back as 0.
    """
    with open(filename, 'r') as csvfile:
        header, values = list(csv.reader(csvfile))[:2]
    channel = {int(lab): l for l, lab in enumerate(labels_for_mode(C, mode))}
    vols = np.zeros(len(channel), dtype=np.float32)
    for name, value in zip(header, values):
        match = re.search(r'\((\d+)\)$', name)
        if match is not None:
            vols[channel[int(match.group(1))]] = float(value)
    return vols


def read_mni_affine(filename):
    """Inverse of write_mni_affine: the 4x4 matrix stored in a talairach.xfm."""
    with open(filename, 'r') as f:
        text = f.read()
    body = text.split('Linear_Transform =', 1)[1].replace(';', ' ')
    T = np.eye(4)
    T[:3, :] = np.array([float(v) for v in body.split()[:12]]).reshape(3, 4)
    return T
