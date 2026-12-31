#!/usr/bin/env python3
"""Diff two InstantSurfer output trees, file by file.

Used to check that a refactor did not change the numbers. Run the pipeline before and
after, point this at the two output directories, and it reports any file that is
missing, extra, or numerically different.

    python compare_outputs.py base_run/ new_run/
    python compare_outputs.py base_session/ new_session/ --rtol 1e-6

Comparisons by kind:
  *.mgz/*.mgh/*.nii/*.nii.gz  voxel data (np.allclose) and the affine
  lh./rh. white, pial          FreeSurfer geometry: vertices and faces
  lh./rh. thickness, curv, ... FreeSurfer morph data
  *.csv                        parsed cell by cell; numbers compared with a tolerance
  *.xfm                        parsed as numbers
  everything else              byte comparison

Log files are skipped by default: they carry wall-clock timings that differ between
any two runs. Pass --logs to include them.
"""

import argparse
import os
import sys

import numpy as np
import nibabel as nib

VOLUME_EXT = ('.mgz', '.mgh', '.nii', '.nii.gz')
GEOMETRY_SUFFIX = ('.white', '.pial', '.inflated', '.sphere', '.sphere.reg')
MORPH_SUFFIX = ('.thickness', '.curv', '.curv.pial', '.white.pred.error', '.pial.pred.error',
                '.sulc', '.area')


def rel_paths(root, include_logs):
    """Every regular file under `root`, as paths relative to it. Symlinks are skipped."""
    out = set()
    for dirpath, _dirnames, filenames in os.walk(root):
        for name in filenames:
            full = os.path.join(dirpath, name)
            if os.path.islink(full):
                continue  # the fsaverage label/sphere links point outside the tree
            rel = os.path.relpath(full, root)
            if not include_logs and rel.endswith('.log'):
                continue
            out.add(rel)
    return out


def compare_arrays(a, b, rtol, atol, label):
    a = np.asarray(a)
    b = np.asarray(b)
    if a.shape != b.shape:
        return f'{label}: shape {a.shape} vs {b.shape}'
    if a.dtype.kind in 'fc' or b.dtype.kind in 'fc':
        a = a.astype(np.float64)
        b = b.astype(np.float64)
        both_nan = np.isnan(a) & np.isnan(b)
        close = np.isclose(a, b, rtol=rtol, atol=atol) | both_nan
        if close.all():
            return None
        diff = np.abs(a - b)[~close]
        return (f'{label}: {(~close).sum()} of {a.size} values differ, '
                f'max abs diff {diff.max():.6g}')
    if not np.array_equal(a, b):
        n = int((a != b).sum())
        return f'{label}: {n} of {a.size} values differ'
    return None


def compare_volume(pa, pb, rtol, atol):
    ia, ib = nib.load(pa), nib.load(pb)
    problems = []
    p = compare_arrays(ia.get_fdata(), ib.get_fdata(), rtol, atol, 'voxels')
    if p:
        problems.append(p)
    p = compare_arrays(ia.affine, ib.affine, rtol, atol, 'affine')
    if p:
        problems.append(p)
    return problems


def compare_geometry(pa, pb, rtol, atol):
    va, fa = nib.freesurfer.io.read_geometry(pa)
    vb, fb = nib.freesurfer.io.read_geometry(pb)
    return [p for p in (compare_arrays(va, vb, rtol, atol, 'vertices'),
                        compare_arrays(fa, fb, rtol, atol, 'faces')) if p]


def compare_morph(pa, pb, rtol, atol):
    a = nib.freesurfer.io.read_morph_data(pa)
    b = nib.freesurfer.io.read_morph_data(pb)
    p = compare_arrays(a, b, rtol, atol, 'values')
    return [p] if p else []


def as_number(text):
    try:
        return float(text)
    except ValueError:
        return None


def compare_text_cells(pa, pb, rtol, atol, split):
    """Compare two text files cell by cell, numerically where both cells parse."""
    with open(pa) as f:
        rows_a = [split(line) for line in f]
    with open(pb) as f:
        rows_b = [split(line) for line in f]
    if len(rows_a) != len(rows_b):
        return [f'{len(rows_a)} rows vs {len(rows_b)}']
    problems = []
    for r, (ra, rb) in enumerate(zip(rows_a, rows_b), start=1):
        if len(ra) != len(rb):
            problems.append(f'row {r}: {len(ra)} fields vs {len(rb)}')
            continue
        for c, (ca, cb) in enumerate(zip(ra, rb), start=1):
            if ca == cb:
                continue
            na, nb = as_number(ca), as_number(cb)
            if na is None or nb is None:
                problems.append(f'row {r} col {c}: {ca!r} vs {cb!r}')
            elif np.isnan(na) and np.isnan(nb):
                continue
            elif not np.isclose(na, nb, rtol=rtol, atol=atol):
                problems.append(f'row {r} col {c}: {na:.10g} vs {nb:.10g}')
    return problems


def compare_file(rel, pa, pb, rtol, atol):
    try:
        if rel.endswith(VOLUME_EXT):
            return compare_volume(pa, pb, rtol, atol)
        base = os.path.basename(rel)
        if base.endswith(MORPH_SUFFIX):
            return compare_morph(pa, pb, rtol, atol)
        if base.endswith(GEOMETRY_SUFFIX):
            return compare_geometry(pa, pb, rtol, atol)
        if rel.endswith('.csv'):
            import csv as _csv
            return compare_text_cells(pa, pb, rtol, atol,
                                      lambda line: next(_csv.reader([line]), []))
        if rel.endswith('.xfm'):
            return compare_text_cells(pa, pb, rtol, atol, lambda line: line.replace(';', '').split())
        with open(pa, 'rb') as f:
            ba = f.read()
        with open(pb, 'rb') as f:
            bb = f.read()
        return [] if ba == bb else ['bytes differ']
    except Exception as e:  # a malformed or truncated output is itself a finding
        return [f'comparison failed: {type(e).__name__}: {e}']


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('baseline')
    ap.add_argument('candidate')
    ap.add_argument('--rtol', type=float, default=0.0,
                    help='relative tolerance (default 0: require exact equality)')
    ap.add_argument('--atol', type=float, default=0.0, help='absolute tolerance (default 0)')
    ap.add_argument('--logs', action='store_true', help='also compare *.log files')
    ap.add_argument('-v', '--verbose', action='store_true', help='list files that matched')
    args = ap.parse_args()

    a_files = rel_paths(args.baseline, args.logs)
    b_files = rel_paths(args.candidate, args.logs)

    missing = sorted(a_files - b_files)
    extra = sorted(b_files - a_files)
    shared = sorted(a_files & b_files)

    for rel in missing:
        print(f'MISSING  {rel}')
    for rel in extra:
        print(f'EXTRA    {rel}')

    differing = 0
    for rel in shared:
        problems = compare_file(rel, os.path.join(args.baseline, rel),
                                os.path.join(args.candidate, rel), args.rtol, args.atol)
        if problems:
            differing += 1
            print(f'DIFFERS  {rel}')
            for p in problems:
                print(f'           {p}')
        elif args.verbose:
            print(f'ok       {rel}')

    print()
    print(f'{len(shared)} files compared, {differing} differ, '
          f'{len(missing)} missing, {len(extra)} extra')
    return 1 if (differing or missing or extra) else 0


if __name__ == '__main__':
    sys.exit(main())
