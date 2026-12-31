#!/usr/bin/env python3
"""Measure how far a ``session --combine_runs`` output is from a real ``session`` output.

``combine_runs`` rebuilds what the session merge needs from saved ``run`` outputs, so it
only approximates ``session`` (hard instead of soft segmentations, though the ROI
volumes are the mean of the runs' saved soft volumes; a re-blurred registration field;
uint8 synthetic images; surfaces taken back down to the network's resolution). Unlike
compare_outputs.py, which is a pass/fail diff, this reports how big the differences
are, per kind of output. Process the same scans both ways, then:

    python compare_session_combine.py SESSION_DIR COMBINED_DIR
    python compare_session_combine.py SESSION_DIR COMBINED_DIR --data-dir /path/to/data_v1.0

Sections:
  selection        qc.csv / qc.surf.csv rows and which scans entered the volume merge
  aseg.stats.csv   ICV and per-structure volume differences (%)
  label maps       aseg.auto / aseg / aparc+aseg / aparc.a2009s+aseg: voxel agreement, Dice
  surfaces         vertex distances, thickness and predicted-error differences
  surface stats    per-parcel area / grey matter volume / thickness differences (%)
  talairach.xfm    matrix, scale and displacement differences
  talairach.mgz    residual field differences inside the brain
  T1/T2/FLAIR      intensity bias and RMS difference inside the brain
  --data-dir       how far M_mapping @ M_mapping_inv is from the identity, and the
                   surface displacement that round trip causes on the session surfaces
"""

import argparse
import csv
import os
import sys

import numpy as np
import nibabel as nib

LABEL_MAPS = ('aseg.auto.mgz', 'aseg.mgz', 'aparc+aseg.mgz', 'aparc.a2009s+aseg.mgz')
SYNTH_IMAGES = ('T1.mgz', 'T2.mgz', 'FLAIR.mgz')
SURFACES = ('white', 'pial')
ANNOTS = ('aparc.annot', 'aparc.a2009s.annot')
SMALL_STRUCTURE_MM3 = 2000  # structures below this (session) volume are reported as "small"


##########
def section(title):
    print()
    print('=' * 80)
    print(title)
    print('=' * 80)


def paths(root, *parts):
    return os.path.join(root, *parts)


def both_exist(a, b):
    missing = [p for p in (a, b) if not os.path.isfile(p)]
    for p in missing:
        print(f'   (skipped: {p} not found)')
    return not missing


def pct_diff(a, b):
    """(b - a) / a in %, nan where a is 0."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    with np.errstate(divide='ignore', invalid='ignore'):
        return np.where(a != 0, 100.0 * (b - a) / a, np.nan)


def describe(values, unit=''):
    v = np.asarray(values, dtype=np.float64)
    v = v[np.isfinite(v)]
    if v.size == 0:
        return 'n/a'
    return (f'mean {v.mean():.4g}{unit}, median {np.median(v):.4g}{unit}, '
            f'p95 {np.percentile(v, 95):.4g}{unit}, max {v.max():.4g}{unit}')


def read_csv_rows(filename):
    with open(filename, 'r') as f:
        return [row for row in csv.reader(f) if row]


def as_float(text):
    try:
        return float(text)
    except ValueError:
        return np.nan


##########
def compare_selection(sdir, cdir):
    section('Selection (QC tables and scans merged)')
    for name in ('qc.csv', 'qc.surf.csv'):
        a, b = paths(sdir, 'stats', name), paths(cdir, 'stats', name)
        print(f' {name}')
        if not both_exist(a, b):
            continue
        ra = {row[0]: np.array([as_float(v) for v in row[1:]]) for row in read_csv_rows(a)[1:]}
        rb = {row[0]: np.array([as_float(v) for v in row[1:]]) for row in read_csv_rows(b)[1:]}
        for scan in sorted(set(ra) | set(rb)):
            if scan not in ra or scan not in rb:
                print(f'   {scan}: only in {"session" if scan in ra else "combined"}')
                continue
            d = np.abs(ra[scan] - rb[scan]) if ra[scan].shape == rb[scan].shape else None
            if d is None:
                print(f'   {scan}: {ra[scan].size} vs {rb[scan].size} values')
            else:
                print(f'   {scan}: max abs diff {np.nanmax(d) if d.size else 0:.3g}')

    # merge_session writes one <scan>.xfm per scan that entered the volume merge
    def merged_scans(root):
        tdir = paths(root, 'mri', 'transforms')
        if not os.path.isdir(tdir):
            return set()
        return {f[:-4] for f in os.listdir(tdir) if f.endswith('.xfm') and f != 'talairach.xfm'}
    sa, sb = merged_scans(sdir), merged_scans(cdir)
    print(' Scans in the volume merge')
    print(f'   session:  {", ".join(sorted(sa)) or "-"}')
    print(f'   combined: {", ".join(sorted(sb)) or "-"}')
    print(f'   {"same" if sa == sb else "DIFFERENT"}')


##########
def compare_aseg_stats(sdir, cdir, top):
    section('aseg.stats.csv (volumes, combined vs session)')
    a, b = paths(sdir, 'stats', 'aseg.stats.csv'), paths(cdir, 'stats', 'aseg.stats.csv')
    if not both_exist(a, b):
        return
    ha, va = read_csv_rows(a)[:2]
    hb, vb = read_csv_rows(b)[:2]
    da = dict(zip(ha, (as_float(v) for v in va)))
    db = dict(zip(hb, (as_float(v) for v in vb)))
    if 'Intracranial_vol' in da and 'Intracranial_vol' in db:
        print(f' ICV: {da["Intracranial_vol"]:.6g} vs {db["Intracranial_vol"]:.6g} '
              f'({pct_diff(da["Intracranial_vol"], db["Intracranial_vol"]):+.3f}%)')
    names = [n for n in ha if n in db and n != 'Intracranial_vol']
    if not names:
        print('   no structures in common')
        return
    vol_a = np.array([da[n] for n in names])
    vol_b = np.array([db[n] for n in names])
    pct = pct_diff(vol_a, vol_b)
    small = vol_a < SMALL_STRUCTURE_MM3
    print(f' All {len(names)} structures, |diff|:   {describe(np.abs(pct), "%")}')
    print(f' Large (>= {SMALL_STRUCTURE_MM3} mm3, {(~small).sum()}): {describe(np.abs(pct[~small]), "%")}')
    print(f' Small (<  {SMALL_STRUCTURE_MM3} mm3, {small.sum()}): {describe(np.abs(pct[small]), "%")}')
    print(f' Signed bias (mean diff): large {np.nanmean(pct[~small]) if (~small).any() else np.nan:+.3f}%, '
          f'small {np.nanmean(pct[small]) if small.any() else np.nan:+.3f}%')
    print(f' Worst {top}:')
    order = np.argsort(-np.nan_to_num(np.abs(pct), nan=-1))
    for i in order[:top]:
        print(f'   {names[i]:<40s} {vol_a[i]:>12.1f} {vol_b[i]:>12.1f}  {pct[i]:+8.3f}%')


##########
def load_volume(filename):
    img = nib.load(filename)
    return np.asanyarray(img.dataobj), img.affine


def same_grid(shape_a, aff_a, shape_b, aff_b):
    if shape_a != shape_b or not np.allclose(aff_a, aff_b, atol=1e-4):
        print(f'   grids differ (shape {shape_a} vs {shape_b}); voxelwise comparison skipped')
        return False
    return True


def brain_mask(sdir):
    """Non-background voxels of the session's aseg.auto.mgz, or None."""
    f = paths(sdir, 'mri', 'aseg.auto.mgz')
    if not os.path.isfile(f):
        return None
    return load_volume(f)[0] > 0


def compare_label_maps(sdir, cdir, top):
    section('Label maps (voxel agreement and Dice)')
    for name in LABEL_MAPS:
        a, b = paths(sdir, 'mri', name), paths(cdir, 'mri', name)
        print(f' {name}')
        if not both_exist(a, b):
            continue
        la, aff_a = load_volume(a)
        lb, aff_b = load_volume(b)
        if not same_grid(la.shape, aff_a, lb.shape, aff_b):
            continue
        la = la.astype(np.int64).ravel()
        lb = lb.astype(np.int64).ravel()
        fg = (la > 0) | (lb > 0)
        print(f'   voxels differing: {(la[fg] != lb[fg]).sum()} of {fg.sum()} non-background '
              f'({100.0 * (la[fg] != lb[fg]).mean():.3f}%)')
        labels, size_a = np.unique(la[la > 0], return_counts=True)
        sizes_a = dict(zip(labels, size_a))
        labels_b, size_b = np.unique(lb[lb > 0], return_counts=True)
        sizes_b = dict(zip(labels_b, size_b))
        agree = la[(la == lb) & (la > 0)]
        inter = dict(zip(*np.unique(agree, return_counts=True)))
        all_labels = sorted(set(sizes_a) | set(sizes_b))
        dice = np.array([2.0 * inter.get(l, 0) / (sizes_a.get(l, 0) + sizes_b.get(l, 0))
                         for l in all_labels])
        print(f'   Dice over {len(all_labels)} labels: {describe(dice)}')
        print(f'   Worst {top}:')
        for i in np.argsort(dice)[:top]:
            l = all_labels[i]
            print(f'     label {l:>6d}: Dice {dice[i]:.4f} (voxels {sizes_a.get(l, 0)} vs {sizes_b.get(l, 0)})')


##########
def compare_surfaces(sdir, cdir):
    section('Surfaces (combined vs session, per vertex)')
    for hemi in ('lh', 'rh'):
        for kind in SURFACES:
            a, b = paths(sdir, 'surf', f'{hemi}.{kind}'), paths(cdir, 'surf', f'{hemi}.{kind}')
            print(f' {hemi}.{kind}')
            if not both_exist(a, b):
                continue
            va = nib.freesurfer.io.read_geometry(a)[0]
            vb = nib.freesurfer.io.read_geometry(b)[0]
            if va.shape != vb.shape:
                print(f'   vertex counts differ: {va.shape[0]} vs {vb.shape[0]}')
                continue
            print(f'   distance: {describe(np.linalg.norm(va - vb, axis=1), " mm")}')
            print(f'   mean signed shift (x, y, z): {np.round((vb - va).mean(axis=0), 4)} mm')
        for morph in ('thickness', 'white.pred.error', 'pial.pred.error'):
            a, b = paths(sdir, 'surf', f'{hemi}.{morph}'), paths(cdir, 'surf', f'{hemi}.{morph}')
            print(f' {hemi}.{morph}')
            if not both_exist(a, b):
                continue
            ma = nib.freesurfer.io.read_morph_data(a).astype(np.float64)
            mb = nib.freesurfer.io.read_morph_data(b).astype(np.float64)
            if ma.shape != mb.shape:
                print(f'   vertex counts differ: {ma.size} vs {mb.size}')
                continue
            print(f'   session mean {ma.mean():.4f}, combined mean {mb.mean():.4f}, '
                  f'bias {(mb - ma).mean():+.4f} mm')
            print(f'   |diff|: {describe(np.abs(mb - ma), " mm")}')


##########
def compare_surface_stats(sdir, cdir, top):
    section('Surface stats (per parcel, combined vs session, %)')
    for hemi in ('lh', 'rh'):
        for annot in ANNOTS:
            name = f'{hemi}.{annot}.stats.csv'
            a, b = paths(sdir, 'stats', name), paths(cdir, 'stats', name)
            print(f' {name}')
            if not both_exist(a, b):
                continue
            rows_a, rows_b = read_csv_rows(a), read_csv_rows(b)
            header = rows_a[0]
            da = {r[0]: np.array([as_float(v) for v in r[1:]]) for r in rows_a[1:]}
            db = {r[0]: np.array([as_float(v) for v in r[1:]]) for r in rows_b[1:]}
            parcels = [p for p in da if p in db]
            only = (set(da) ^ set(db))
            if only:
                print(f'   {len(only)} parcels present in only one output')
            if 'Whole' in da and 'Whole' in db:
                pct = pct_diff(da['Whole'], db['Whole'])
                print('   Whole: ' + ', '.join(f'{h} {p:+.3f}%' for h, p in zip(header[1:], pct)))
            parcels = [p for p in parcels if p != 'Whole']
            if not parcels:
                continue
            pa = np.stack([da[p] for p in parcels])
            pb = np.stack([db[p] for p in parcels])
            pct = pct_diff(pa, pb)
            for c, col in enumerate(header[1:]):
                print(f'   {col:<22s} |diff|: {describe(np.abs(pct[:, c]), "%")}')
            # Worst parcels by thickness (the measure most sensitive to surface changes)
            c = header.index('Average thickness') - 1 if 'Average thickness' in header else 0
            order = np.argsort(-np.nan_to_num(np.abs(pct[:, c]), nan=-1))
            print(f'   Worst {top} by {header[c + 1].lower()}:')
            for i in order[:top]:
                print(f'     {parcels[i]:<40s} {pa[i, c]:>10.4f} {pb[i, c]:>10.4f}  {pct[i, c]:+8.3f}%')


##########
def read_xfm(filename):
    with open(filename, 'r') as f:
        body = f.read().split('Linear_Transform =', 1)[1].replace(';', ' ')
    T = np.eye(4)
    T[:3, :] = np.array([float(v) for v in body.split()[:12]]).reshape(3, 4)
    return T


def compare_xfm(sdir, cdir):
    section('talairach.xfm (RAS -> MNI)')
    a = paths(sdir, 'mri', 'transforms', 'talairach.xfm')
    b = paths(cdir, 'mri', 'transforms', 'talairach.xfm')
    if not both_exist(a, b):
        return
    Ta, Tb = read_xfm(a), read_xfm(b)
    print(f' max element diff: linear {np.abs(Ta[:3, :3] - Tb[:3, :3]).max():.4g}, '
          f'translation {np.abs(Ta[:3, 3] - Tb[:3, 3]).max():.4g} mm')
    sa, sb = np.cbrt(np.linalg.det(Ta[:3, :3])), np.cbrt(np.linalg.det(Tb[:3, :3]))
    print(f' isotropic scale: {sa:.5f} vs {sb:.5f} ({pct_diff(sa, sb):+.3f}%)')
    g = np.linspace(-80, 80, 9)
    pts = np.stack(np.meshgrid(g, g, g, indexing='ij'), axis=-1).reshape(-1, 3)
    pts = np.c_[pts, np.ones(len(pts))]
    d = np.linalg.norm((pts @ Ta.T - pts @ Tb.T)[:, :3], axis=1)
    print(f' MNI displacement over a +-80 mm cube (around RAS origin): {describe(d, " mm")}')


##########
def compare_field(sdir, cdir, mask):
    section('talairach.mgz (residual field, MNI mm) inside the brain')
    a = paths(sdir, 'mri', 'transforms', 'talairach.mgz')
    b = paths(cdir, 'mri', 'transforms', 'talairach.mgz')
    if not both_exist(a, b):
        return
    fa, aff_a = load_volume(a)
    fb, aff_b = load_volume(b)
    if not same_grid(fa.shape[:3], aff_a, fb.shape[:3], aff_b):
        return
    if mask is None or mask.shape != fa.shape[:3]:
        print('   no usable brain mask (session aseg.auto.mgz); using all voxels')
        mask = np.ones(fa.shape[:3], dtype=bool)
    fa = np.nan_to_num(fa[mask].astype(np.float64))
    fb = np.nan_to_num(fb[mask].astype(np.float64))
    na, nb = np.linalg.norm(fa, axis=-1), np.linalg.norm(fb, axis=-1)
    print(f' |field| session:  {describe(na, " mm")}')
    print(f' |field| combined: {describe(nb, " mm")}')
    print(f' |difference|:     {describe(np.linalg.norm(fa - fb, axis=-1), " mm")}')
    for c, axis in enumerate('xyz'):
        if fa[:, c].std() > 0 and fb[:, c].std() > 0:
            print(f' correlation {axis}: {np.corrcoef(fa[:, c], fb[:, c])[0, 1]:.4f}')


##########
def compare_images(sdir, cdir, mask):
    section('Synthetic images inside the brain (uint8 grey levels)')
    for name in SYNTH_IMAGES:
        a, b = paths(sdir, 'mri', name), paths(cdir, 'mri', name)
        print(f' {name}')
        if not both_exist(a, b):
            continue
        ia, aff_a = load_volume(a)
        ib, aff_b = load_volume(b)
        if not same_grid(ia.shape, aff_a, ib.shape, aff_b):
            continue
        m = mask if (mask is not None and mask.shape == ia.shape) else np.ones(ia.shape, dtype=bool)
        va, vb = ia[m].astype(np.float64), ib[m].astype(np.float64)
        print(f'   session mean {va.mean():.3f}, bias {(vb - va).mean():+.3f}, '
              f'RMS diff {np.sqrt(((vb - va) ** 2).mean()):.3f}, '
              f'voxels differing {100.0 * (va != vb).mean():.2f}%')


##########
def check_mappings(sdir, data_dir):
    section('Surface round trip M_mapping @ M_mapping_inv (needs --data-dir)')
    import scipy.sparse as sp
    for hemi, side in (('lh', 'left'), ('rh', 'right')):
        fm = paths(data_dir, 'np', f'M_mapping_{side}.npz')
        fi = paths(data_dir, 'np', f'M_mapping_{side}_inv.npz')
        if not both_exist(fm, fi):
            continue
        M, Minv = sp.load_npz(fm).tocsr(), sp.load_npz(fi).tocsr()
        D = (M @ Minv - sp.identity(M.shape[0], format='csr')).tocsr()
        print(f' {side}: M {M.shape}, M_inv {Minv.shape}, max|M @ M_inv - I| = '
              f'{np.abs(D.data).max() if D.nnz else 0.0:.3g}')
        # The session's own surfaces are M_inv @ (low-res); combine_runs sees exactly
        # this surface go through M and back up, so this is its round-trip error.
        for kind in SURFACES:
            f = paths(sdir, 'surf', f'{hemi}.{kind}')
            if not os.path.isfile(f):
                continue
            v = nib.freesurfer.io.read_geometry(f)[0].astype(np.float64)
            if v.shape[0] != Minv.shape[0]:
                print(f'   {hemi}.{kind}: {v.shape[0]} vertices, mapping expects {Minv.shape[0]}')
                continue
            d = np.linalg.norm(Minv @ (M @ v) - v, axis=1)
            print(f'   {hemi}.{kind} displacement after the round trip: {describe(d, " mm")}')


##########
def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('session', help='output of "instantsurfer session"')
    ap.add_argument('combined', help='output of "instantsurfer session --combine_runs" (IS_session)')
    ap.add_argument('--data-dir', default=None,
                    help='InstantSurfer data dir, to check the surface mapping round trip')
    ap.add_argument('--top', type=int, default=10, help='how many worst items to list (default 10)')
    args = ap.parse_args()

    for d in (args.session, args.combined):
        if not os.path.isdir(d):
            ap.error(f'{d} is not a directory')

    print(f'session:  {args.session}')
    print(f'combined: {args.combined}')
    mask = brain_mask(args.session)
    compare_selection(args.session, args.combined)
    compare_aseg_stats(args.session, args.combined, args.top)
    compare_label_maps(args.session, args.combined, args.top)
    compare_surfaces(args.session, args.combined)
    compare_surface_stats(args.session, args.combined, args.top)
    compare_xfm(args.session, args.combined)
    compare_field(args.session, args.combined, mask)
    compare_images(args.session, args.combined, mask)
    if args.data_dir is not None:
        check_mappings(args.session, args.data_dir)
    return 0


if __name__ == '__main__':
    sys.exit(main())
