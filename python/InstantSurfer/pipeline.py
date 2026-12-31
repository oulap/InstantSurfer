"""Shared stages of the InstantSurfer pipeline.

Both entry points in ``inference.py`` -- ``run`` (one output per scan) and
``run_session`` (several scans of one session merged into a single output) -- do the
same work per scan and write the same set of output files. This module holds that work
once:

    process_scan()      read -> volumetric CNN -> postprocessing -> atlas fit -> QC net
                        -> surface net, for a single input scan
    finalize_outputs()  thickness/curvature -> voxelized parcellation -> areas/volumes
                        -> stats files -> asynchronous write of volumes and surfaces
    SessionSelector     best-three-by-QC bookkeeping for the session merge
    merge_session()     surface + volume merge of the selected scans -> finalize_outputs
    load_run_output()   rebuilds a scan namespace from a finished run's files, so
                        ``combine_runs`` can feed the same selection and merge

``finalize_outputs`` is driven by a scan-shaped namespace: ``run`` hands it the one
``process_scan`` produced, and ``run_session`` hands it a namespace it assembles from
the merged estimates. The session case is just "both hemispheres present, ``aff`` is
identity and ``idx_t`` is zero", because its merged grid is built so that voxel
coordinates equal RAS coordinates.

Import this module only *after* ``inference.setup_torch`` has run, so that the device
and thread configuration is in place before torch is pulled in.
"""

import gc
import os
import threading
import time
import traceback
from types import SimpleNamespace

import nibabel as nib
import numpy as np
import torch
from torch.nn.functional import softmax

from InstantSurfer.utils import (write_roi_volumes, write_mni_affine, write_surf_stats,
                                 print_to_screen_and_file, maybe_empty_cache, write_qc_table,
                                 link_fsaverage_files, read_qc_row, read_icv, read_mni_affine,
                                 read_roi_volumes,
                                 SURF_QC_COLUMN_NAME)
from InstantSurfer.image_utils import (MRIread, preprocess_input, organize_pred, postprocess_volumes,
                                       fit_transforms, propagate_labels_nn, compute_brain_masks,
                                       prepare_volumes_for_writing, fast_linear_interp_3D_torch,
                                       prepare_geometry_for_writing, prepare_morph_for_writing, async_write)
from InstantSurfer.mesh_utils import (compute_thickness_and_curvature, paint_cortical_labels_vol,
                                      label_areas, ribbon_volume_per_label)
from InstantSurfer.surf_utils import (prepare_initial_surfaces, gather_surf_results, thickness_stats,
                                      errors_to_weights, weighted_rigid_alignment,
                                      align_and_average_brain_surfaces)


##########
class StageTimer:
    """Elapsed-time reporting for the pipeline stages.

    ``lap`` prints the time since the previous lap; ``total`` the time since the timer
    was created.
    """

    def __init__(self, logfile=None):
        self.logfile = logfile
        self.start = self.last = time.time()

    def lap(self, message):
        now = time.time()
        print_to_screen_and_file(self.logfile, f"   {message}, took: {(now - self.last):.4f} seconds")
        self.last = now
        return now

    def total(self):
        return time.time() - self.start


##########
def write_log_header(logfile, version, device, mode, threads, extra_lines=()):
    """Start a fresh log file with the run's configuration."""
    with open(logfile, "w", encoding="utf-8") as f:
        print('InstantSurfer version: ' + version, file=f)
        print('Working on device: ' + device, file=f)
        print('Anatomy mode is: ' + mode, file=f)
        print('Number of CPU threads is: ' + str(threads), file=f)
        for line in extra_lines:
            print(line, file=f)
        print('The time is: ' + time.strftime("%Y-%m-%d %H:%M:%S", time.localtime()), file=f)


##########
# Fields holding the large per-scan tensors, released once their contents have been
# converted to the numpy payloads the writer thread takes.
# 'lw_vox'/'lp_vox'/'rw_vox'/'rp_vox' are views into 'pred_surf' (see
# surf_utils.gather_surf_results), so dropping pred_surf alone frees nothing while they
# survive. 'seg' is the 56-channel soft segmentation and by far the largest of these;
# only the session merge reads it, and it nulls it by hand before it gets here.
_SCAN_TENSOR_FIELDS = ('im', 'im_orig', 'seg', 'seg_discrete', 'seg_parcs', 'reg', 'T1', 'T2', 'FLAIR',
                       'FIELD', 'S', 'M', 'Mdilated', 'Mcereb',
                       'pred_surf', 'pred_err_surf', 'lw_vox', 'lp_vox', 'rw_vox', 'rp_vox',
                       'lw', 'lp', 'rw', 'rp',
                       'l_curv', 'r_curv', 'l_curv_pial', 'r_curv_pial')


def release_scan_tensors(scan):
    """Drop the big tensors from a scan namespace and hand the memory back to the GPU.

    These are cleared on the namespace rather than on local names so the caller's
    reference goes away too -- otherwise nothing is actually freed.
    """
    for field in _SCAN_TENSOR_FIELDS:
        if hasattr(scan, field):
            setattr(scan, field, None)
    torch.cuda.empty_cache()


def release_failed_scan(scan, exc):
    """Hand back everything a failed scan was holding, and report what is left.

    `scan` is None whenever the failure happened inside `process_scan`, which is where
    the whole working set lives -- so clearing the namespace is not enough, and for the
    empty-segmentation error it does nothing at all. The traceback still pins that
    frame's locals, which at the raise site include the CNN's nine output heads and the
    backbone feature pyramid, the largest allocations in the scan; they have to be
    cleared by hand *before* emptying the cache, or the cache has nothing to give back.
    ``traceback.clear_frames`` skips the caller's still-executing frame for us.

    Unlike the success path this always empties the cache: ``maybe_empty_cache`` is a
    no-op under expandable_segments, and after a failure the sync is worth it to start
    the next scan from a known state. Returns reserved GB afterwards, for the log.
    """
    if scan is not None:
        release_scan_tensors(scan)
    if exc is not None:
        traceback.clear_frames(exc.__traceback__)
    gc.collect()
    if not torch.cuda.is_available():
        return None
    torch.cuda.empty_cache()
    return torch.cuda.memory_reserved() / 1024 ** 3


##########
def process_scan(path, R, mode, device, timer):
    """Run one input scan through the volumetric and surface networks.

    Returns a namespace with the images, segmentations, transforms and per-hemisphere
    surfaces that `finalize_outputs` and the session merge both consume. Surface fields
    are None for a hemisphere the mode does not reconstruct.
    """
    C = R.C

    # First, read and reorient the input image
    im_orig, aff_orig = MRIread(path, im_only=False, dtype='float')
    im, aff, S, idx = preprocess_input(im_orig, aff_orig, device)
    timer.lap("Read, resampled, and padded input image")

    # Now we put data through the CNN
    with torch.amp.autocast('cuda'):
        pred, features = R.vol_nets.ssynth_inference(S[None, None, ...], return_features=True)
    reg, T1, T2, FLAIR, seg, seg_discrete = organize_pred(pred, idx, im.shape, mode)
    timer.lap("Volumetric CNN")

    # Do some postprocessing of the volumetric output
    M, Mdilated, Mcereb, seg, vols, T1, T2, FLAIR = postprocess_volumes(seg, seg_discrete, T1, T2, FLAIR, mode)
    timer.lap("Postprocessing and ROI volume computation")

    # Fit transform to MNI space
    Mcsf = (seg_discrete == 24) if mode == 'invivo' else None
    mni_affine, mni_affine_cereb, FIELD, icv = fit_transforms(reg, aff, M, Mdilated, Mcereb, Mcsf)
    timer.lap("Fitted atlas transforms")

    # Now, Benjamin's QC network
    with torch.amp.autocast('cuda'):
        pred_qc = R.vol_nets.qc_inference(seg_discrete, mode, aff, mni_affine)
    timer.lap("Ran auto QC network")
    if not torch.any(pred_qc > 0):
        print_to_screen_and_file(
            timer.logfile,
            "   WARNING: no brain tissue was detected in the segmentation for this "
            "scan; QC score set to 0. Check the input scan (contrast, orientation, "
            "field of view, quality).")
        raise RuntimeError(
            "No brain tissue detected in the segmentation for this scan; the fitted "
            "atlas affine is degenerate, so surface initialization cannot proceed.")

    # Now, the surface part
    # Prepare initial surfaces, prepare feature vector, and predict
    aff_t, idx_t, init_lw, init_lp, init_rw, init_rp = prepare_initial_surfaces(
        aff, idx, mode, mni_affine_cereb, R.FSavVleftW, R.FSavVleftP, R.FSavVrightW, R.FSavVrightP)
    seg_feats = softmax(pred['seg'], dim=1)
    # Clone the two cortex channels out, then drop the other 54 and the head they came
    # from. Both were previously alive until this function returned; releasing them here
    # takes ~3.5 GB off the concat below, which is the largest allocation in the scan.
    lct_feat = seg_feats[:, C.lctind:C.lctind + 1].clone()
    rct_feat = seg_feats[:, C.rctind:C.rctind + 1].clone()
    del seg_feats
    del pred['seg']  # organize_pred already took everything else needed from it
    features = torch.cat([features, pred['reg'],
                          pred['LP'].clamp(-C.max_surf_distance, C.max_surf_distance) / C.max_surf_distance,
                          pred['RP'].clamp(-C.max_surf_distance, C.max_surf_distance) / C.max_surf_distance,
                          pred['LW'].clamp(-C.max_surf_distance, C.max_surf_distance) / C.max_surf_distance,
                          pred['RW'].clamp(-C.max_surf_distance, C.max_surf_distance) / C.max_surf_distance,
                          lct_feat, rct_feat], dim=1)
    # Nothing below reads pred again, so the four distance heads can go too, before the
    # adaptor and the surface network run. 'reg'/'T1'/'T2'/'FLAIR' are views into their
    # own heads and stay alive through the namespace returned below, as intended.
    del pred, lct_feat, rct_feat
    # The adaptor stem is stepped through by hand, freeing each intermediate as soon as
    # the next one exists; running it in one go does not fit in memory.
    with torch.amp.autocast('cuda'):
        first_layer_features_1 = R.surf_model.adaptor.stem_layer_1(features)
        del features
        maybe_empty_cache()
        first_layer_features_2 = R.surf_model.adaptor.stem_layer_2(first_layer_features_1)
        del first_layer_features_1
        maybe_empty_cache()
        adapted_features = R.surf_model.adapt(first_layer_features_2)
        del first_layer_features_2
        maybe_empty_cache()
    for a in range(len(adapted_features)):
        adapted_features[a] = adapted_features[a].to(torch.float32)
    pred_surf, pred_err_surf = R.surf_model(adapted_features, init_lw, init_lp, init_rw, init_rp)
    # SurfaceNetwork keeps no references to its inputs, so this really frees.
    del adapted_features
    maybe_empty_cache()

    # Now collect the results
    lw_vox, lp_vox, lw, lp, lw_np, lp_np, lw_pred_err_np, lp_pred_err_np, _, \
        rw_vox, rp_vox, rw, rp, rw_np, rp_np, rw_pred_err_np, rp_pred_err_np = \
            gather_surf_results(pred_surf, pred_err_surf, idx_t, aff_t, R.nv,
                                init_lw is None, init_rw is None, R.M_mapping_left_inv, R.M_mapping_right_inv)
    timer.lap("Ran surface network")

    return SimpleNamespace(
        im_orig=im_orig, aff_orig=aff_orig, im=im, aff=aff, S=S, idx=idx, idx_t=idx_t, aff_t=aff_t,
        reg=reg, T1=T1, T2=T2, FLAIR=FLAIR, seg=seg, seg_discrete=seg_discrete,
        M=M, Mdilated=Mdilated, Mcereb=Mcereb, vols=vols, icv=icv,
        mni_affine=mni_affine, mni_affine_cereb=mni_affine_cereb, FIELD=FIELD,
        pred_qc=pred_qc, pred_surf=pred_surf, pred_err_surf=pred_err_surf,
        has_left=init_lw is not None, has_right=init_rw is not None,
        lw_vox=lw_vox, lp_vox=lp_vox, lw=lw, lp=lp, lw_np=lw_np, lp_np=lp_np,
        lw_pred_err_np=lw_pred_err_np, lp_pred_err_np=lp_pred_err_np,
        rw_vox=rw_vox, rp_vox=rp_vox, rw=rw, rp=rp, rw_np=rw_np, rp_np=rp_np,
        rw_pred_err_np=rw_pred_err_np, rp_pred_err_np=rp_pred_err_np,
    )


##########
def finalize_outputs(R, mode, dirs, scan, logfile, timer, previous_writer=None):
    """Derive the surface morphometry and parcellations, write every output file.

    Returns the still-running writer thread; the caller decides when to join it. A
    `previous_writer` from an earlier scan is joined as late as possible, so it keeps
    overlapping this scan's work. The scan's large tensors are released before the
    thread starts, so the caller must not read them afterwards.
    """
    mri_dir, surf_dir, stats_dir, transform_dir = dirs
    FSavT, FSlut = R.FSavT, R.FSlut

    # Computing thickness and curvature
    l_thick = l_curv = l_curv_pial = l_curv_np = l_curv_pial_np = lw_up_np = lp_up_np = None
    l_thick_av = l_thick_stddev = thick_avs_lh = thick_stddevs_lh = None
    r_thick = r_curv = r_curv_pial = r_curv_np = r_curv_pial_np = rw_up_np = rp_up_np = None
    r_thick_av = r_thick_stddev = thick_avs_rh = thick_stddevs_rh = None
    if scan.has_left:
        l_thick, l_curv, l_curv_pial, l_curv_np, l_curv_pial_np, lw_up_np, lp_up_np = \
            compute_thickness_and_curvature(scan.lw, scan.lp, scan.lw_np, scan.lp_np, FSavT,
                                            R.M_mapping_left_inv, R.FSavTleftTorch,
                                            R.smoothing_operator_left, R.k_ring_left)
        l_thick_av, l_thick_stddev, thick_avs_lh, thick_stddevs_lh = \
            thickness_stats(l_thick, R.FSav_l_annots_full_np)
    if scan.has_right:
        r_thick, r_curv, r_curv_pial, r_curv_np, r_curv_pial_np, rw_up_np, rp_up_np = \
            compute_thickness_and_curvature(scan.rw, scan.rp, scan.rw_np, scan.rp_np, FSavT,
                                            R.M_mapping_right_inv, R.FSavTrightTorch,
                                            R.smoothing_operator_right, R.k_ring_right)
        r_thick_av, r_thick_stddev, thick_avs_rh, thick_stddevs_rh = \
            thickness_stats(r_thick, R.FSav_r_annots_full_np)
    scan.l_curv, scan.l_curv_pial = l_curv, l_curv_pial
    scan.r_curv, scan.r_curv_pial = r_curv, r_curv_pial
    timer.lap("Computed thickness and curvature")

    # Now we compute the cortical ribbon, aparc+aseg, areas
    # First inpaint the cortex and then paint the new ribbon on top
    seg_discrete = scan.seg_discrete
    seg_parcs = [(propagate_labels_nn(seg_discrete, (seg_discrete == 3) | (seg_discrete == 42))).clone()
                 for _ in range(len(R.FSav_l_annots))]
    if scan.has_left:
        seg_parcs = paint_cortical_labels_vol(seg_discrete == 3, scan.lw_vox, scan.lp_vox, scan.idx_t, FSavT,
                                              R.FSav_l_annots, seg_parcs, R.annot_label_shifts_left, 2)
    if scan.has_right:
        seg_parcs = paint_cortical_labels_vol(seg_discrete == 42, scan.rw_vox, scan.rp_vox, scan.idx_t, FSavT,
                                              R.FSav_r_annots, seg_parcs, R.annot_label_shifts_right, 41)
    for p in range(len(seg_parcs)):
        seg_parcs[p][seg_parcs[p] < 0] = 0
        if mode != 'invivo':
            seg_parcs[p][seg_parcs[p] == 24] = 0
    scan.seg_parcs = seg_parcs
    timer.lap("Computed voxelized parcellations")

    # Now the areas and volumes
    areas_white_lh = areas_pial_lh = cortical_gray_vols_lh = None
    areas_white_rh = areas_pial_rh = cortical_gray_vols_rh = None
    if scan.has_left:
        areas_white_lh = label_areas(scan.lw, FSavT, R.FSav_l_annots)
        areas_pial_lh = label_areas(scan.lp, FSavT, R.FSav_l_annots)
        cortical_gray_vols_lh = ribbon_volume_per_label(scan.lw, scan.lp, FSavT, R.FSav_l_annots)
    if scan.has_right:
        areas_white_rh = label_areas(scan.rw, FSavT, R.FSav_r_annots)
        areas_pial_rh = label_areas(scan.rp, FSavT, R.FSav_r_annots)
        cortical_gray_vols_rh = ribbon_volume_per_label(scan.rw, scan.rp, FSavT, R.FSav_r_annots)
    timer.lap("Computed areas and volumes")

    # Write all these stats to disk
    write_roi_volumes(scan.vols, os.path.join(stats_dir, 'aseg.stats.csv'), mode, FSlut, R.C, scan.icv)
    write_mni_affine(scan.mni_affine, os.path.join(transform_dir, 'talairach.xfm'))
    if scan.has_left:
        for p in range(len(R.annot_list)):
            write_surf_stats(areas_white_lh[p].detach().cpu().numpy(), areas_pial_lh[p].detach().cpu().numpy(),
                             cortical_gray_vols_lh[p].detach().cpu().numpy(), l_thick_av, l_thick_stddev,
                             thick_avs_lh[p], thick_stddevs_lh[p], R.annot_label_shifts_left[p], FSlut,
                             os.path.join(stats_dir, 'lh.' + R.annot_list[p] + '.stats.csv'))
    if scan.has_right:
        for p in range(len(R.annot_list)):
            write_surf_stats(areas_white_rh[p].detach().cpu().numpy(), areas_pial_rh[p].detach().cpu().numpy(),
                             cortical_gray_vols_rh[p].detach().cpu().numpy(), r_thick_av, r_thick_stddev,
                             thick_avs_rh[p], thick_stddevs_rh[p], R.annot_label_shifts_right[p], FSlut,
                             os.path.join(stats_dir, 'rh.' + R.annot_list[p] + '.stats.csv'))

    # Finally, write volume and surface files (asynchronous)
    vol_data, vol_dtypes, vol_files = prepare_volumes_for_writing(
        mri_dir, transform_dir, scan.im, seg_discrete, scan.T1, scan.T2, scan.FLAIR, scan.FIELD,
        seg_parcs, R.annot_list, R.annot_label_shifts_left, R.annot_label_shifts_right)
    geometry_data, geometry_files, morph_data, morph_files = [], [], [], []
    if scan.has_left:
        data, files = prepare_geometry_for_writing(surf_dir, 'lh', lw_up_np, lp_up_np)
        geometry_data += data; geometry_files += files
        data, files = prepare_morph_for_writing(surf_dir, 'lh', l_thick, l_curv_np, l_curv_pial_np,
                                                scan.lw_pred_err_np, scan.lp_pred_err_np)
        morph_data += data; morph_files += files
    if scan.has_right:
        data, files = prepare_geometry_for_writing(surf_dir, 'rh', rw_up_np, rp_up_np)
        geometry_data += data; geometry_files += files
        data, files = prepare_morph_for_writing(surf_dir, 'rh', r_thick, r_curv_np, r_curv_pial_np,
                                                scan.rw_pred_err_np, scan.rp_pred_err_np)
        morph_data += data; morph_files += files

    # Everything the writer needs is a numpy array by now, so the tensors can go. The
    # local aliases have to be dropped as well, or they keep the tensors alive.
    aff = scan.aff
    seg_discrete = seg_parcs = None
    release_scan_tensors(scan)

    timer.lap("Writing stat files, final conversions")
    print_to_screen_and_file(logfile, '   Launching separate thread for writing output volumes and surfaces')
    R.info['cras'][:] = 0
    if previous_writer is not None:
        previous_writer.join()
    writer_thread = threading.Thread(
        target=async_write,
        args=(vol_data, vol_dtypes, vol_files, aff, geometry_data, geometry_files, R.FSavTleft,
              R.info, morph_data, morph_files, logfile))
    writer_thread.start()
    return writer_thread


##########
def peak_cpu_memory_gb():
    """Peak resident set size of this process, in GB."""
    import resource
    import sys
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak / ((1024 ** 3) if (sys.platform == "darwin") else (1024 ** 2))


##########
def peak_gpu_memory_gb(device):
    """Peak (allocated, reserved) GPU memory since the last reset, or None on CPU.

    Reserved is what the caching allocator holds from the driver, and it is the number
    that actually has to fit on the card. Allocated alone is blind to fragmentation: it
    can look perfectly flat across a run while reserved climbs towards an OOM.
    """
    if device != 'cuda':
        return None
    return (torch.cuda.max_memory_allocated() / 1024 ** 3,
            torch.cuda.max_memory_reserved() / 1024 ** 3)


##########
def ras_bounds(M, aff, device):
    """Min and max RAS coordinates of the voxels set in brain mask `M`."""
    vox_coords = torch.nonzero(M, as_tuple=False)
    ras_coords = (torch.tensor(aff, device=device, dtype=torch.float32) @ torch.cat(
        [vox_coords, torch.ones_like(vox_coords[:, 0:1])], dim=1).T.to(torch.float32))
    return torch.min(ras_coords, dim=1).values[:-1], torch.max(ras_coords, dim=1).values[:-1]


##########
def merged_scan_namespace(R, device, lw, lp, rw, rp, lw_err, lp_err, rw_err, rp_err,
                          seg_av, T1av, T2av, FLAIRav, reg_av, icv, vols=None):
    """Assemble a scan-shaped namespace from the merged session estimates.

    The merged grid is built so that voxel coordinates equal RAS coordinates, which is
    why the affine is the identity and the padding offset is zero. `vols` overrides the
    ROI volumes, which are otherwise summed off `seg_av`.
    """
    seg_discrete = torch.tensor(R.C.label_list_segmentation_whole_freesurfer,
                                device=device)[torch.argmax(seg_av, 0)]

    # Subcortical volumes, straight off the merged soft segmentation
    if vols is None:
        vols = torch.zeros(seg_av.shape[0], device=device, dtype=torch.float32)
        for l in range(1, seg_av.shape[0]):
            vols[l] = torch.sum(seg_av[l].to(torch.float32))
        vols = vols.detach().cpu().numpy()

    M, Mdilated, Mcereb = compute_brain_masks(seg_discrete)
    mni_affine, mni_affine_cereb, FIELD, _ = fit_transforms(reg_av, np.eye(4), M, Mdilated, Mcereb, None)

    # Errors come off the merge at the downsampled resolution the network works at;
    # upsample them the way gather_surf_results does for the per-scan ones.
    def up(mapping_inv, err):
        return mapping_inv @ err.detach().cpu().numpy()

    return SimpleNamespace(
        im=None, aff=np.eye(4), idx_t=torch.zeros(3, device=device, dtype=torch.float32),
        T1=T1av, T2=T2av, FLAIR=FLAIRav, seg_discrete=seg_discrete,
        M=M, Mdilated=Mdilated, Mcereb=Mcereb, vols=vols, icv=icv,
        mni_affine=mni_affine, mni_affine_cereb=mni_affine_cereb, FIELD=FIELD,
        has_left=True, has_right=True,
        lw=lw, lp=lp, rw=rw, rp=rp, lw_vox=lw, lp_vox=lp, rw_vox=rw, rp_vox=rp,
        lw_np=lw.detach().cpu().numpy(), lp_np=lp.detach().cpu().numpy(),
        rw_np=rw.detach().cpu().numpy(), rp_np=rp.detach().cpu().numpy(),
        lw_pred_err_np=up(R.M_mapping_left_inv, lw_err), lp_pred_err_np=up(R.M_mapping_left_inv, lp_err),
        rw_pred_err_np=up(R.M_mapping_right_inv, rw_err), rp_pred_err_np=up(R.M_mapping_right_inv, rp_err),
    )


##########
# Session QC thresholds: a scan's volumetric results are only merged if its mean Dice QC
# reaches MIN_QC_SCORE, and the merge refuses to run unless at least one scan's mean
# predicted surface error is under MAX_SURF_ERR (mm).
MAX_SURF_ERR = 1.25
MIN_QC_SCORE = 0.65


class SessionSelector:
    """Picks the best three scans of a session, separately for volumes and surfaces.

    ``offer`` takes one scan-shaped namespace at a time: the one ``process_scan``
    produced, or the one ``load_run_output`` rebuilds from a finished run. Besides the
    selection it tracks the RAS extent of every brain mask (the merged grid has to hold
    them all) and the QC table rows. ``merge_session`` consumes it.

    ``seg`` is normally the soft segmentation (channels first). A 3D volume of channel
    indices is also accepted and is one-hot encoded at merge time; that keeps rebuilt
    run outputs ~200x smaller on the host until they are needed. Volumes summed off
    those one-hots would be hard-label counts, so a rebuilt run also carries the soft
    ROI volumes it saved (``run_vols``), and the merge averages those instead.
    """

    def __init__(self, device):
        self.qc_names = []
        self.qc_scores = []
        self.qc_scores_surf = []
        self.top_three_vol_scores = np.zeros(3)
        self.top_three_vol_data = [None, None, None]
        self.top_three_vol_data_coords = [None, None, None]
        self.top_three_icvs = np.zeros(3)
        self.top_three_run_vols = [None, None, None]
        self.top_three_surf_scores = 1000.0 * np.ones(3)
        self.top_three_surf_data = [None, None, None]
        self.ras_bounds_min = 10000 + torch.zeros(3, device=device, dtype=torch.float32)
        self.ras_bounds_max = -10000 + torch.zeros(3, device=device, dtype=torch.float32)

    def offer(self, name, scan, logfile, device):
        # Track the RAS extent of every brain mask; the merged grid has to hold them all
        lo, hi = ras_bounds(scan.M, scan.aff, device)
        self.ras_bounds_min = torch.minimum(self.ras_bounds_min, lo)
        self.ras_bounds_max = torch.maximum(self.ras_bounds_max, hi)

        self.qc_scores.append(scan.pred_qc.detach().cpu().numpy())
        self.qc_names.append(name)

        # Now we decide whether to keep these outputs
        qc = scan.pred_qc.mean().detach().cpu().numpy()
        print_to_screen_and_file(logfile, '   Minimum Dice QC score across ROIs:  ' + str(qc))
        if qc < MIN_QC_SCORE:
            qc = 0
            print_to_screen_and_file(logfile, '      This score does not meet the minimum, which is ' + str(MIN_QC_SCORE))
        slot = np.argmin(self.top_three_vol_scores)
        if qc > self.top_three_vol_scores[slot]:
            print_to_screen_and_file(logfile, '   This scan was temporarily selected to contribute towards the volumetric results')
            # Let go of whatever this slot held before building the replacement,
            # so the two are never resident at once. The score and the ICV go with
            # it: the copies below are five full volumes heading for the host and
            # can raise, and a caught scan must not leave a slot claiming a score
            # it has no data for -- np.argmin would never pick that slot again,
            # and the merge would average fewer scans than the scores say it holds.
            self.top_three_vol_scores[slot] = 0
            self.top_three_icvs[slot] = 0
            self.top_three_vol_data[slot] = self.top_three_vol_data_coords[slot] = None
            self.top_three_run_vols[slot] = None
            # These are read again only at merge time, so they go to the host for
            # the duration of the loop -- otherwise three scans' worth of full
            # volumes sit on the GPU through every later scan's peak. T1/T2/FLAIR
            # and reg are views into the CNN's output heads, so this releases
            # those padded parents too. Restored to the device in the merge.
            self.top_three_vol_data[slot] = [scan.seg.detach().cpu().numpy(),
                                             scan.T1.detach().cpu(), scan.T2.detach().cpu(),
                                             scan.FLAIR.detach().cpu(), scan.reg.detach().cpu(),
                                             scan.aff, name]
            self.top_three_vol_data_coords[slot] = [scan.lw, scan.lp, scan.rw, scan.rp, scan.pred_err_surf]
            self.top_three_icvs[slot] = scan.icv
            self.top_three_run_vols[slot] = getattr(scan, 'run_vols', None)
            # Committed last, so a score is only ever set once its payload is safe.
            self.top_three_vol_scores[slot] = qc
        else:
            print_to_screen_and_file(logfile, '   This scan was not selected to contribute towards the volumetric results')
        scan.seg = None  # lose this from GPU memory ASAP

        surf_qc = scan.pred_err_surf.mean().detach().cpu().numpy()
        self.qc_scores_surf.append(surf_qc)
        print_to_screen_and_file(logfile, '   Average predicted surface error:  ' + str(surf_qc) + ' mm')
        slot = np.argmax(self.top_three_surf_scores)
        if surf_qc < self.top_three_surf_scores[slot]:
            print_to_screen_and_file(logfile, '   This scan was temporarily selected to contribute towards the surface results')
            self.top_three_surf_data[slot] = [scan.lw, scan.lp, scan.rw, scan.rp, scan.pred_err_surf, name]
            self.top_three_surf_scores[slot] = surf_qc  # committed last, as above
        else:
            print_to_screen_and_file(logfile, '   This scan was not selected to contribute towards the surface results')


##########
def merge_session(R, sel, mode, dirs, outputdir, logfile, device):
    """Blend the scans `sel` picked into one output, and write it to `outputdir`.

    The networks are not needed any more by this point; callers should have dropped
    them from R before calling, so their memory is free for the merge.
    """
    C = R.C
    mri_dir, surf_dir, stats_dir, transform_dir = dirs
    print_to_screen_and_file(logfile, "\n****** All scans have been processing; merging time! ******\n")

    if sel.top_three_vol_scores.max() < MIN_QC_SCORE:
        print_to_screen_and_file(logfile, 'No single input achieved a volumetric QC over ' + str(MIN_QC_SCORE) + '; output would not be reliable')
        raise Exception('Exitted due to no scans passing volumetric QC')
    if sel.top_three_surf_scores.min() > MAX_SURF_ERR:
        print_to_screen_and_file(logfile, 'No single input achieved an average surface error under ' + str(MAX_SURF_ERR) + ' mm; output would not be reliable')
        raise Exception('Exitted due to no scans passing surface QC')

    # Surfaces first; we shift such that vox = ras :-)
    timer = StageTimer(logfile)
    top_three_surf_data = [item for item in sel.top_three_surf_data if item is not None]
    print_to_screen_and_file(logfile, '   Surface merging using the following files:')
    for item in top_three_surf_data:
        print_to_screen_and_file(logfile, '      ' + item[-1] + ' (mean error: ' + str(item[-2].mean().detach().cpu().numpy()) + ' mm)')
    lw, lp, rw, rp, lw_err, lp_err, rw_err, rp_err = align_and_average_brain_surfaces(
        top_three_surf_data, R.FSavVleftW, R.FSavVleftP, R.FSavVrightW, R.FSavVrightP, a=2.0)
    timer.lap("Surface merge is done")

    print_to_screen_and_file(logfile, '   Volumetric merging:')

    # Volumes: first, we create a space based on the surfaces
    margin = 25
    mini = sel.ras_bounds_min - margin
    lw -= mini[None]
    lp -= mini[None]
    rw -= mini[None]
    rp -= mini[None]
    siz = torch.ceil(sel.ras_bounds_max - sel.ras_bounds_min + 2 * margin).long()

    # now we loop over scans, deform, and accumulate
    n_channels = len(C.label_list_segmentation_whole)
    seg_av = torch.zeros([n_channels, *siz], dtype=torch.float32, device=device)
    T1av = torch.zeros(*siz, dtype=torch.float32, device=device)
    T2av = torch.zeros(*siz, dtype=torch.float32, device=device)
    FLAIRav = torch.zeros(*siz, dtype=torch.float32, device=device)
    reg_av = torch.zeros([*siz, 3], dtype=torch.float32, device=device)
    denominator = torch.zeros(*siz, dtype=torch.float32, device=device)
    count = 0
    run_vols = []
    I, J, K = np.meshgrid(range(siz[0]), range(siz[1]), range(siz[2]), sparse=False, indexing='ij')
    I = torch.tensor(I, device=device); J = torch.tensor(J, device=device); K = torch.tensor(K, device=device)
    target = torch.cat([lw, lp, rw, rp], dim=0)
    for i in range(len(sel.top_three_vol_data_coords)):
        if sel.top_three_vol_data[i] is not None:
            count += 1
            run_vols.append(sel.top_three_run_vols[i])
            seg_i, T1_i, T2_i, FLAIR_i, reg_i, aff_i, name_i = sel.top_three_vol_data[i]
            print_to_screen_and_file(logfile, '      Merging ' + name_i + ' (qc = ' + str(sel.top_three_vol_scores[i]) + ')')
            if seg_i.ndim == 3:  # channel indices (see SessionSelector); expand to one-hot
                seg_i = torch.nn.functional.one_hot(torch.tensor(seg_i, device=device, dtype=torch.long),
                                                    n_channels).permute([3, 0, 1, 2]).to(torch.float32)
            else:
                seg_i = torch.tensor(seg_i, device=device, dtype=torch.float32)  # this one we saved as np to save gpu memory
            # The rest were parked on the host for the same reason; the interpolation
            # below indexes them with device tensors, so they have to come back.
            T1_i = T1_i.to(device); T2_i = T2_i.to(device)
            FLAIR_i = FLAIR_i.to(device); reg_i = reg_i.to(device)
            lw_i, lp_i, rw_i, rp_i, pred_err_surf_i = sel.top_three_vol_data_coords[i]
            source = torch.cat([lw_i, lp_i, rw_i, rp_i], dim=0)
            weights = errors_to_weights(pred_err_surf_i)
            aligned, rotation, translation = weighted_rigid_alignment(source, target, weights)
            combo_transform = torch.eye(4, dtype=torch.float32, device=device)
            combo_transform[:3, :3] = rotation.T
            combo_transform[:3, 3] = translation
            aff_new = combo_transform.detach().cpu().numpy() @ aff_i
            aff_new_inv = np.linalg.inv(aff_new)
            II = aff_new_inv[0, 0] * I + aff_new_inv[0, 1] * J + aff_new_inv[0, 2] * K + aff_new_inv[0, 3]
            JJ = aff_new_inv[1, 0] * I + aff_new_inv[1, 1] * J + aff_new_inv[1, 2] * K + aff_new_inv[1, 3]
            KK = aff_new_inv[2, 0] * I + aff_new_inv[2, 1] * J + aff_new_inv[2, 2] * K + aff_new_inv[2, 3]
            write_mni_affine(combo_transform.detach().cpu().numpy(), os.path.join(transform_dir, name_i + '.xfm'))

            t1_contribution, valid_mask = fast_linear_interp_3D_torch(T1_i, II, JJ, KK, return_valid_mask=True)
            T1av += t1_contribution
            denominator += valid_mask.float()
            T2av += fast_linear_interp_3D_torch(T2_i, II, JJ, KK)
            FLAIRav += fast_linear_interp_3D_torch(FLAIR_i, II, JJ, KK)
            reg_av += fast_linear_interp_3D_torch(reg_i, II, JJ, KK)
            aux = fast_linear_interp_3D_torch(seg_i.permute([1, 2, 3, 0]), II, JJ, KK).permute([3, 0, 1, 2])
            aux[0] = fast_linear_interp_3D_torch(seg_i[0], II, JJ, KK, default_val=1.0)  # background is a bit special
            normalizer = aux.sum(dim=0)
            seg_av += (aux / normalizer[None])
            # The host copies in top_three_vol_data stay; these are the device ones.
            del seg_i, T1_i, T2_i, FLAIR_i, reg_i

    del I, J, K, II, JJ, KK, normalizer, aux
    T1av /= denominator
    T2av /= denominator
    FLAIRav /= denominator
    reg_av /= denominator[..., None]
    seg_av /= count
    timer.lap("Volumetric merge is done")

    # Everything downstream of here is the same as for a single scan
    icvs = sel.top_three_icvs
    # Rebuilt run outputs: their saved soft volumes, averaged like the ICVs, rather than
    # hard-label counts off the merged one-hots (see SessionSelector)
    vols = np.mean(run_vols, axis=0) if all(v is not None for v in run_vols) else None
    merged = merged_scan_namespace(
        R, device, lw, lp, rw, rp, lw_err, lp_err, rw_err, rp_err,
        seg_av, T1av, T2av, FLAIRav, reg_av, icv=np.mean(icvs[icvs > 0]), vols=vols)
    timer.lap("Fitted atlas transforms")

    write_qc_table(sel.qc_names, sel.qc_scores, os.path.join(stats_dir, 'qc.csv'))
    write_qc_table(sel.qc_names, sel.qc_scores_surf, os.path.join(stats_dir, 'qc.surf.csv'),
                   columns=[SURF_QC_COLUMN_NAME])

    writer_thread = finalize_outputs(R, mode, dirs, merged, logfile, timer)
    writer_thread.join()
    # Add fsaverage sphere/label links so the output resembles a FreeSurfer subject dir
    link_fsaverage_files(outputdir, R.data_dir)


##########
def load_run_output(rundir, R, device):
    """Rebuild, from a finished ``run`` output, the scan namespace SessionSelector takes.

    A run does not save everything the session merge uses, so this is approximate:
      seg            channel indices of mri/aseg.auto.mgz (one-hot at merge time),
                     background outside the dilated brain mask as postprocess_volumes does
      T1/T2/FLAIR    the uint8 mri/*.mgz, / 100
      reg            the affine part from transforms/talairach.xfm plus the residual field
                     transforms/talairach.mgz (inverting fit_transforms; the field was
                     clipped and blurred, so this is not the network's raw output)
      surfaces       surf/?h.{white,pial} and their .pred.error, taken back down to the
                     network's resolution with M_mapping_left/right
      pred_qc, icv   stats/qc.csv and stats/aseg.stats.csv
      run_vols       the soft ROI volumes in stats/aseg.stats.csv; the merge averages
                     these instead of counting the one-hot seg's voxels
    Every volume of a run is written with the same (1 mm, reoriented) affine, which is
    therefore read off T1.mgz.
    """
    C = R.C
    mri_dir = os.path.join(rundir, 'mri')
    surf_dir = os.path.join(rundir, 'surf')
    stats_dir = os.path.join(rundir, 'stats')
    transform_dir = os.path.join(mri_dir, 'transforms')

    def surface(hemi, kind, mapping):
        path = os.path.join(surf_dir, hemi + '.' + kind)
        if not os.path.isfile(path) or not os.path.isfile(path + '.pred.error'):
            raise Exception('Missing ' + path + ' or its .pred.error; combining runs needs both '
                            'hemispheres from an invivo run')
        coords = nib.freesurfer.io.read_geometry(path)[0]
        err = nib.freesurfer.io.read_morph_data(path + '.pred.error')
        return (torch.tensor((mapping @ coords).astype(np.float32), device=device),
                torch.tensor((mapping @ err).astype(np.float32), device=device))

    lw, lw_err = surface('lh', 'white', R.M_mapping_left)
    lp, lp_err = surface('lh', 'pial', R.M_mapping_left)
    rw, rw_err = surface('rh', 'white', R.M_mapping_right)
    rp, rp_err = surface('rh', 'pial', R.M_mapping_right)

    T1, aff = MRIread(os.path.join(mri_dir, 'T1.mgz'), dtype='float')
    T1 = torch.tensor(T1 / 100, dtype=torch.float32, device=device)
    T2 = torch.tensor(MRIread(os.path.join(mri_dir, 'T2.mgz'), dtype='float', im_only=True) / 100,
                      dtype=torch.float32, device=device)
    FLAIR = torch.tensor(MRIread(os.path.join(mri_dir, 'FLAIR.mgz'), dtype='float', im_only=True) / 100,
                         dtype=torch.float32, device=device)

    # Discrete labels -> channel indices, as organize_pred's argmax would have produced
    seg_discrete = torch.tensor(MRIread(os.path.join(mri_dir, 'aseg.auto.mgz'), im_only=True).astype(np.int64),
                                device=device)
    labels = torch.as_tensor(C.label_list_segmentation_whole_freesurfer, device=device)
    lut = torch.zeros(int(labels.max()) + 1, dtype=torch.long, device=device)
    lut[labels] = torch.arange(len(labels), device=device)
    seg = lut[seg_discrete]
    M, Mdilated, _ = compute_brain_masks(seg_discrete)
    seg[~Mdilated] = 0
    seg = seg.to(torch.uint8)

    # reg: fit_transforms' affine part (mni_affine maps RAS to 100 * reg) plus residual
    mni_affine = read_mni_affine(os.path.join(transform_dir, 'talairach.xfm'))
    # Runs from before fit_transforms guarded its normalisation saved NaNs in the field
    # beyond the blur's reach of the mask, where it is really zero; left in, the merge's
    # interpolation would spread them into reg.
    FIELD = np.nan_to_num(MRIread(os.path.join(transform_dir, 'talairach.mgz'), dtype='float', im_only=True))
    A = torch.tensor(mni_affine @ aff, dtype=torch.float32, device=device)
    i, j, k = torch.meshgrid(*[torch.arange(n, dtype=torch.float32, device=device) for n in T1.shape],
                             indexing='ij')
    reg = torch.stack([A[r, 0] * i + A[r, 1] * j + A[r, 2] * k + A[r, 3] for r in range(3)], dim=-1)
    del i, j, k
    reg += torch.tensor(FIELD, dtype=torch.float32, device=device)
    reg /= 100

    icv = read_icv(os.path.join(stats_dir, 'aseg.stats.csv'))
    if icv is None:
        raise Exception('No intracranial volume in ' + os.path.join(stats_dir, 'aseg.stats.csv')
                        + '; combining runs needs invivo runs')
    run_vols = read_roi_volumes(os.path.join(stats_dir, 'aseg.stats.csv'), C)

    return SimpleNamespace(
        seg=seg, T1=T1, T2=T2, FLAIR=FLAIR, reg=reg, aff=aff, M=M, icv=icv, run_vols=run_vols,
        pred_qc=torch.tensor(read_qc_row(os.path.join(stats_dir, 'qc.csv')), device=device),
        lw=lw, lp=lp, rw=rw, rp=rp, pred_err_surf=torch.cat([lw_err, lp_err, rw_err, rp_err]),
    )
