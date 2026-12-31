import torch
from InstantSurfer.constants import get_constants
from InstantSurfer.utils import apply_affine
import numpy as np

#######

def prepare_initial_surfaces(aff, idx, mode, mni_affine_cereb, FSavVleftW, FSavVleftP, FSavVrightW, FSavVrightP):
    device = mni_affine_cereb.device
    C = get_constants(device)
    aff_t = torch.tensor(aff, device=device, dtype=torch.float32)
    idx_t = torch.tensor(idx[None], device=device)
    A = torch.linalg.inv((C.mni_to_fsaverage @ mni_affine_cereb @ aff_t).to(torch.float32))
    init_lw = None if mode == 'right-hemi' else apply_affine(FSavVleftW, A) + idx_t
    init_lp = None if mode == 'right-hemi' else apply_affine(FSavVleftP, A) + idx_t
    init_rw = None if mode == 'left-hemi' else apply_affine(FSavVrightW, A) + idx_t
    init_rp = None if mode == 'left-hemi' else apply_affine(FSavVrightP, A) + idx_t
    return aff_t, idx_t, init_lw, init_lp, init_rw, init_rp

#######
def gather_surf_results(pred_surf, pred_err_surf, idx_t, aff_t, nv, left_missing, right_missing, M_mapping_left_inv, M_mapping_right_inv):

    if left_missing:
        lw_vox = lp_vox = lw = lp = lw_np = lp_np = lw_pred_err_np = lp_pred_err_np = None
    else:
        lw_vox = pred_surf[:nv, :]
        lp_vox = pred_surf[nv:2 * nv, :]
        lw = apply_affine(lw_vox - idx_t[None], aff_t)[0]
        lp = apply_affine(lp_vox - idx_t[None], aff_t)[0]
        lw_np = lw.detach().cpu().numpy()
        lp_np = lp.detach().cpu().numpy()
        lw_pred_err_np = M_mapping_left_inv @ pred_err_surf[:nv].detach().cpu().numpy()
        lp_pred_err_np = M_mapping_left_inv @ pred_err_surf[nv:2 * nv, ].detach().cpu().numpy()
    if right_missing:
        inc = rw_vox = rp_vox = rw = rp = rw_np = rp_np = rw_pred_err_np = rp_pred_err_np = None
    else:
        inc = 0 if left_missing else (2 * nv)
        rw_vox = pred_surf[inc:inc + nv, :]
        rp_vox = pred_surf[inc + nv:, :]
        rw = apply_affine(rw_vox - idx_t[None], aff_t)[0]
        rp = apply_affine(rp_vox - idx_t[None], aff_t)[0]
        rw_np = rw.detach().cpu().numpy()
        rp_np = rp.detach().cpu().numpy()
        rw_pred_err_np = M_mapping_right_inv @ pred_err_surf[inc:inc + nv].detach().cpu().numpy()
        rp_pred_err_np = M_mapping_right_inv @ pred_err_surf[inc + nv:].detach().cpu().numpy()

    return lw_vox, lp_vox, lw, lp, lw_np, lp_np, lw_pred_err_np, lp_pred_err_np, inc, \
           rw_vox, rp_vox, rw, rp, rw_np, rp_np, rw_pred_err_np, rp_pred_err_np

########

def thickness_stats(thick, annots):
    mask = annots[0] > 0
    t = thick[mask]
    thick_av = np.mean(t)
    thick_stddev = np.std(t)
    thick_avs = []
    thick_stds = []
    for annot in annots:
        l = annot[mask]
        counts = 1e-8 + np.bincount(l)
        sum_t = np.bincount(l, weights=t)
        sum_t2 = np.bincount(l, weights=(t * t))
        thick_avs.append(sum_t / counts)
        thick_stds.append(np.sqrt(np.maximum(0.0, sum_t2 / counts - thick_avs[-1] ** 2)))
    return thick_av, thick_stddev, thick_avs, thick_stds

########
def errors_to_weights(errors_mm, a=2.0):
    if a < 0:
        raise ValueError(f"'a' must be nonnegative, but received {a}.")
    return torch.exp(-a * errors_mm)

########
def weighted_rigid_alignment(source, target, weights):
    weight_sum = weights.sum()
    normalized_weights = weights / weight_sum
    source_centroid = torch.sum(normalized_weights[:, None] * source, dim=0)
    target_centroid = torch.sum(normalized_weights[:, None] * target, dim=0)
    source_centered = source - source_centroid
    target_centered = target - target_centroid
    covariance = (source_centered.T @ (normalized_weights[:, None] * target_centered))
    u, _, vh = torch.linalg.svd(covariance, full_matrices=False)
    rotation = u @ vh
    # Prevent reflections: enforce det(rotation) = +1.
    if torch.linalg.det(rotation) < 0:
        correction = torch.eye(3, dtype=source.dtype, device=source.device)
        correction[-1, -1] = -1
        rotation = u @ correction @ vh
    translation = target_centroid - source_centroid @ rotation
    aligned = source @ rotation + translation
    return aligned, rotation, translation

########
def align_and_average_brain_surfaces(estimates, lw_ref, lp_ref, rw_ref, rp_ref, a=2.0, max_iterations=50, tolerance=1e-6, eps=1e-12):
    # [lw, lp, rw, rp, pred_err_surf]
    n = estimates[0][0].shape[0]
    dtype = estimates[0][0].dtype
    device = estimates[0][0].device

    point_clouds = []
    error_vectors = []
    for idx in range(len(estimates)):
        left_white, left_pial, right_white, right_pial, errors_mm, name = estimates[idx]
        point_clouds.append(torch.cat([left_white, left_pial, right_white, right_pial], dim=0))
        error_vectors.append(errors_mm)
    # Shapes:
    #   points:    (S, 4N, 3)
    #   errors_mm: (S, 4N)
    points = torch.stack(point_clouds, dim=0)
    errors_mm = torch.stack(error_vectors, dim=0)
    weights = errors_to_weights(errors_mm, a=a)
    number_of_estimates = points.shape[0]
    # Initialize the template from a weighted average in the original frame.
    total_vertex_weights = weights.sum(dim=0).clamp_min(eps)
    template = torch.sum(weights[:, :, None] * points, dim=0) / total_vertex_weights[:, None]
    if True: # rotate to fsaverage
        ref_template = torch.cat([lw_ref, lp_ref, rw_ref, rp_ref], dim=0)
        ref_template += (template.mean(dim=0, keepdims=True) - ref_template.mean(dim=0, keepdims=True))
        template, _, _ = weighted_rigid_alignment(source=template, target=ref_template, weights=torch.ones(template.shape[0], dtype=dtype, device=device))
    aligned_points = torch.empty_like(points)
    rotations = torch.empty(number_of_estimates, 3, 3, dtype=dtype, device=device)
    translations = torch.empty(number_of_estimates, 3, dtype=dtype, device=device)
    # Iterate
    for it_number in range(max_iterations):
        for estimate_index in range(number_of_estimates):
            (aligned_points[estimate_index], rotations[estimate_index], translations[estimate_index]) = \
                weighted_rigid_alignment(source=points[estimate_index],target=template, weights=weights[estimate_index])
        updated_template = torch.sum(weights[:, :, None] * aligned_points, dim=0) / total_vertex_weights[:, None]
        template_change = torch.linalg.vector_norm(updated_template - template)
        template_scale = torch.linalg.vector_norm(template).clamp_min(eps)
        relative_change = template_change / template_scale
        template = updated_template
        if False:
            print('Iteration ' + str(it_number) + ', relative change: ' + str(relative_change))
        if relative_change <= tolerance:
            break
    # Run one final alignment against the converged template so that returned
    # transforms and aligned clouds correspond exactly to the final template.
    for estimate_index in range(number_of_estimates):
        (aligned_points[estimate_index], rotations[estimate_index], translations[estimate_index]) = \
            weighted_rigid_alignment(source=points[estimate_index], target=template, weights=weights[estimate_index])
    averaged_points = torch.sum(weights[:, :, None] * aligned_points, dim=0) / total_vertex_weights[:, None]

    # Confidence-weighted expected error in millimeters:
    averaged_errors_mm = torch.sum(weights * errors_mm, dim=0) / total_vertex_weights

    # Final outputs
    (left_white, left_pial, right_white, right_pial) = averaged_points.split(n, dim=0)
    (left_white_error_mm, left_pial_error_mm, right_white_error_mm, right_pial_error_mm) = averaged_errors_mm.split(n, dim=0)
    return left_white, left_pial, right_white, right_pial, left_white_error_mm, left_pial_error_mm, right_white_error_mm, right_pial_error_mm
