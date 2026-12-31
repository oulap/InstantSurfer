import numpy as np
import torch
from types import SimpleNamespace

##########
# get_constants builds a dozen torch tensors and runs a few numpy loops; it used to be
# rebuilt once per scan from organize_pred, postprocess_volumes and write_roi_volumes.
# Nothing outside this module mutates the namespace, so one instance per device is safe.
_CONSTANTS_CACHE = {}


def get_constants(device):
    key = str(device)
    if key not in _CONSTANTS_CACHE:
        _CONSTANTS_CACHE[key] = _build_constants(device)
    return _CONSTANTS_CACHE[key]


def _build_constants(device):
    C = SimpleNamespace()
    C.max_surf_distance = 3.0
    C.label_list_segmentation_whole_freesurfer = [0, 14, 15, 16, 24, 77, 85, 99, 901, 902, 906, 907, 908, 909, 911, 912, 914, 915, 916,
         930, 2, 3, 4, 5, 7, 8, 10, 11, 12, 13, 17, 18, 26, 819, 821, 843, 865,  869,
         41, 42, 43, 44, 46, 47, 49, 50, 51, 52, 53, 54, 58, 820, 822, 844, 866, 870]
    C.label_list_segmentation_exvivo_freesurfer = [0, 14, 15, 16, 77, 85, 99, 2, 3, 4, 5, 7, 8, 10, 11, 12, 13, 17, 18, 26,
         819, 821, 843, 865, 869, 41, 42, 43, 44, 46, 47, 49, 50, 51, 52, 53, 54, 58,  820, 822, 844, 866, 870]
    C.label_list_segmentation_cerebrum_freesurfer =     [0, 77, 85, 99, 2, 3, 4, 5, 10, 11, 12, 13, 17, 18, 26, 819, 821, 843, 865, 869,
         41, 42, 43, 44, 49, 50, 51, 52, 53, 54, 58, 820, 822, 844, 866, 870]
    C.label_list_segmentation_hemi_freesurfer_left = [0, 2, 3, 4, 5, 10, 11, 12, 13, 17, 18, 26, 77, 99, 819, 821, 843, 865, 869]
    C.label_list_segmentation_hemi_freesurfer_right = [0, 41, 42, 43, 44, 49, 50, 51, 52, 53, 54, 58, 77, 99, 820, 822, 844, 866, 870]
    C.label_list_segmentation_whole = [0, 11, 12, 13, 16, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 46,
                        1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 14, 15, 17, 47, 49, 51, 53, 55,
                        18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 48, 50, 52, 54, 56]
    C.label_list_segmentation_hemis =  [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18]
    C.label_list_segmentation_exvivo = [0, 11, 12, 13, 31, 32, 33, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 14, 15, 17, 34, 36, 38,
         40, 42, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 35, 37, 39, 41, 43]
    C.list_to_kill_photo_whole = [5, 6, 11, 12, 13, 16, 22, 23, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 46]
    C.n_neutral_labels_whole = 20
    C.n_neutral_labels_hemis = len(C.label_list_segmentation_hemis)
    C.n_neutral_labels_exvivo = 7
    C.n_neutral_labels_cerebrum = 4
    C.n_labels_whole = len(C.label_list_segmentation_whole)
    C.n_labels_hemis = len(C.label_list_segmentation_hemis)
    C.n_labels_exvivo = len(C.label_list_segmentation_exvivo)
    C.n_labels_cerebrum = len(C.label_list_segmentation_cerebrum_freesurfer)
    nlat = int((C.n_labels_whole - C.n_neutral_labels_whole) / 2.0)
    C.vflip_invivo = np.concatenate([np.array(range(C.n_neutral_labels_whole)),
                                   np.array(range(C.n_neutral_labels_whole + nlat, C.n_labels_whole)),
                                   np.array(range(C.n_neutral_labels_whole, C.n_neutral_labels_whole + nlat))])
    nlat = int((len(C.label_list_segmentation_exvivo) - C.n_neutral_labels_exvivo) / 2.0)
    C.vflip_exvivo = np.concatenate([np.array(range(C.n_neutral_labels_exvivo)),
                                   np.array(range(C.n_neutral_labels_exvivo + nlat, len(C.label_list_segmentation_exvivo))),
                                   np.array(range(C.n_neutral_labels_exvivo, C.n_neutral_labels_exvivo + nlat))])
    nlat = int((len(C.label_list_segmentation_cerebrum_freesurfer) - C.n_neutral_labels_cerebrum) / 2.0)
    C.vflip_cerebrum = np.concatenate([np.array(range(C.n_neutral_labels_cerebrum)),
                                     np.array(range(C.n_neutral_labels_cerebrum + nlat,
                                     len(C.label_list_segmentation_cerebrum_freesurfer))),
                                     np.array(range(C.n_neutral_labels_cerebrum, C.n_neutral_labels_cerebrum + nlat))])
    
    C.mask_photo_or_cerebrum_whole = torch.ones(len(C.label_list_segmentation_whole), dtype=torch.bool, device=device)
    for l in range(len(C.label_list_segmentation_whole)):
        if np.sum(np.array(C.list_to_kill_photo_whole) == C.label_list_segmentation_whole[l]) > 0:
            C.mask_photo_or_cerebrum_whole[l] = False
    v_left = []
    v_left_mask = np.zeros(len(C.label_list_segmentation_whole_freesurfer), dtype=np.bool_)
    for lab in C.label_list_segmentation_hemi_freesurfer_left:
        idx = np.where(np.array(C.label_list_segmentation_whole_freesurfer) == lab)[0][0]
        v_left.append(idx)
        v_left_mask[idx] = True
    C.v_left = torch.tensor(v_left, device=device, dtype=torch.long)
    C.v_left_mask = torch.tensor(v_left_mask, device=device, dtype=torch.bool)
    v_right = []
    v_right_mask = np.zeros(len(C.label_list_segmentation_whole_freesurfer), dtype=np.bool_)
    for lab in C.label_list_segmentation_hemi_freesurfer_right:
        idx = np.where(np.array(C.label_list_segmentation_whole_freesurfer) == lab)[0][0]
        v_right.append(idx)
        v_right_mask[idx] = True
    C.v_right = torch.tensor(v_right, device=device, dtype=torch.long)
    C.v_right_mask = torch.tensor(v_right_mask, device=device, dtype=torch.bool)
    C.mask_exvivo_whole = torch.ones(len(C.label_list_segmentation_whole), dtype=torch.bool, device=device)
    for l in range(len(C.label_list_segmentation_whole)):
        if np.sum(np.array(C.label_list_segmentation_exvivo_freesurfer) == C.label_list_segmentation_whole_freesurfer[l]) == 0:
            C.mask_exvivo_whole[l] = False
    
    C.refIndLeft = 6710
    C.refIndRight = 9868
    C.mni_to_fsaverage = torch.tensor([[1.010839, -0.0006475999, -0.007214747, 0.4139826],
                                     [0.01278235, 1.002328, 0.02213045, -1.1598],
                                     [0.004594074, 0.01924404, 0.9965872, -0.6799104],
                                     [0, 0, 0, 1]], device=device, dtype=torch.float32)
    
    C.lctind = 21  # index of left corinptex in segmentations
    C.rctind = 39  # index of left cortex in segmentations
    
    C.amount_usm = 0.75
    C.sigma_usm = 1.5
    
    return C


##########
def labels_for_mode(C, mode):
    """FreeSurfer label values, in channel order, for the segmentation `mode` predicts."""
    if mode == 'cerebrum':
        return np.array(C.label_list_segmentation_whole_freesurfer)[
            C.mask_photo_or_cerebrum_whole.detach().cpu().numpy()]
    if mode == 'left-hemi':
        return np.array(C.label_list_segmentation_hemi_freesurfer_left)
    if mode == 'right-hemi':
        return np.array(C.label_list_segmentation_hemi_freesurfer_right)
    if mode == 'exvivo':
        return np.array(C.label_list_segmentation_exvivo_freesurfer)
    if mode == 'invivo':
        return np.array(C.label_list_segmentation_whole_freesurfer)
    raise Exception('mode not supported: ' + str(mode))


##########
def channel_selector_for_mode(C, mode):
    """Which network output channels `mode` keeps, and which to suppress in place.

    Returns ``(selector, suppress)``: `selector` indexes the channels of the predicted
    segmentation that this mode uses, and `suppress` (or None) is a boolean mask of the
    channels to drive to -10000 in the raw activations so they lose the argmax.
    """
    if mode == 'cerebrum':
        return C.mask_photo_or_cerebrum_whole, ~C.mask_photo_or_cerebrum_whole
    if mode == 'left-hemi':
        return C.v_left, ~C.v_left_mask
    if mode == 'right-hemi':
        return C.v_right, ~C.v_right_mask
    if mode == 'exvivo':
        return C.mask_exvivo_whole, ~C.mask_exvivo_whole
    if mode == 'invivo':
        return slice(None), None
    raise Exception('mode not supported: ' + str(mode))
