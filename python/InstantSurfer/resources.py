"""Shared loading of fsaverage data, mappings/operators, and the two networks.

Both entry points (``inference.py`` and ``inference_session.py``) need exactly the
same set of resources on the target device before looping over inputs. This helper
holds that logic once; each caller unpacks the returned namespace back into local
variables so the rest of its ``main()`` is unchanged. Call it inside a
``with torch.no_grad():`` block, as the callers do.
"""

import os
from types import SimpleNamespace

import numpy as np
import nibabel as nib
import torch
import scipy.sparse as sp

from InstantSurfer.constants import get_constants
from InstantSurfer.data import get_data_dir
from InstantSurfer.utils import read_fs_lut
from InstantSurfer.image_utils import row_argmax_binary
from InstantSurfer.mesh_utils import build_sparse_smoothing_operator, build_kring_faces
from InstantSurfer.cortical_models import SurfaceNetwork
from InstantSurfer.vol_models import vol_models


def load_resources(device, data_dir, load_networks=True):
    """Load fsaverage, up/down-sample mappings, operators, and the surface + volume networks.

    With ``load_networks=False`` the two networks are skipped (``surf_model`` and
    ``vol_nets`` are None); combining existing run outputs needs everything else only.
    """

    C = get_constants(device)

    print('Loading fsaverage and preparing up/downsample/smoothing operators')

    # Load fsvarage
    data_dir = get_data_dir(data_dir)
    FSavVleftW, FSavTleft, info = nib.freesurfer.io.read_geometry(os.path.join(data_dir, 'fsaverage', 'surf', 'lh.white'), read_metadata=True)
    FSavVleftW -= info['cras'][None, ...]
    FSavVleftP, _, info = nib.freesurfer.io.read_geometry(os.path.join(data_dir, 'fsaverage', 'surf', 'lh.pial'), read_metadata=True)
    FSavVleftP -= info['cras'][None, ...]
    FSavVrightW, FSavTright, info = nib.freesurfer.io.read_geometry(os.path.join(data_dir, 'fsaverage', 'surf', 'rh.white'), read_metadata=True)
    FSavVrightW -= info['cras'][None, ...]
    FSavVrightP, _, info = nib.freesurfer.io.read_geometry(os.path.join(data_dir, 'fsaverage', 'surf', 'rh.pial'), read_metadata=True)
    FSavVrightP -= info['cras'][None, ...]

    # Load up-/downsample mappings and downsample fsaverage
    M_mapping_left = sp.load_npz(os.path.join(data_dir, 'np', 'M_mapping_left.npz'))
    M_mapping_right = sp.load_npz(os.path.join(data_dir, 'np', 'M_mapping_right.npz'))
    M_mapping_left_inv = sp.load_npz(os.path.join(data_dir, 'np', 'M_mapping_left_inv.npz'))
    M_mapping_right_inv = sp.load_npz(os.path.join(data_dir, 'np', 'M_mapping_right_inv.npz'))
    FSavVleftW = torch.tensor((M_mapping_left @ FSavVleftW).astype(np.float32), dtype=torch.float32, device=device)
    FSavVleftP = torch.tensor((M_mapping_left @ FSavVleftP).astype(np.float32), dtype=torch.float32, device=device)
    FSavVrightW = torch.tensor((M_mapping_right @ FSavVrightW).astype(np.float32), dtype=torch.float32, device=device)
    FSavVrightP = torch.tensor((M_mapping_right @ FSavVrightP).astype(np.float32), dtype=torch.float32, device=device)
    FSavT = torch.tensor((np.load(os.path.join(data_dir, 'np', 'faces_downsampled.npy'))).astype(np.int32), dtype=torch.long, device=device)
    FSavTleftTorch = torch.tensor(FSavTleft.astype(np.int32), dtype=torch.int32, device=device).to(torch.long)
    FSavTrightTorch = torch.tensor(FSavTright.astype(np.int32), dtype=torch.int32, device=device).to(torch.long)
    nv = FSavVleftP.shape[0]
    annot_list = ['aparc.annot', 'aparc.a2009s.annot']
    annot_label_shifts_left = [1000, 11100]
    annot_label_shifts_right = [2000, 12100]
    FSav_l_annots = []
    FSav_r_annots = []
    FSav_l_annots_full_np = []
    FSav_r_annots_full_np = []
    for annot in annot_list:
        FSav_l_annots_full_np.append(np.maximum(0, nib.freesurfer.io.read_annot(os.path.join(data_dir, 'fsaverage', 'label', 'lh.' + annot))[0].astype(np.int64)))
        FSav_r_annots_full_np.append(np.maximum(0, nib.freesurfer.io.read_annot(os.path.join(data_dir, 'fsaverage', 'label', 'rh.' + annot))[0].astype(np.int64)))
        FSav_l_annots.append(torch.tensor(row_argmax_binary(M_mapping_left) @ FSav_l_annots_full_np[-1], device=device, dtype=torch.long))
        FSav_r_annots.append(torch.tensor(row_argmax_binary(M_mapping_right) @ FSav_r_annots_full_np[-1], device=device, dtype=torch.long))

    # Extract edges from fsaverage
    FSavE = torch.cat([FSavT[:, [0, 1]], FSavT[:, [1, 2]], FSavT[:, [2, 0]]], dim=0)
    FSavE = torch.sort(FSavE, dim=1)[0]
    FSavE = torch.unique(FSavE, dim=0)

    # Read FreeSurfer lookup table
    FSlut = read_fs_lut(os.path.join(data_dir, 'misc', 'FreeSurferColorLUT.txt'))

    # Build neighborhoods and smoothing operators on GPU
    smoothing_operator_left = build_sparse_smoothing_operator(FSavTleftTorch)
    smoothing_operator_right = build_sparse_smoothing_operator(FSavTrightTorch)
    k_ring_left = build_kring_faces(FSavTleftTorch, k=4)  # nicer to use triangles
    k_ring_right = build_kring_faces(FSavTrightTorch, k=4)

    surf_model = vol_nets = None
    if load_networks:
        # Load surface network
        print('Preparing surface network and loading weights')
        surf_model = SurfaceNetwork(FSavVleftW.shape[0], (96 + 9), FSavE, C.refIndLeft, C.refIndRight, adaptor_channels=64,
                                    adaptor_groups=8, use_explorers=False, model_uncertainty=True).to(device)
        checkpoint = torch.load(os.path.join(data_dir, 'models', 'SurfaceModel.pth'), map_location=device, weights_only=True)
        surf_model.load_state_dict(checkpoint['state_dict'])

        # Prepare SuperSynth network
        MNIqcseg_file = os.path.join(data_dir, 'misc', 'atlas.qc_seg.nii.gz')
        supersynth_model_file = os.path.join(data_dir, 'models', 'SuperSynth_August_2025.pth')
        vol_nets = vol_models(supersynth_model_file, MNIqcseg_file, device)

    return SimpleNamespace(
        C=C, data_dir=data_dir, info=info,
        FSavVleftW=FSavVleftW, FSavVleftP=FSavVleftP, FSavVrightW=FSavVrightW, FSavVrightP=FSavVrightP,
        FSavTleft=FSavTleft, FSavTright=FSavTright, FSavT=FSavT,
        FSavTleftTorch=FSavTleftTorch, FSavTrightTorch=FSavTrightTorch,
        M_mapping_left=M_mapping_left, M_mapping_right=M_mapping_right,
        M_mapping_left_inv=M_mapping_left_inv, M_mapping_right_inv=M_mapping_right_inv,
        nv=nv, annot_list=annot_list,
        annot_label_shifts_left=annot_label_shifts_left, annot_label_shifts_right=annot_label_shifts_right,
        FSav_l_annots=FSav_l_annots, FSav_r_annots=FSav_r_annots,
        FSav_l_annots_full_np=FSav_l_annots_full_np, FSav_r_annots_full_np=FSav_r_annots_full_np,
        FSavE=FSavE, FSlut=FSlut,
        smoothing_operator_left=smoothing_operator_left, smoothing_operator_right=smoothing_operator_right,
        k_ring_left=k_ring_left, k_ring_right=k_ring_right,
        surf_model=surf_model, vol_nets=vol_nets,
    )
