import nibabel as nib
import torch
import numpy as np
import os
from scipy.sparse import csr_matrix
from scipy.ndimage import label
from scipy.ndimage.morphology import binary_dilation
from InstantSurfer.constants import get_constants, labels_for_mode, channel_selector_for_mode
from InstantSurfer.utils import maybe_empty_cache
from torch.nn.functional import softmax
from pathlib import Path
import time, datetime


###############################
def get_largest_connected_component(binary_numpy):
    labeled_array, num_features = label(binary_numpy)
    if num_features == 0:
      return np.zeros_like(binary_numpy)
    component_sizes = np.bincount(labeled_array.flatten())
    largest_component_label = np.argmax(component_sizes[1:]) + 1
    largest_component_mask = (labeled_array == largest_component_label)
    return largest_component_mask

###############################

def MRIwrite(volume, aff, filename, dtype=None):
    volume = np.asarray(volume)
    aff = np.eye(4) if aff is None else aff
    if dtype is not None:
        volume = volume.astype(dtype)

    if filename.endswith(('.mgz', '.mgh')):
        nifti = nib.MGHImage(volume, aff)          # no Nifti1Header here
    else:
        header = nib.Nifti1Header()
        if dtype is not None:
            header.set_data_dtype(dtype)
        nifti = nib.Nifti1Image(volume, aff, header)

    nib.save(nifti, filename)



###############################

def MRIread(filename, dtype=None, im_only=False):

    assert filename.endswith(('.nii', '.nii.gz', '.mgz')), 'Unknown data file: %s' % filename

    x = nib.load(filename)
    volume = x.get_fdata()
    aff = x.affine

    if dtype is not None:
        volume = volume.astype(dtype=dtype)

    if im_only:
        return volume
    else:
        return volume, aff

###############################

############################


def myzoom_torch_anisotropic(X, aff, newsize, device):

    if len(X.shape)==3:
        X = X[..., None]

    dtype = X.dtype

    factors = np.array(newsize) / np.array(X.shape[:-1])
    delta = (1.0 - factors) / (2.0 * factors)

    vx = torch.arange(delta[0], delta[0] + newsize[0] / factors[0], 1 / factors[0], dtype=dtype, device=device)[:newsize[0]]
    vy = torch.arange(delta[1], delta[1] + newsize[1] / factors[1], 1 / factors[1], dtype=dtype, device=device)[:newsize[1]]
    vz = torch.arange(delta[2], delta[2] + newsize[2] / factors[2], 1 / factors[2], dtype=dtype, device=device)[:newsize[2]]

    vx[vx < 0] = 0
    vy[vy < 0] = 0
    vz[vz < 0] = 0
    vx[vx > (X.shape[0]-1)] = (X.shape[0]-1)
    vy[vy > (X.shape[1] - 1)] = (X.shape[1] - 1)
    vz[vz > (X.shape[2] - 1)] = (X.shape[2] - 1)

    fx = torch.floor(vx).int()
    cx = fx + 1
    cx[cx > (X.shape[0]-1)] = (X.shape[0]-1)
    wcx = vx - fx
    wfx = 1 - wcx

    fy = torch.floor(vy).int()
    cy = fy + 1
    cy[cy > (X.shape[1]-1)] = (X.shape[1]-1)
    wcy = vy - fy
    wfy = 1 - wcy

    fz = torch.floor(vz).int()
    cz = fz + 1
    cz[cz > (X.shape[2]-1)] = (X.shape[2]-1)
    wcz = vz - fz
    wfz = 1 - wcz

    Y = torch.zeros([newsize[0], newsize[1], newsize[2], X.shape[3]], dtype=dtype, device=device)

    dtype = X.dtype
    for channel in range(X.shape[3]):
        Xc = X[:,:,:,channel]

        tmp1 = torch.zeros([newsize[0], Xc.shape[1], Xc.shape[2]], dtype=dtype, device=device)
        for i in range(newsize[0]):
            tmp1[i, :, :] = wfx[i] * Xc[fx[i], :, :] +  wcx[i] * Xc[cx[i], :, :]
        tmp2 = torch.zeros([newsize[0], newsize[1], Xc.shape[2]], dtype=dtype, device=device)
        for j in range(newsize[1]):
            tmp2[:, j, :] = wfy[j] * tmp1[:, fy[j], :] +  wcy[j] * tmp1[:, cy[j], :]
        for k in range(newsize[2]):
            Y[:, :, k, channel] = wfz[k] * tmp2[:, :, fz[k]] +  wcz[k] * tmp2[:, :, cz[k]]

    if Y.shape[3] == 1:
        Y = Y[:,:,:, 0]

    if aff is not None:
        aff_new = aff.copy()
        for c in range(3):
            aff_new[:-1, c] = aff_new[:-1, c] / factors[c]
        aff_new[:-1, -1] = aff_new[:-1, -1] - aff[:-1, :-1] @ (0.5 - 0.5 / factors)
        return Y, aff_new
    else:
        return Y

############################

def torch_resize(I, aff, resolution, device, power_factor_at_half_width=5, dtype=torch.float32, slow=False):

    if torch.is_grad_enabled():
        with torch.no_grad():
            return torch_resize(I, aff, resolution, device, power_factor_at_half_width, dtype, slow)

    slow = slow or (device == 'cpu')
    voxsize = np.sqrt(np.sum(aff[:-1, :-1] ** 2, axis=0))
    newsize = np.round(I.shape[0:3] * (voxsize / resolution)).astype(int)
    factors = np.array(I.shape[0:3]) / np.array(newsize)
    k = np.log(power_factor_at_half_width) / np.pi
    sigmas = k * factors
    sigmas[sigmas<=k] = 0  # TODO: we could maybe remove this line, to make sure we always smooth a bit?

    if len(I.shape) not in (3, 4):
        raise Exception('torch_resize works with 3D or 3D+label volumes')
    no_channels = len(I.shape) == 3
    if no_channels:
        I = I[:, :, :, None]
    if torch.is_tensor(I):
        I = I.permute([3, 0, 1, 2])
    else:
        I = I.transpose([3, 0, 1, 2])

    It_lowres = None
    for c in range(len(I)):
        It = torch.as_tensor(I[c], device=device, dtype=dtype)[None, None]
        # Smoothen if needed
        for d in range(3):
            It = It.permute([0, 1, 3, 4, 2])
            if sigmas[d]>0:
                sl = np.ceil(sigmas[d] * 2.5).astype(int)
                v = np.arange(-sl, sl + 1)
                gauss = np.exp((-(v / sigmas[d]) ** 2 / 2))
                kernel = gauss / np.sum(gauss)
                kernel = torch.tensor(kernel,  device=device, dtype=dtype)
                if slow:
                    It = conv_slow_fallback(It, kernel)
                else:
                    kernel = kernel[None, None, None, None, :]
                    It = torch.conv3d(It, kernel, bias=None, stride=1, padding=[0, 0, int((kernel.shape[-1] - 1) / 2)])

        It = torch.squeeze(It)
        It, aff2 = myzoom_torch_anisotropic(It, aff, newsize, device)
        It = It.detach()
        if torch.is_tensor(I):
            It = It.to(I.device)
        else:
            It = It.cpu().numpy()
        if len(I) == 1:
            It_lowres = It[None]
        else:
            if It_lowres is None:
                if torch.is_tensor(It):
                    It_lowres = It.new_empty([len(I), *It.shape])
                else:
                    It_lowres = np.empty_like(It, shape=[len(I), *It.shape])
            It_lowres[c] = It

        maybe_empty_cache()

    if not no_channels:
        if torch.is_tensor(I):
            It_lowres = It_lowres.permute([1, 2, 3, 0])
        else:
            It_lowres = It_lowres.transpose([1, 2, 3, 0])
    else:
        It_lowres = It_lowres[0]

    return It_lowres, aff2


def conv_slow_fallback(x, kernel):
    """1D Conv along the last dimension with padding"""
    y = torch.zeros_like(x)
    x = torch.nn.functional.pad(x, [(len(kernel) - 1) // 2]*2)
    x = x.unfold(-1, size=len(kernel), step=1)
    x = x.movedim(-1, 0)
    for i in range(len(kernel)):
        y = y.addcmul_(x[i], kernel[i])
    return y



#######

##############

def align_volume_to_ref(volume, aff, aff_ref=None, return_aff=False, n_dims=3):
    """This function aligns a volume to a reference orientation (axis and direction) specified by an affine matrix.
    :param volume: a numpy array
    :param aff: affine matrix of the floating volume
    :param aff_ref: (optional) affine matrix of the target orientation. Default is identity matrix.
    :param return_aff: (optional) whether to return the affine matrix of the aligned volume
    :param n_dims: number of dimensions (excluding channels) of the volume corresponding to the provided affine matrix.
    :return: aligned volume, with corresponding affine matrix if return_aff is True.
    """

    # work on copy
    aff_flo = aff.copy()

    # default value for aff_ref
    if aff_ref is None:
        aff_ref = np.eye(4)

    # extract ras axes
    ras_axes_ref = get_ras_axes(aff_ref, n_dims=n_dims)
    ras_axes_flo = get_ras_axes(aff_flo, n_dims=n_dims)

    # align axes
    aff_flo[:, ras_axes_ref] = aff_flo[:, ras_axes_flo]
    for i in range(n_dims):
        if ras_axes_flo[i] != ras_axes_ref[i]:
            volume = torch.swapaxes(volume, ras_axes_flo[i], ras_axes_ref[i])
            # np.where returns a tuple of arrays; take the scalar index so the swap below assigns
            # scalars (numpy>=1.25 rejects assigning a length-1 array into a single element).
            swapped_axis_idx = np.where(ras_axes_flo == ras_axes_ref[i])[0][0]
            ras_axes_flo[swapped_axis_idx], ras_axes_flo[i] = ras_axes_flo[i], ras_axes_flo[swapped_axis_idx]

    # align directions
    dot_products = np.sum(aff_flo[:3, :3] * aff_ref[:3, :3], axis=0)
    for i in range(n_dims):
        if dot_products[i] < 0:
            volume = torch.flip(volume, [i])
            aff_flo[:, i] = - aff_flo[:, i]
            aff_flo[:3, 3] = aff_flo[:3, 3] - aff_flo[:3, i] * (volume.shape[i] - 1)

    if return_aff:
        return volume, aff_flo
    else:
        return volume

##############

def get_ras_axes(aff, n_dims=3):
    candidates = [[0,1,2], [0,2,1], [1,0,2], [2,0,1], [1,2,0], [2,1,0]]
    best_score = -100000
    best_candidate = None
    for c in candidates:
        score = np.abs(aff[0, c[0]] / np.linalg.norm(aff[:, c[0]])) \
              + np.abs(aff[1, c[1]] / np.linalg.norm(aff[:, c[1]])) \
              + np.abs(aff[2, c[2]] / np.linalg.norm(aff[:, c[2]]))
        if score>best_score:
            best_score = score
            best_candidate = c
    return np.array(best_candidate)


##############

def row_argmax_binary(mat: csr_matrix):
    indptr = mat.indptr
    indices = mat.indices
    data = mat.data
    n_rows = mat.shape[0]
    out_rows = []
    out_cols = []
    for i in range(n_rows):
        start, end = indptr[i], indptr[i+1]
        if start == end:
            continue  # empty row
        row_data = data[start:end]
        row_cols = indices[start:end]
        j = np.argmax(row_data)  # index within row
        out_rows.append(i)
        out_cols.append(row_cols[j])
    out_data = np.ones(len(out_rows), dtype=data.dtype)
    return csr_matrix((out_data, (out_rows, out_cols)), shape=mat.shape)

#############
def iterative_maxpool3d_6n_via_axes(x, nits=3):
    # x: (N, C, D, H, W)
    y = x.clone()
    for _ in range(nits):
        p_d = torch.nn.functional.max_pool3d(y, kernel_size=(3, 1, 1), stride=1, padding=(1, 0, 0))
        p_h = torch.nn.functional.max_pool3d(y, kernel_size=(1, 3, 1), stride=1, padding=(0, 1, 0))
        p_w = torch.nn.functional.max_pool3d(y, kernel_size=(1, 1, 3), stride=1, padding=(0, 0, 1))
        y = torch.maximum(torch.maximum(p_d, p_h), p_w)
    return y

#############
def propagate_labels_nn(labels, mask, max_iters=5):
    filled = labels.clone()
    filled[mask] = -1
    filled = filled.unsqueeze(0).unsqueeze(0)
    for _ in range(max_iters):
        unknown = (filled < 0)
        if not unknown.any():
            break
        neighbors = []
        shifts = [(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)]
        for dz, dy, dx in shifts:
            shifted = torch.roll(filled, shifts=(dz, dy, dx), dims=(2, 3, 4))
            neighbors.append(shifted)
        neighbors = torch.stack(neighbors, dim=0)
        valid = neighbors >= 0
        for i in range(6):
            update = unknown & valid[i]
            filled[update] = neighbors[i][update]
            unknown = (filled < 0)
            if not unknown.any():
                break
    return filled[0, 0]

#######

def make_gaussian_kernel(sigma, device):
    sl = int(np.ceil(3 * sigma))
    ts = torch.linspace(-sl, sl, 2 * sl + 1, dtype=torch.float, device=device)
    gauss = torch.exp((-(ts / sigma) ** 2 / 2))
    kernel = gauss / gauss.sum()
    return kernel

#######

def gaussian_blur_3d(input, stds, device):
    blurred = input[None, None, :, :, :]
    if stds[0] > 0:
        kx = make_gaussian_kernel(stds[0], device=device)
        blurred = torch.nn.functional.conv3d(blurred, kx[None, None, :, None, None], stride=1, padding=(len(kx) // 2, 0, 0))
    if stds[1] > 0:
        ky = make_gaussian_kernel(stds[1], device=device)
        blurred = torch.nn.functional.conv3d(blurred, ky[None, None, None, :, None], stride=1, padding=(0, len(ky) // 2, 0))
    if stds[2] > 0:
        kz = make_gaussian_kernel(stds[2], device=device)
        blurred = torch.nn.functional.conv3d(blurred, kz[None, None, None, None, :], stride=1, padding=(0, 0, len(kz) // 2))
    return torch.squeeze(blurred)

############
def organize_pred(pred, idx, im_shape, mode):
    C = get_constants(pred['reg'].device)
    device = C.mask_photo_or_cerebrum_whole.device
    crop = (slice(idx[0], idx[0] + im_shape[0]),
            slice(idx[1], idx[1] + im_shape[1]),
            slice(idx[2], idx[2] + im_shape[2]))
    reg = torch.permute(pred['reg'][(0, slice(None)) + crop], [1, 2, 3, 0])
    T1 = pred['T1'][(0, 0) + crop]
    T2 = pred['T2'][(0, 0) + crop]
    FLAIR = pred['FLAIR'][(0, 0) + crop]

    # Select and crop in one indexing op: for the mask/index-tensor modes this is an
    # advanced-indexing copy, and doing it in two steps would materialise the whole
    # uncropped volume first.
    selector, suppress = channel_selector_for_mode(C, mode)
    seg = pred['seg'][(0, selector) + crop]
    if suppress is not None:
        pred['seg'][0, suppress] = -10000
    seg = softmax(seg, dim=0)  # segmentations are activations, at this point

    # Discretize segmentations
    labels = torch.as_tensor(labels_for_mode(C, mode), device=device)
    seg_discrete = labels[torch.argmax(seg, 0)]

    return reg, T1, T2, FLAIR, seg, seg_discrete

##########

def preprocess_input(im, aff, device):
    im = torch.tensor(np.squeeze(im), dtype=torch.float32, device=device)
    while len(im.shape) > 3:
        im = im.mean(dim=-1)
    im[im.isnan()] = 0
    im, aff = torch_resize(im, aff, 1.0, device)
    im, aff = align_volume_to_ref(im, aff, aff_ref=np.eye(4), return_aff=True, n_dims=3)
    im /= im.max()
    W = (np.ceil(np.array(im.shape) / 16.0) * 16).astype('int')
    idx = np.floor((W - im.shape) / 2).astype('int')
    S = torch.zeros(*W, dtype=torch.float32, device=device)
    S[idx[0]:idx[0] + im.shape[0], idx[1]:idx[1] + im.shape[1], idx[2]:idx[2] + im.shape[2]] = im
    return im, aff, S, idx

##########

def compute_brain_masks(seg_discrete):
    """Brain mask, its dilation, and a cerebrum-only variant, from a discrete segmentation.

    Mcereb drops cerebellum, brainstem and the ventricular CSF labels; it is what the
    surface placement is fitted against.
    """
    device = seg_discrete.device
    M = (seg_discrete > 0) & (seg_discrete != 24) & (seg_discrete < 900)
    M = get_largest_connected_component(M.detach().cpu().numpy())
    Mdilated = binary_dilation(M, iterations=2)
    M = torch.tensor(M, device=device, dtype=torch.bool)
    Mdilated = torch.tensor(Mdilated, device=device, dtype=torch.bool)
    Mcereb = M.clone()
    Mcereb[(seg_discrete == 7) | (seg_discrete == 8) | (seg_discrete == 46) | (seg_discrete == 47) \
           | (seg_discrete == 14) | (seg_discrete == 15) | (seg_discrete == 16)] = 0
    return M, Mdilated, Mcereb

##########

def postprocess_volumes(seg, seg_discrete, T1, T2, FLAIR, mode, sharpen_synths=False):
    C = get_constants(T1.device)
    # first, get masks for fiting deformations and postprocessing segmentations
    M, Mdilated, Mcereb = compute_brain_masks(seg_discrete)
    if mode != 'invivo':
        T1[~Mdilated] = 0
        T2[~Mdilated] = 0
        FLAIR[~Mdilated] = 0
        seg_discrete[~M] = 0
    # postprocess soft segmentations and compute volumes
    vols = torch.zeros(seg.shape[0], device=T1.device, dtype=torch.float32)
    seg[0][~Mdilated] = 1
    for l in range(1, seg.shape[0]):
        seg[l][~Mdilated] = 0
        vols[l] = torch.sum(seg[l].to(torch.float32))
    vols = vols.detach().cpu().numpy()
    # USM sharpening
    if sharpen_synths:
        T1 += ((T1 - gaussian_blur_3d(T1, C.sigma_usm * np.ones(3), T1.device)) * C.amount_usm)
        T2 += ((T2 - gaussian_blur_3d(T2, C.sigma_usm * np.ones(3), T1.device)) * C.amount_usm)
        FLAIR += ((FLAIR - gaussian_blur_3d(FLAIR, C.sigma_usm * np.ones(3), T1.device)) * C.amount_usm)
    return M, Mdilated, Mcereb, seg, vols, T1, T2, FLAIR

##########
def fit_transforms(reg, aff, M, Mdilated, Mcereb, Mcsf):
    # First, affine
    device = M.device
    ri = torch.arange(reg.shape[0], dtype=torch.float32, device=device); mu_ri = ri.mean(); ri -= mu_ri; ri /= 100
    rj = torch.arange(reg.shape[1], dtype=torch.float32, device=device); mu_rj = rj.mean(); rj -= mu_rj; rj /= 100
    rk = torch.arange(reg.shape[2], dtype=torch.float32, device=device); mu_rk = rk.mean(); rk -= mu_rk; rk /= 100
    mi, mj, mk = torch.meshgrid(ri, rj, rk, indexing='ij')
    B = torch.stack([mi[M], mj[M], mk[M], torch.ones_like(mk[M])], dim=1)
    fit_x = torch.linalg.lstsq(B, reg[..., 0].to(B.dtype)[M]).solution
    fit_y = torch.linalg.lstsq(B, reg[..., 1].to(B.dtype)[M]).solution
    fit_z = torch.linalg.lstsq(B, reg[..., 2].to(B.dtype)[M]).solution
    Bcereb = torch.stack([mi[Mcereb], mj[Mcereb], mk[Mcereb], torch.ones_like(mk[Mcereb])], dim=1)
    fit_x_cereb = torch.linalg.lstsq(Bcereb, reg[..., 0].to(Bcereb.dtype)[Mcereb]).solution
    fit_y_cereb = torch.linalg.lstsq(Bcereb, reg[..., 1].to(Bcereb.dtype)[Mcereb]).solution
    fit_z_cereb = torch.linalg.lstsq(Bcereb, reg[..., 2].to(Bcereb.dtype)[Mcereb]).solution
    A1 = torch.eye(4, dtype=torch.float32, device=device); A1[0, 0] = 100; A1[1, 1] = 100; A1[2, 2] = 100
    A2 = torch.eye(4, dtype=torch.float32, device=device); A2[0, -1] = mu_ri; A2[1, -1] = mu_rj; A2[2, -1] = mu_rk
    A3 = torch.tensor(aff, dtype=torch.float32, device=device)
    mni_affine = torch.stack([100 * fit_x, 100 * fit_y, 100 * fit_z, torch.tensor([0, 0, 0, 1], device=device)]) @ \
                                            (torch.linalg.inv(A1) @ torch.linalg.inv(A2) @ torch.linalg.inv(A3))
    mni_affine_cereb = torch.stack([100 * fit_x_cereb, 100 * fit_y_cereb, 100 * fit_z_cereb,
                                   torch.tensor([0, 0, 0, 1], device=device)]) @ \
                                   (torch.linalg.inv(A1) @ torch.linalg.inv(A2) @ torch.linalg.inv(A3))
    # Now, demons
    B = torch.stack([mi[Mdilated], mj[Mdilated], mk[Mdilated], torch.ones_like(mi[Mdilated])], dim=1)
    aff_x = B @ fit_x; aff_y = B @ fit_y; aff_z = B @ fit_z
    res_x = (reg[:, :, :, 0][Mdilated] - aff_x)
    res_y = (reg[:, :, :, 1][Mdilated] - aff_y)
    res_z = (reg[:, :, :, 2][Mdilated] - aff_z)
    # Explicitly float32 (reg comes off the CNN in half precision), so the blur and the
    # normalisation below never run in half, where the 1e-8 rounds to zero.
    aux = torch.zeros(M.shape, dtype=torch.float32, device=device)
    aux[:] = 0; aux[Mdilated] = res_x.clip(-.2, .2).float(); res_x = 100 * gaussian_blur_3d(aux, [3, 3, 3], device)
    aux[:] = 0; aux[Mdilated] = res_y.clip(-.2, .2).float(); res_y = 100 * gaussian_blur_3d(aux, [3, 3, 3], device)
    aux[:] = 0; aux[Mdilated] = res_z.clip(-.2, .2).float(); res_z = 100 * gaussian_blur_3d(aux, [3, 3, 3], device)
    aux[:] = 0; aux[Mdilated] = 1.0; aux = gaussian_blur_3d(aux, [3, 3, 3], device)
    # Beyond the kernel's reach of the mask both the blurred residual and the blurred
    # mask are exactly zero; the field is zero there. Dividing only where the mask
    # reaches keeps that 0/0 from ever becoming NaN, whatever the epsilon does on the
    # device (on CUDA it did not stop it: talairach.mgz was NaN outside that band).
    reached = aux > 0
    aux += 1e-8
    res_x = torch.where(reached, res_x / aux, 0.0)  # nicely take care of edges of mask
    res_y = torch.where(reached, res_y / aux, 0.0)
    res_z = torch.where(reached, res_z / aux, 0.0)
    FIELD = torch.stack([res_x, res_y, res_z], dim=-1)

    # Finally, ICV
    if Mcsf is None:
        icv = None
    else:
        z_atlas_coords = torch.stack([mi[Mcsf], mj[Mcsf], mk[Mcsf], torch.ones_like(mi[Mcsf])], dim=1) @ fit_z
        icv = (M.sum() + torch.sum(z_atlas_coords>(-0.725))).detach().cpu().numpy()

    return mni_affine, mni_affine_cereb, FIELD, icv


#######
def prepare_volumes_for_writing(mri_dir, transform_dir, im, seg_discrete, T1, T2, FLAIR, FIELD, seg_parcs, annot_list, annot_label_shifts_left, annot_label_shifts_right):

    volumes = []; dtypes = []; outputfiles = []

    if im is not None:
        volumes.append((im * 255).clip(0, 255).detach().cpu().numpy())
        dtypes.append(np.uint8)
        outputfiles.append(os.path.join(mri_dir, 'orig.mgz'))

    volumes.append(seg_discrete.detach().cpu().numpy())
    dtypes.append(np.int16)
    outputfiles.append(os.path.join(mri_dir, 'aseg.auto.mgz'))

    aux = seg_parcs[0].clone()
    aux[aux >= annot_label_shifts_right[0]] = 42
    aux[aux >= annot_label_shifts_left[0]] = 3
    volumes.append(aux.detach().cpu().numpy())
    dtypes.append(np.int16)
    outputfiles.append(os.path.join(mri_dir, 'aseg.mgz'))

    for p in range(len(annot_list)):
        volumes.append(seg_parcs[p].detach().cpu().numpy())
        dtypes.append(np.int16)
        outputfiles.append(os.path.join(mri_dir, annot_list[p][:-6] + '+aseg.mgz'))

    volumes.append((100 * T1).clip(0, 255).detach().cpu().numpy())
    dtypes.append(np.uint8)
    outputfiles.append(os.path.join(mri_dir, 'T1.mgz'))

    volumes.append((100 * T2).clip(0, 255).detach().cpu().numpy())
    dtypes.append(np.uint8)
    outputfiles.append(os.path.join(mri_dir, 'T2.mgz'))

    volumes.append((100 * FLAIR).clip(0, 255).detach().cpu().numpy())
    dtypes.append(np.uint8)
    outputfiles.append(os.path.join(mri_dir, 'FLAIR.mgz'))

    volumes.append(FIELD.detach().cpu().numpy())
    dtypes.append(np.float32)
    outputfiles.append(os.path.join(transform_dir, 'talairach.mgz'))

    return volumes, dtypes, outputfiles

#######
def prepare_geometry_for_writing(surf_dir, hemi, w, p):
    geometry_data = []; geometry_files = []
    geometry_data.append(w)
    geometry_files.append(os.path.join(surf_dir, hemi + '.white'))
    geometry_data.append(p)
    geometry_files.append(os.path.join(surf_dir, hemi + '.pial'))
    return geometry_data, geometry_files

#######
def prepare_morph_for_writing(surf_dir, hemi, thick, curv, curv_pial, err, err_pial):
    morph_data = []; morph_files = []
    morph_data.append(thick)
    morph_files.append(os.path.join(surf_dir, hemi + '.thickness'))
    morph_data.append(curv)
    morph_files.append(os.path.join(surf_dir, hemi + '.curv'))
    morph_data.append(curv_pial)
    morph_files.append(os.path.join(surf_dir, hemi + '.curv.pial'))
    if err is not None:
        morph_data.append(err)
        morph_files.append(os.path.join(surf_dir, hemi + '.white.pred.error'))
        morph_data.append(err_pial)
        morph_files.append(os.path.join(surf_dir, hemi + '.pial.pred.error'))
    return morph_data, morph_files

#######
def async_write(vol_data, vol_dtypes, vol_files, aff, geometry_data, geometry_files, triangles, info, morph_data,
                morph_files, log_file=None):
    for k in range(len(vol_data)):
        MRIwrite(vol_data[k], aff, vol_files[k], dtype=vol_dtypes[k])
        if log_file is not None:
            with open(log_file, "a", encoding="utf-8") as f:
                print('     Wrote volume ' + Path(vol_files[k]).name + ' to disk', file=f)
    for k in range(len(geometry_data)):
        nib.freesurfer.io.write_geometry(geometry_files[k], geometry_data[k], triangles, volume_info=info)
        if log_file is not None:
            with open(log_file, "a", encoding="utf-8") as f:
                print('     Wrote surface ' + Path(geometry_files[k]).name + ' to disk', file=f)
    for k in range(len(morph_data)):
        nib.freesurfer.io.write_morph_data(morph_files[k], morph_data[k])
        if log_file is not None:
            with open(log_file, "a", encoding="utf-8") as f:
                print('     Wrote morphometric file ' + Path(morph_files[k]).name + ' to disk', file=f)
    if log_file is not None:
        with open(log_file, "a", encoding="utf-8") as f:
            print('   All files have been written to disk now', file=f)
            print('   Processing is over for this subject', file=f)
            print('The time is: ' + datetime.datetime.fromtimestamp(time.time()).strftime("%Y-%m-%d %H:%M:%S"), file=f)

##########
def fast_linear_interp_3D_torch(X, II, JJ, KK, default_val=0, return_valid_mask=False):
    ok = (II >= 0) & (JJ >= 0) & (KK >= 0) & (II <= X.shape[0] - 1) & (JJ <= X.shape[1] - 1) & (KK <= X.shape[2] - 1)
    IIv = II[ok]; JJv = JJ[ok]; KKv = KK[ok]
    fx = torch.floor(IIv).long(); cx = fx + 1; cx[cx > (X.shape[0] - 1)] = (X.shape[0] - 1); wcx = IIv - fx; wfx = 1 - wcx
    fy = torch.floor(JJv).long(); cy = fy + 1; cy[cy > (X.shape[1] - 1)] = (X.shape[1] - 1); wcy = JJv - fy; wfy = 1 - wcy
    fz = torch.floor(KKv).long(); cz = fz + 1; cz[cz > (X.shape[2] - 1)] = (X.shape[2] - 1); wcz = KKv - fz; wfz = 1 - wcz
    X = X[..., None] if (len(X.shape) == 3) else X
    Y = torch.zeros([*II.shape, X.shape[3]], device=X.device)
    for channel in range(X.shape[3]):
        Xc = X[:, :, :, channel]
        c000 = Xc[fx, fy, fz]; c100 = Xc[cx, fy, fz]; c010 = Xc[fx, cy, fz]; c110 = Xc[cx, cy, fz]
        c001 = Xc[fx, fy, cz]; c101 = Xc[cx, fy, cz]; c011 = Xc[fx, cy, cz]; c111 = Xc[cx, cy, cz];
        c00 = c000 * wfx + c100 * wcx; c01 = c001 * wfx + c101 * wcx; c10 = c010 * wfx + c110 * wcx; c11 = c011 * wfx + c111 * wcx
        c0 = c00 * wfy + c10 * wcy; c1 = c01 * wfy + c11 * wcy
        c = c0 * wfz + c1 * wcz
        Yc = torch.zeros(II.shape, device=X.device)
        Yc[:] = default_val
        Yc[ok] = c.float()
        Y[:, :, :, channel] = Yc
    if Y.shape[3] == 1:
        Y = Y[:, :, :, 0]
    if return_valid_mask:
        mask = torch.zeros(II.shape, device=X.device, dtype=torch.bool)
        mask[:] = False
        mask[ok] = True
        return Y, mask
    else:
        return Y

