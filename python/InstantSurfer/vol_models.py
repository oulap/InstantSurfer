import torch
from torch.nn.functional import max_pool3d, conv3d, group_norm, leaky_relu, interpolate, relu, batch_norm
import numpy as np
from InstantSurfer.image_utils import MRIread
from InstantSurfer.utils import maybe_empty_cache

##############

class vol_models():
    def __init__(self, model_file, MNIqcseg_file, device):

        print('Preparing SuperSynth (volumetric) model and loading weights')
        self.device = device
        # weights_only=False: this checkpoint stores loose non-state-dict entries (see below),
        # which torch>=2.6 refuses to unpickle by default. See the note in resources.py.
        cp = torch.load(model_file, map_location=device, weights_only=False)

        # SuperSynth part
        self.ssynth_bbone = cp['backbone_state_dict']
        for key in self.ssynth_bbone.keys():
            self.ssynth_bbone[key] = self.ssynth_bbone[key].to(device)
        self.ssynth_final_conv_names = ['reg', 'seg', 'T1', 'T2', 'FLAIR', 'LP', 'LW', 'RP', 'RW'] # new stuff
        self.ssynth_final_conv_weight = {}
        self.ssynth_final_conv_bias = {}
        for name in self.ssynth_final_conv_names:
            self.ssynth_final_conv_weight[name] = cp[name + '_state_dict']['weight'].to(device)
            self.ssynth_final_conv_bias[name] = cp[name + '_state_dict']['bias'].to(device)

        # AutoQC part (Billot et al, PNAS, 2023)
        for key in cp.keys():
            if key.endswith('_state_dict') is False:
                setattr(self, key, cp[key].to(device))
        labels_segmentation = np.array(
            [0, 2, 3, 4, 5, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 24, 26, 41, 42, 43, 44, 46, 47, 49, 50, 51, 52,
             53, 54, 58, 77, 85, 99, 819, 820, 821, 822, 843, 844, 865, 866, 869, 870, 901, 902, 906, 907, 908, 909,
             911, 912, 914, 915, 916, 930], dtype=np.int32)
        labels_qc = np.array(
            [0, 1, 2, 3, 3, 4, 4, 6, 1, 7, 7, 3, 3, 5, 8, 8, 0, 1, 1, 2, 3, 3, 4, 4, 6, 1, 7, 7, 8, 8, 1, 1, 1, 0, 1, 1,
             1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], dtype=np.int32)
        self.lut = torch.zeros(1000, dtype=torch.int32, device=device)
        for i in range(len(labels_qc)):
            self.lut[labels_segmentation[i]] = labels_qc[i]
        self.onehotlut = torch.eye(9, dtype=torch.float32, device=device)

        # Clean up
        del cp
        torch.cuda.empty_cache()

        # Also, prepare stuff we need to inpaint missing regions for QC module
        if MNIqcseg_file is not None:
            MNIqcseg, self.aff_mni = MRIread(MNIqcseg_file)
            self.MNIqcseg = torch.tensor(MNIqcseg, device=device, dtype=torch.int32)
            ii = torch.arange(MNIqcseg.shape[0], device=device, dtype=torch.float32,)
            jj = torch.arange(MNIqcseg.shape[1], device=device, dtype=torch.float32,)
            kk = torch.arange(MNIqcseg.shape[2], device=device, dtype=torch.float32,)
            self.ii, self.jj, self.kk = torch.meshgrid(ii, jj, kk, indexing='ij')
        else:
            self.MNIqcseg = self.aff_mni = self.ii = self.jj = self.kk = None

    def ssynth_inference(self, input, return_features=False, tiled_inference=False):

        # -------- Tiled inference wrapper (added) --------
        if tiled_inference:
            _, _, W, H, D = input.shape
            tile = 128
            step = int(round(tile * 0.75))  # 25% overlap -> step of 96

            def _starts(size):
                if size <= tile:
                    return [0]
                s = list(range(0, size - tile + 1, step))
                if s[-1] != size - tile:
                    s.append(size - tile)
                return s

            def _hann(n):
                if n == 1:
                    return torch.ones(1)
                return torch.hann_window(n, periodic=False)

            xs, ys, zs = _starts(W), _starts(H), _starts(D)

            outputs = None
            features = None
            weight_acc = None

            for x0 in xs:
                tw = min(tile, W)
                for y0 in ys:
                    th = min(tile, H)
                    for z0 in zs:
                        td = min(tile, D)

                        patch = input[:, :, x0:x0 + tw, y0:y0 + th, z0:z0 + td]
                        out = self.ssynth_inference(patch, return_features=return_features,
                                                    tiled_inference=False)
                        if return_features:
                            out, feat = out

                        # 3D Hann window (small epsilon so edge voxels are not fully zero)
                        wx, wy, wz = _hann(tw), _hann(th), _hann(td)
                        window = (wx[:, None, None] * wy[None, :, None] * wz[None, None, :])
                        window = (window + 1e-8).to(patch.device)[None, None]  # 1x1xtwxthxtd

                        if outputs is None:
                            outputs = {name: torch.zeros((*out[name].shape[:2], W, H, D),
                                                         device=out[name].device, dtype=out[name].dtype)
                                       for name in out}
                            weight_acc = torch.zeros((1, 1, W, H, D), device=window.device)
                            if return_features:
                                features = torch.zeros((*feat.shape[:2], W, H, D),
                                                       device=feat.device, dtype=feat.dtype)

                        for name in out:
                            outputs[name][:, :, x0:x0 + tw, y0:y0 + th, z0:z0 + td] += out[name] * window
                        if return_features:
                            features[:, :, x0:x0 + tw, y0:y0 + th, z0:z0 + td] += feat * window
                        weight_acc[:, :, x0:x0 + tw, y0:y0 + th, z0:z0 + td] += window

                        del out
                        maybe_empty_cache()

            for name in outputs:
                outputs[name] = outputs[name] / weight_acc
            if return_features:
                features = features / weight_acc
                maybe_empty_cache()
                return outputs, features
            maybe_empty_cache()
            return outputs
        # -------- End tiled inference wrapper --------

        enc_feat_maps = []
        for l in range(5):
            x = input if l == 0 else max_pool3d(enc_feat_maps[-1], 2)
            x = conv3d(x, self.ssynth_bbone['encoders.' + str(l) + '.basic_module.conv1.weight'],
                       self.ssynth_bbone['encoders.' + str(l) + '.basic_module.conv1.bias'])
            x = conv3d(x, self.ssynth_bbone['encoders.' + str(l) + '.basic_module.conv2.conv.weight'], padding=1)
            x = group_norm(x, 8, weight=self.ssynth_bbone['encoders.' + str(l) + '.basic_module.conv2.groupnorm.weight'],
                           bias=self.ssynth_bbone['encoders.' + str(l) + '.basic_module.conv2.groupnorm.bias'])  # , eps=1e-05)
            x = leaky_relu(x, negative_slope=0.01, inplace=True)
            x = conv3d(x, self.ssynth_bbone['encoders.' + str(l) + '.basic_module.conv3.conv.weight'], padding=1)
            x = group_norm(x, 8, weight=self.ssynth_bbone['encoders.' + str(l) + '.basic_module.conv3.groupnorm.weight'],
                           bias=self.ssynth_bbone['encoders.' + str(l) + '.basic_module.conv3.groupnorm.bias'])  # , eps=1e-05)
            # next line is a bit inefficient but saves memory!
            x += conv3d(input if l == 0 else max_pool3d(enc_feat_maps[-1], 2),
                        self.ssynth_bbone['encoders.' + str(l) + '.basic_module.conv1.weight'],
                        self.ssynth_bbone['encoders.' + str(l) + '.basic_module.conv1.bias'])
            x = leaky_relu(x, negative_slope=0.1, inplace=True)
            enc_feat_maps.append(x)
            del x
            maybe_empty_cache()

        for l in range(4):
            # Here's the real memory bottleneck that we overcome with ugly code
            idx = enc_feat_maps[-2].shape[1]
            nc = 24  # how many channels at a time
            enc_feat_maps[-2] = conv3d(enc_feat_maps[-2],
                                       self.ssynth_bbone['decoders.' + str(l) + '.basic_module.SingleConv1.conv.weight'][:, :idx],
                                       padding=1)
            newshape = enc_feat_maps[-2].shape[2:]
            for c in range(0, enc_feat_maps[-1].shape[1], nc):
                enc_feat_maps[-2] += conv3d(interpolate(enc_feat_maps[-1][:, c:c + nc], size=newshape, mode='nearest'),
                                            self.ssynth_bbone['decoders.' + str(l) + '.basic_module.SingleConv1.conv.weight'][:, idx + c:idx + nc + c],
                                            padding=1)

            del enc_feat_maps[-1]  # now, enc_feat_maps[-2] is enc_feat_maps[-1]
            maybe_empty_cache()
            enc_feat_maps[-1] = group_norm(enc_feat_maps[-1], 8, weight=self.ssynth_bbone[
                'decoders.' + str(l) + '.basic_module.SingleConv1.groupnorm.weight'],
                                           bias=self.ssynth_bbone['decoders.' + str(l) + '.basic_module.SingleConv1.groupnorm.bias'],
                                           eps=1e-05)
            enc_feat_maps[-1] = leaky_relu(enc_feat_maps[-1], negative_slope=0.01, inplace=True)
            enc_feat_maps[-1] = conv3d(enc_feat_maps[-1],
                                       self.ssynth_bbone['decoders.' + str(l) + '.basic_module.SingleConv2.conv.weight'],
                                       padding=1)
            enc_feat_maps[-1] = group_norm(enc_feat_maps[-1], 8, weight=self.ssynth_bbone[
                'decoders.' + str(l) + '.basic_module.SingleConv2.groupnorm.weight'],
                                           bias=self.ssynth_bbone['decoders.' + str(l) + '.basic_module.SingleConv2.groupnorm.bias'],
                                           eps=1e-05)
            enc_feat_maps[-1] = leaky_relu(enc_feat_maps[-1], negative_slope=0.01, inplace=True)

        outputs = {}
        for name in self.ssynth_final_conv_names:
            outputs[name] = conv3d(enc_feat_maps[0], self.ssynth_final_conv_weight[name], self.ssynth_final_conv_bias[name])

        if return_features:
            maybe_empty_cache()
            return outputs, enc_feat_maps[0]
        else:
            del enc_feat_maps
            maybe_empty_cache()
            return outputs


    def inpaint_seg_as_needed_for_qc(self, seg, mode, seg_aff, mni_affine):

        if (mode == 'invivo') or (mode == 'exvivo'):  # nothing to do!
            seg_inpainted = seg
        else:
            A = np.linalg.inv(seg_aff) @ np.linalg.inv(mni_affine.detach().cpu().numpy().astype(np.float32)) @ self.aff_mni
            ii2 = (A[0, 0] * self.ii + A[0, 1] * self.jj + A[0, 2] * self.kk + A[0, 3]).round().to(torch.long)
            jj2 = (A[1, 0] * self.ii + A[1, 1] * self.jj + A[1, 2] * self.kk + A[1, 3]).round().to(torch.long)
            kk2 = (A[2, 0] * self.ii + A[2, 1] * self.jj + A[2, 2] * self.kk + A[2, 3]).round().to(torch.long)
            ok = (ii2 >= 0) & (jj2 >= 0) & (kk2 >= 0) & (ii2 <= (seg.shape[0] - 1)) & (jj2 <= (seg.shape[1] - 1)) & (kk2 <= (seg.shape[2] - 1))
            vals = torch.zeros_like(ii2)
            vals[ok] = seg[ii2[ok], jj2[ok], kk2[ok]].to(torch.long)
            seg_warped = vals.reshape(self.MNIqcseg.shape)
            if (mode == 'left-hemi') or (mode == 'right-hemi'):
                seg_warped = torch.maximum(seg_warped, seg_warped.flip([0]))
            seg_inpainted = torch.zeros_like(self.MNIqcseg)
            mask = (self.MNIqcseg == 3) | (self.MNIqcseg == 4) | (self.MNIqcseg == 5)
            seg_inpainted[mask] = self.MNIqcseg[mask]
            mask = seg_warped > 0
            seg_inpainted[mask] = seg_warped[mask].to(seg_inpainted.dtype)


        return seg_inpainted

    def qc_inference(self, input, mode='invivo', input_aff=None, mni_affine=None):

        # Map to QC labels and inpaint if needed
        seg = self.inpaint_seg_as_needed_for_qc(self.lut[input], mode, input_aff, mni_affine)

        # Pad to 224x224x224 (ask Benjamin...)
        w = torch.where(seg > 0)
        if w[0].numel() == 0:
            # No brain tissue at all in the segmentation (e.g. the volumetric CNN
            # found nothing usable) -- there's nothing to run the QC network on, so
            # report the worst possible score instead of crashing.
            return torch.zeros(8, device=self.device)
        seg = seg[w[0].min():(1 + w[0].max()), w[1].min():(1 + w[1].max()), w[2].min():(1 + w[2].max())]
        seg_padded = torch.zeros([224, 224, 224], device=self.device, dtype=torch.long)
        in_shape = np.array(seg.shape)
        in_start = np.maximum((in_shape - 224) // 2, 0)
        out_start = np.maximum((224 - in_shape) // 2, 0)
        copy_size = np.minimum(in_shape, 224)
        in_slices = tuple(slice(in_start[i], in_start[i] + copy_size[i]) for i in range(3))
        out_slices = tuple(slice(out_start[i], out_start[i] + copy_size[i]) for i in range(3))
        seg_padded[out_slices] = seg[in_slices]
        onehot = self.onehotlut[seg_padded]

        # Level 1
        inputLevel = onehot.permute([3,0,1,2])[None, ...]
        last_tensor = conv3d(inputLevel, self.conv_downarm_0_0_kernel, bias=self.conv_downarm_0_0_bias, padding='same')
        last_tensor = relu(last_tensor, inplace=True)
        last_tensor = conv3d(last_tensor, self.conv_downarm_0_1_kernel, bias=self.conv_downarm_0_1_bias, padding='same')
        last_tensor += relu(conv3d(inputLevel, self.conv_expand_0_kernel, bias=self.conv_expand_0_bias, padding='same'), inplace=True)
        last_tensor = relu(last_tensor, inplace=True)
        last_tensor = batch_norm(last_tensor, running_mean=self.bn_0_moving_mean, running_var=self.bn_0_moving_variance,
                         weight=self.bn_0_gamma, bias=self.bn_0_beta, training=False, momentum=0, eps=0.001)
        last_tensor = max_pool3d(last_tensor, 2)

        # Level 2
        inputLevel = last_tensor
        last_tensor = conv3d(last_tensor, self.conv_downarm_1_0_kernel, bias=self.conv_downarm_1_0_bias, padding='same')
        last_tensor = relu(last_tensor, inplace=True)
        last_tensor = conv3d(last_tensor, self.conv_downarm_1_1_kernel, bias=self.conv_downarm_1_1_bias, padding='same')
        last_tensor += relu(conv3d(inputLevel, self.conv_expand_1_kernel, bias=self.conv_expand_1_bias, padding='same'), inplace=True)
        last_tensor = relu(last_tensor, inplace=True)
        last_tensor = batch_norm(last_tensor, running_mean=self.bn_1_moving_mean, running_var=self.bn_1_moving_variance,
                         weight=self.bn_1_gamma, bias=self.bn_1_beta, training=False, momentum=0, eps=0.001)
        last_tensor = max_pool3d(last_tensor, 2)

        # Level 3
        inputLevel = last_tensor
        last_tensor = conv3d(last_tensor, self.conv_downarm_2_0_kernel, bias=self.conv_downarm_2_0_bias, padding='same')
        last_tensor = relu(last_tensor, inplace=True)
        last_tensor = conv3d(last_tensor, self.conv_downarm_2_1_kernel, bias=self.conv_downarm_2_1_bias, padding='same')
        last_tensor += relu(conv3d(inputLevel, self.conv_expand_2_kernel, bias=self.conv_expand_2_bias, padding='same'), inplace=True)
        last_tensor = relu(last_tensor, inplace=True)
        last_tensor = batch_norm(last_tensor, running_mean=self.bn_2_moving_mean, running_var=self.bn_2_moving_variance,
                         weight=self.bn_2_gamma, bias=self.bn_2_beta, training=False, momentum=0, eps=0.001)
        last_tensor = max_pool3d(last_tensor, 2)

        # Level 4
        inputLevel = last_tensor
        last_tensor = conv3d(last_tensor, self.conv_downarm_3_0_kernel, bias=self.conv_downarm_3_0_bias, padding='same')
        last_tensor = relu(last_tensor, inplace=True)
        last_tensor = conv3d(last_tensor, self.conv_downarm_3_1_kernel, bias=self.conv_downarm_3_1_bias, padding='same')
        last_tensor += relu(conv3d(inputLevel, self.conv_expand_3_kernel, bias=self.conv_expand_3_bias, padding='same'), inplace=True)
        last_tensor = relu(last_tensor, inplace=True)
        last_tensor = batch_norm(last_tensor, running_mean=self.bn_3_moving_mean, running_var=self.bn_3_moving_variance,
                         weight=self.bn_3_gamma, bias=self.bn_3_beta, training=False, momentum=0, eps=0.001)
        last_tensor = max_pool3d(last_tensor, 2)

        # Final convolutions and output
        last_tensor = conv3d(last_tensor, self.final_conv_0_kernel, bias=self.final_conv_0_bias, padding='same')
        last_tensor = relu(last_tensor, inplace=True)
        last_tensor = conv3d(last_tensor, self.final_conv_1_kernel, bias=self.final_conv_1_bias, padding='same')
        last_tensor = relu(last_tensor, inplace=True)
        qc_scores = last_tensor.mean(dim=[0,2,3,4])[1:].clip(0 ,1)

        # Mask cerebellum and brainstem scores if needed
        if (mode == 'left-hemi') or (mode == 'right-hemi') or (mode == 'cerebrum'):
            qc_scores[3] = qc_scores[4] = 0

        return qc_scores

