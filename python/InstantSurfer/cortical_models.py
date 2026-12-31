import torch
import torch.nn as nn
import torch.nn.functional as F

from InstantSurfer.graph_conv import CoupledSurfaceGCNLayer


SURFACES = ('left_white', 'left_pial', 'right_white', 'right_pial')

# Sampling points around a vertex in voxels (D, H, W): the vertex itself, then its six neighbours
PROBES = ((0, 0, 0), (1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1))


def two_layer_head(width, n_out, last_std=None):
    head = nn.Sequential(nn.Linear(width, width), nn.ReLU(inplace=True), nn.Linear(width, n_out))
    if last_std is not None:  # start training from almost no movement
        nn.init.normal_(head[2].weight, std=last_std)
        nn.init.zeros_(head[2].bias)
    return head


def sample_image(pyramid, vertices, n_probes):
    """Image features at each vertex, (1, M, 3) -> (1, M, features). Only the finest volume uses all the probes."""
    last_voxel = vertices.new_tensor(pyramid[0].shape[2:]) - 1  # vertices are in voxels of the finest volume
    points = vertices[:, :, None] + vertices.new_tensor(PROBES[:n_probes])
    features = []
    for volume in pyramid:
        grid = (2 * points / last_voxel - 1).flip(-1)  # grid_sample wants (W, H, D)
        values = F.grid_sample(volume, grid[:, :, :, None], mode='bilinear', padding_mode='border', align_corners=True)
        features.append(values[..., 0].permute(0, 2, 3, 1).flatten(2))  # (1, C, M, probes) -> (1, M, probes * C)
        points = points[:, :, :1]
    return torch.cat(features, dim=2)


class ResidualGraphUnit(nn.Module):
    """1 + hidden_layers graph convolutions with a shortcut around them, on (1, vertices, features)."""
    def __init__(self, n_in, n_out, hidden_layers, n_vertices, edges):
        super().__init__()
        widths = [n_in] + [n_out] * (1 + hidden_layers)
        self.convs = nn.ModuleList(CoupledSurfaceGCNLayer(a, b, n_vertices, edges) for a, b in zip(widths, widths[1:]))
        self.norms = nn.ModuleList(nn.BatchNorm1d(n_out) for _ in self.convs)
        self.shortcut = nn.Identity() if n_in == n_out else nn.Conv1d(n_in, n_out, kernel_size=1, bias=False)

    def forward(self, x):
        h = x
        for i, (conv, norm) in enumerate(zip(self.convs, self.norms), start=1):
            h = norm(conv(h).transpose(1, 2))
            if i == len(self.convs):
                h = h + self.shortcut(x.transpose(1, 2))
            h = F.relu(h, inplace=True).transpose(1, 2)
        return h


class SurfaceNetwork(nn.Module):
    """Moves initial white and pial surfaces, of one or both hemispheres, to the cortex seen in the image.

    Keep the model in training mode, also for inference: batch norm must use the statistics of the current scan,
    and the published results depend on it. Do not call .eval().
    """
    def __init__(self, n_vertices, n_image_features, edges, ref_left, ref_right,
                 stage_widths=(256, 64, 64, 64, 64), steps_per_stage=5, hidden_layers=2,
                 coordinate_scale=0.01, adaptor_channels=32, adaptor_groups=8, use_explorers=False,
                 model_uncertainty=False, model_registration=False, model_interactions=False):
        super().__init__()
        self.ref_left, self.ref_right = int(ref_left), int(ref_right)
        self.steps_per_stage = steps_per_stage
        self.coordinate_scale = coordinate_scale
        self.n_probes = len(PROBES) if use_explorers else 1

        for i, name in enumerate(SURFACES):
            self.register_buffer(f'code_{name}', F.one_hot(torch.full((n_vertices,), i), len(SURFACES)).float())

        self.adaptor = LightUNet3D(n_image_features + 2 * bool(model_interactions), adaptor_channels, adaptor_groups)
        self.encoder = ResidualGraphUnit(3 + len(SURFACES), stage_widths[0], hidden_layers, n_vertices, edges)

        n_sampled = adaptor_channels * (self.n_probes + 2)
        self.stage_units, self.displacement_heads = nn.ModuleList(), nn.ModuleList()
        for before, width in zip(stage_widths, stage_widths[1:]):
            self.stage_units.append(nn.ModuleList(
                ResidualGraphUnit(n_in, width, hidden_layers, n_vertices, edges)
                for n_in in (3 + before + n_sampled, width, width)))
            is_last = len(self.stage_units) == len(stage_widths) - 1
            self.displacement_heads.append(two_layer_head(width, 3, last_std=1e-6 if is_last else 1e-2))

        self.error_head = self.registration_head = None
        if model_uncertainty:
            self.error_head = two_layer_head(width, 1).append(nn.Softplus())
            if model_registration:
                self.registration_head = two_layer_head(width, 3, last_std=1e-6)

    def surface_codes(self):
        return [getattr(self, f'code_{name}') for name in SURFACES]

    def adapt(self, features):
        return self.adaptor(features)

    def forward(self, pyramid, left_white, left_pial, right_white, right_pial):
        """Returns vertices (M, 3), then error (M,) and registration (M, 3) if the model has those heads."""
        references = [white[ref] for white, ref in ((left_white, self.ref_left), (right_white, self.ref_right))
                      if white is not None]
        offset = 0
        for reference in references:
            offset = offset - reference
        offset = offset / len(references)

        surfaces = (left_white, left_pial, right_white, right_pial)
        codes = torch.cat([c for c, s in zip(self.surface_codes(), surfaces) if s is not None])[None]
        v = torch.cat([s for s in surfaces if s is not None])[None]
        state = self.encoder(torch.cat([(v + offset) * self.coordinate_scale, codes], dim=2))

        for units, displacement_head in zip(self.stage_units, self.displacement_heads):
            for _ in range(self.steps_per_stage):
                h = None  # free the previous step's features before allocating new ones
                h = torch.cat([(v + offset) * self.coordinate_scale, state,
                               sample_image(pyramid, v, self.n_probes)], dim=2)
                for unit in units:
                    h = unit(h)
                v = v + displacement_head(h) / self.steps_per_stage
            state = h

        if self.error_head is None:
            return v[0]
        error = self.error_head(state)[0, :, 0]
        if self.registration_head is None:
            return v[0], error
        return v[0], error, self.registration_head(state)[0]


# Light U-Net for adaptor
class ConvGNAct3d(nn.Module):
    def __init__(self, c_in, c_out, groups=8, k=3, s=1, d=1):
        super().__init__()
        p = d
        self.block = nn.Sequential(
            nn.Conv3d(c_in, c_out, kernel_size=k, stride=s, padding=p, dilation=d, bias=False),
            nn.GroupNorm(num_groups=min(groups, c_out), num_channels=c_out),
            nn.LeakyReLU(inplace=True),
        )
    def forward(self, x): return self.block(x)


class LightUNet3D(nn.Module):
    """Returns [F_1x, F_1/2, F_1/4], each with base_channels channels."""
    def __init__(self, in_channels, base_channels=32, groups=8):
        super().__init__()
        C = base_channels
        self.stem = nn.Sequential(
            nn.Conv3d(in_channels, C, kernel_size=1, bias=False),
            nn.GroupNorm(num_groups=min(groups, C), num_channels=C),
            nn.LeakyReLU(inplace=True),
        )
        self.enc1 = nn.Sequential(ConvGNAct3d(C, C, groups), ConvGNAct3d(C, C, groups))
        self.down1 = nn.AvgPool3d(2,2)
        self.enc2 = nn.Sequential(ConvGNAct3d(C, 2*C, groups), ConvGNAct3d(2*C, 2*C, groups))
        self.down2 = nn.AvgPool3d(2,2)
        self.bott = nn.Sequential(ConvGNAct3d(2*C, 2*C, groups, d=2), ConvGNAct3d(2*C, 2*C, groups, d=2))
        self.up2  = nn.ConvTranspose3d(2*C, 2*C, 2, 2)
        self.dec2 = nn.Sequential(ConvGNAct3d(4*C, 2*C, groups), ConvGNAct3d(2*C, 2*C, groups))
        self.up1  = nn.ConvTranspose3d(2*C, C, 2, 2)
        self.dec1 = nn.Sequential(ConvGNAct3d(2*C, C, groups), ConvGNAct3d(C, C, groups))
        self.head_1x  = nn.Conv3d(C,   C, kernel_size=1, bias=False)
        self.head_1_2 = nn.Conv3d(2*C, C, kernel_size=1, bias=False)
        self.head_1_4 = nn.Conv3d(2*C, C, kernel_size=1, bias=False)

    def stem_layer_1(self, x): # it's your resposibility to run this before forward... gives you tons of memory savings though
        x = self.stem[0](x)
        return x

    def stem_layer_2(self, x): # it's your resposibility to run this before forward... gives you tons of memory savings though
        x = self.stem[2](self.stem[1](x))
        return x

    def forward(self, x): # (B,C,D,H,W)
        # x is (B,C,D,H,W)
        # x = self.stem(x) # now done by stem_layer_1 and stem_layer_2
        e1 = self.enc1(x)     # 1x, C
        x  = self.down1(e1)   # 1/2
        e2 = self.enc2(x)     # 1/2, 2C
        x  = self.down2(e2)   # 1/4
        b  = self.bott(x)     # 1/4, 2C
        u2 = self.up2(b); u2 = torch.cat([u2, e2], dim=1); d2 = self.dec2(u2)  # 1/2, 2C
        u1 = self.up1(d2); u1 = torch.cat([u1, e1], dim=1); d1 = self.dec1(u1) # 1x, C
        return [self.head_1x(d1), self.head_1_2(d2), self.head_1_4(b)]
