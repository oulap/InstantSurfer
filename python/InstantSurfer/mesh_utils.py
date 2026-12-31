import torch
import math
from InstantSurfer.image_utils import iterative_maxpool3d_6n_via_axes

#######

######

def build_kring_neighborhood(faces, k=3, include_self=True):
    """
    Precompute the k-ring neighborhood (topology only) as a PADDED matrix:
      col_pad : (V, Kmax) long   neighbor vertex indices; unused slots -> 0
      mask    : (V, Kmax) bool   True where col_pad is a real neighbor
    Reuse across all meshes that share this topology.
    """
    device = faces.device
    V = int(faces.max() + 1)
    f = faces.long()

    # undirected edges (both directions), deduplicated
    e = torch.cat([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]], 0)
    e = torch.cat([e, e[:, [1, 0]]], 0)
    e = torch.unique(e, dim=0)
    src, dst = e[:, 0], e[:, 1]

    # padded adjacency table nbr: (V, D), -1 = empty
    order = torch.argsort(src)
    src, dst = src[order], dst[order]
    deg = torch.bincount(src, minlength=V)
    D = int(deg.max().clamp(min=1))
    ptr_adj = torch.zeros(V + 1, dtype=torch.long, device=device)
    ptr_adj[1:] = torch.cumsum(deg, 0)
    within = torch.arange(src.numel(), device=device) - ptr_adj[src]
    nbr = torch.full((V, D), -1, dtype=torch.long, device=device)
    nbr[src, within] = dst

    # BFS frontier expansion; collect (i, j) pairs deduped by key = i*V + j
    arange = torch.arange(V, device=device)
    rows = arange.clone()
    cols = arange.clone()                          # self loops
    frontier_i = arange.clone()
    frontier_j = arange.clone()
    seen = arange * V + arange

    def _isin(elements, test_elements):
        """Boolean mask: elements[i] in test_elements. Works on old torch (no torch.isin)."""
        if test_elements.numel() == 0:
            return torch.zeros_like(elements, dtype=torch.bool)
        t, _ = torch.sort(test_elements)
        idx = torch.searchsorted(t, elements).clamp_(max=t.numel() - 1)
        return t[idx] == elements

    for _ in range(k):
        nb = nbr[frontier_j]                        # (Ef, D)
        m = nb >= 0
        new_i = frontier_i.unsqueeze(1).expand_as(nb)[m]
        new_j = nb[m]
        key = new_i * V + new_j
        key_u = torch.unique(key)
        is_new = ~_isin(key_u, seen)
        key_new = key_u[is_new]
        if key_new.numel() == 0:
            break
        ni = torch.div(key_new, V, rounding_mode='floor')
        nj = key_new - ni * V
        rows = torch.cat([rows, ni])
        cols = torch.cat([cols, nj])
        seen = torch.cat([seen, key_new])
        frontier_i, frontier_j = ni, nj

    if not include_self:
        keep = rows != cols
        rows, cols = rows[keep], cols[keep]

    # ---- build PADDED (V, Kmax) directly ----
    order = torch.argsort(rows)                     # group pairs by source vertex
    rows, cols = rows[order], cols[order]
    deg_k = torch.bincount(rows, minlength=V)       # ring size per vertex
    Kmax = int(deg_k.max().clamp(min=1))
    ptr = torch.zeros(V + 1, dtype=torch.long, device=device)
    ptr[1:] = torch.cumsum(deg_k, 0)
    slot = torch.arange(rows.numel(), device=device) - ptr[rows]   # 0..deg-1 per row

    col_pad = torch.zeros(V, Kmax, dtype=torch.long, device=device)
    mask = torch.zeros(V, Kmax, dtype=torch.bool, device=device)
    col_pad[rows, slot] = cols
    mask[rows, slot] = True

    return {"col_pad": col_pad, "mask": mask, "num_vertices": V, "Kmax": Kmax}

########


# ---------------------------------------------------------------------------
# ONE-TIME: for each vertex, the padded set of triangles near its k-ring
# ---------------------------------------------------------------------------
def build_kring_faces(faces, k=2):
    """
    For each vertex i, collect the triangles incident to any vertex within its
    k-ring. Returns a padded (V, Fmax) face-index matrix + validity mask.
    Depends only on topology -> compute once, reuse for all meshes.
    """
    device = faces.device
    V = int(1+faces.max())
    f = faces.long()

    # reuse the vertex k-ring (padded col_pad/mask) from build_kring_neighborhood
    neigh = build_kring_neighborhood(faces, k=k, include_self=True)
    col_pad, vmask = neigh["col_pad"], neigh["mask"]        # (V, Kmax)

    # vertex -> incident faces, as a padded table
    Fn = f.shape[0]
    vf_src = f.reshape(-1)                                   # (3F,)
    vf_face = torch.arange(Fn, device=device).repeat_interleave(3)
    order = torch.argsort(vf_src)
    vf_src, vf_face = vf_src[order], vf_face[order]
    vdeg = torch.bincount(vf_src, minlength=V)
    Dmax = int(vdeg.max().clamp(min=1))
    vptr = torch.zeros(V + 1, dtype=torch.long, device=device)
    vptr[1:] = torch.cumsum(vdeg, 0)
    slot = torch.arange(vf_src.numel(), device=device) - vptr[vf_src]
    inc_face = torch.full((V, Dmax), -1, dtype=torch.long, device=device)
    inc_face[vf_src, slot] = vf_face                        # (V, Dmax) incident faces

    # gather incident faces of every k-ring vertex, dedup per source vertex
    # (V, Kmax, Dmax) -> flatten candidate faces per source vertex
    cand = inc_face[col_pad]                                # (V, Kmax, Dmax)
    valid = vmask.unsqueeze(-1) & (cand >= 0)               # (V, Kmax, Dmax)
    cand = cand.masked_fill(~valid, -1).reshape(V, -1)      # (V, Kmax*Dmax)

    # dedup each row: sort, then blank out consecutive duplicates and the -1 pad
    cand, _ = torch.sort(cand, dim=1, descending=True)      # real faces first, -1 last
    dup = torch.zeros_like(cand, dtype=torch.bool)
    dup[:, 1:] = cand[:, 1:] == cand[:, :-1]
    cand = cand.masked_fill(dup, -1)

    # compact to the max real count -> (V, Fmax)
    real = cand >= 0
    Fmax = int(real.sum(1).max().clamp(min=1))
    # move real entries to the left
    order2 = torch.argsort(real.long(), dim=1, descending=True)
    cand = torch.gather(cand, 1, order2)[:, :Fmax]
    fmask = cand >= 0
    face_pad = cand.masked_fill(~fmask, 0)

    return {"face_pad": face_pad, "mask": fmask,
            "num_vertices": V, "Fmax": Fmax}


# ---------------------------------------------------------------------------
# point-to-triangle distance (closest point on a triangle), vectorized
# ---------------------------------------------------------------------------
def _point_triangle_dist(p, a, b, c):
    """Distance from points p to triangles (a,b,c). All (...,3). Returns (...,).
    Standard region-based closest-point-on-triangle (Ericson, Real-Time Collision
    Detection)."""
    ab = b - a; ac = c - a; ap = p - a
    d1 = (ab * ap).sum(-1); d2 = (ac * ap).sum(-1)
    bp = p - b; d3 = (ab * bp).sum(-1); d4 = (ac * bp).sum(-1)
    cp = p - c; d5 = (ab * cp).sum(-1); d6 = (ac * cp).sum(-1)
    va = d3 * d6 - d5 * d4
    vb = d5 * d2 - d1 * d6
    vc = d1 * d4 - d3 * d2
    denom = (va + vb + vc)

    # barycentric coords of the closest point, computed per region then blended
    v = vb / denom.clamp_min(1e-20)
    w = vc / denom.clamp_min(1e-20)
    # start with interior face projection
    u = 1 - v - w
    cp_interior = u.unsqueeze(-1) * a + v.unsqueeze(-1) * b + w.unsqueeze(-1) * c

    # region masks (vertex/edge Voronoi regions) override the interior case
    q = cp_interior.clone()

    m = (d1 <= 0) & (d2 <= 0)                       # vertex A
    q = torch.where(m.unsqueeze(-1), a, q)
    m = (d3 >= 0) & (d4 <= d3)                       # vertex B
    q = torch.where(m.unsqueeze(-1), b, q)
    m = (d6 >= 0) & (d5 <= d6)                       # vertex C
    q = torch.where(m.unsqueeze(-1), c, q)

    tAB = d1 / (d1 - d3).clamp_min(1e-20)
    m = (vc <= 0) & (d1 >= 0) & (d3 <= 0)            # edge AB
    q = torch.where(m.unsqueeze(-1), a + tAB.unsqueeze(-1) * ab, q)
    tAC = d2 / (d2 - d6).clamp_min(1e-20)
    m = (vb <= 0) & (d2 >= 0) & (d6 <= 0)            # edge AC
    q = torch.where(m.unsqueeze(-1), a + tAC.unsqueeze(-1) * ac, q)
    tBC = (d4 - d3) / ((d4 - d3) + (d5 - d6)).clamp_min(1e-20)
    m = (va <= 0) & ((d4 - d3) >= 0) & ((d5 - d6) >= 0)   # edge BC
    q = torch.where(m.unsqueeze(-1), b + tBC.unsqueeze(-1) * (c - b), q)

    return (p - q).norm(dim=-1)


def cortical_thickness_p2t(v1, v2, faces2, faceneigh, vert_chunk=20000):
    """
    Thickness[i] = min distance from v1[i] to the m2 triangles near i's k-ring.
    v1, v2  : (V,3).  faces2 : (F,3) topology of m2 (== faces).
    faceneigh: dict from build_kring_faces.
    """
    face_pad, mask = faceneigh["face_pad"], faceneigh["mask"]
    V, Fmax = faceneigh["num_vertices"], faceneigh["Fmax"]
    f = faces2.long()
    out = torch.empty(V, dtype=v1.dtype, device=v1.device)
    INF = torch.finfo(v1.dtype).max

    for s in range(0, V, vert_chunk):
        e = min(s + vert_chunk, V)
        fp = face_pad[s:e]                          # (c, Fmax) face indices
        mk = mask[s:e]
        tri = f[fp]                                 # (c, Fmax, 3) vertex ids
        a = v2[tri[..., 0]]                         # (c, Fmax, 3)
        b = v2[tri[..., 1]]
        cc = v2[tri[..., 2]]
        p = v1[s:e][:, None, :].expand_as(a)        # (c, Fmax, 3)
        d = _point_triangle_dist(p, a, b, cc)       # (c, Fmax)
        d = d.masked_fill(~mk, INF)
        out[s:e] = d.min(dim=-1).values

    return out

#########

def compute_mean_curvature(verts, faces):
    v0 = verts[faces[:, 0]]
    v1 = verts[faces[:, 1]]
    v2 = verts[faces[:, 2]]

    def cotangent(a, b):
        return (a * b).sum(dim=1) / (torch.cross(a, b, dim=1).norm(dim=1) + 1e-8)

    cot0 = cotangent(v1 - v0, v2 - v0)
    cot1 = cotangent(v2 - v1, v0 - v1)
    cot2 = cotangent(v0 - v2, v1 - v2)

    N = verts.shape[0]
    L = torch.zeros_like(verts)

    for (i, j, cot) in [
        (faces[:, 1], faces[:, 2], cot0),
        (faces[:, 2], faces[:, 0], cot1),
        (faces[:, 0], faces[:, 1], cot2),
    ]:
        w = cot.unsqueeze(1)
        L.index_add_(0, i, w * (verts[j] - verts[i]))
        L.index_add_(0, j, w * (verts[i] - verts[j]))

    # vertex areas
    face_area = torch.cross(v1 - v0, v2 - v0, dim=1).norm(dim=1) * 0.5
    A = torch.zeros(N, device=verts.device, dtype=verts.dtype)

    for i in range(3):
        A.index_add_(0, faces[:, i], face_area / 3.0)

    Hn = L / (2.0 * A.unsqueeze(1) + 1e-8)

    # normals
    normals = torch.zeros_like(verts)
    fn = torch.cross(v1 - v0, v2 - v0, dim=1)
    for i in range(3):
        normals.index_add_(0, faces[:, i], fn)
    normals = torch.nn.functional.normalize(normals, dim=1)

    H = (Hn * normals).sum(dim=1)

    return H

######

def build_sparse_smoothing_operator(faces):
    """
    Build a sparse row-normalized adjacency operator.

    Parameters:
    - faces: LongTensor [F, 3] on desired device

    Returns:
    - operator: sparse COO tensor [V, V]
    """
    device = faces.device
    num_vertices = int(faces.max().item()) + 1

    # Build edge list
    i, j, k = faces[:, 0], faces[:, 1], faces[:, 2]

    row = torch.cat([i, j, j, k, k, i])
    col = torch.cat([j, i, k, j, i, k])

    indices = torch.stack([row, col], dim=0)

    values = torch.ones(indices.shape[1], device=device)

    # Sparse adjacency
    adj = torch.sparse_coo_tensor(
        indices, values, (num_vertices, num_vertices)
    ).coalesce()

    # Degree
    deg = torch.sparse.sum(adj, dim=1).to_dense()  # [V]

    # Avoid division by zero
    deg_inv = torch.zeros_like(deg)
    deg_inv[deg > 0] = 1.0 / deg[deg > 0]

    # Normalize values directly (row-normalization)
    row_indices = adj.indices()[0]
    norm_values = adj.values() * deg_inv[row_indices]

    operator = torch.sparse_coo_tensor(
        adj.indices(), norm_values, adj.shape
    )

    return operator.coalesce()

######

def label_areas(vertices, faces, labels_sets):
    device = vertices.device
    v0 = vertices[faces[:, 0]]
    v1 = vertices[faces[:, 1]]
    v2 = vertices[faces[:, 2]]
    cross = torch.cross(v1 - v0, v2 - v0, dim=1)
    tri_areas = 0.5 * torch.norm(cross, dim=1)  # (T,)
    per_vertex_area = torch.zeros(vertices.shape[0], device=device)
    contrib = tri_areas / 3.0
    for i in range(3):
        per_vertex_area.index_add_(0, faces[:, i], contrib)
    areas = []
    for k in range(len(labels_sets)):
        labels = labels_sets[k].clip(min=0)
        num_labels = int(labels.max().item()) + 1
        areas_k = torch.zeros(num_labels, device=device)
        areas_k.index_add_(0, labels, per_vertex_area)
        areas.append(areas_k)
    return areas

#####
def tetra_volume(a, b, c, d):
    return torch.abs(torch.einsum('ij,ij->i', a - d, torch.cross(b - d, c - d, dim=1))) / 6.0

def ribbon_volume_per_label(white_v, pial_v, faces, labels_sets):
    f = faces
    w0, w1, w2 = white_v[f[:, 0]], white_v[f[:, 1]], white_v[f[:, 2]]
    p0, p1, p2 = pial_v[f[:, 0]], pial_v[f[:, 1]], pial_v[f[:, 2]]
    v1 = tetra_volume(w0, w1, w2, p0)
    v2 = tetra_volume(w1, w2, p1, p0)
    v3 = tetra_volume(w2, p2, p1, p0)
    face_vol = v1 + v2 + v3
    volumes = []
    for k in range(len(labels_sets)):
        labels = labels_sets[k].clip(min=0)
        num_labels = int(labels.max().item()) + 1
        face_labels = labels[f]
        expanded_labels = face_labels.reshape(-1)  # (F*3,)
        expanded_volumes = face_vol.repeat_interleave(3) / 3  # (F*3,)
        volumes.append(torch.bincount(expanded_labels, weights=expanded_volumes, minlength=num_labels))
    return volumes

#######
def compute_thickness_and_curvature(w, p, w_np, p_np, FSavT, M_mapping_inv, FSavTupTorch, smoothing_operator, k_ring):
    if w is None:
        thick_np = curv = curv_pial = curv_np = curv_pial_np = w_up_np = p_up_np = None
    else:
        w_up_np = M_mapping_inv @ w_np
        w_up = torch.tensor(w_up_np, device=FSavTupTorch.device, dtype=torch.float32)
        p_up_np = M_mapping_inv @ p_np
        p_up = torch.tensor(p_up_np, device=FSavTupTorch.device, dtype=torch.float32)

        thick = 0.5 * cortical_thickness_p2t(w_up, p_up, FSavTupTorch, k_ring) + 0.5 * cortical_thickness_p2t(p_up, w_up, FSavTupTorch, k_ring)
        thick_np = thick.detach().cpu().numpy()

        curv = compute_mean_curvature(w_up, FSavTupTorch)[..., None]
        for _ in range(10):
            curv = torch.sparse.mm(smoothing_operator, curv)
        curv = curv.squeeze()
        curv_np = curv.detach().cpu().numpy()

        curv_pial = compute_mean_curvature(p_up, FSavTupTorch)[..., None]
        for _ in range(10):
            curv_pial = torch.sparse.mm(smoothing_operator, curv_pial)
        curv_pial = curv_pial.squeeze()
        curv_pial_np = curv_pial.detach().cpu().numpy()

    return thick_np, curv, curv_pial, curv_np, curv_pial_np, w_up_np, p_up_np

##########

def paint_ribbon_columns_vote(white, pial, labels, grid_shape,
                              ribbon=None, n_samples=6, num_labels=None,
                              chunk=2_000_000):
    """Same as paint_ribbon_columns but each voxel takes the most frequent label
    among the column samples that land in it."""
    device = white.device
    dims = [int(s) for s in grid_shape]
    V = white.shape[0]
    if num_labels is None:
        num_labels = int(labels.max()) + 1
    nvox = dims[0] * dims[1] * dims[2]

    # counts[label, voxel] accumulated as a flat (num_labels * nvox) tensor is too big;
    # instead accumulate votes into a dict-like scatter on a (nvox,) argmax via bincount.
    # We keep per-voxel best via two passes: tally, then argmax. For low memory we use
    # a running "count of current best" scheme.
    t = torch.linspace(0.0, 1.0, n_samples, device=device, dtype=white.dtype)

    # gather all (voxel_flat, label) pairs first (chunked), then reduce.
    vox_all, lab_all = [], []
    D = torch.tensor(dims, device=device)
    for s in range(0, V, chunk):
        w = white[s:s + chunk]; p = pial[s:s + chunk]; lab = labels[s:s + chunk]
        c = w.shape[0]
        pts = w[:, None, :] + t[None, :, None] * (p - w)[:, None, :]
        idx = pts.round().long().reshape(-1, 3)
        lab_rep = lab[:, None].expand(c, n_samples).reshape(-1)
        inb = ((idx >= 0) & (idx < D)).all(1)
        idx, lab_rep = idx[inb], lab_rep[inb]
        if ribbon is not None:
            inr = ribbon[idx[:, 0], idx[:, 1], idx[:, 2]]
            idx, lab_rep = idx[inr], lab_rep[inr]
        flat = (idx[:, 0] * dims[1] + idx[:, 1]) * dims[2] + idx[:, 2]
        vox_all.append(flat); lab_all.append(lab_rep)

    flat = torch.cat(vox_all); lab_rep = torch.cat(lab_all)

    # majority: key = voxel * num_labels + label, count, then argmax per voxel
    key = flat * num_labels + lab_rep
    ukey, cnt = torch.unique(key, return_counts=True)
    uvox = torch.div(ukey, num_labels, rounding_mode='floor')
    ulab = ukey - uvox * num_labels
    # each voxel gets its most frequent label; ties go to the lowest label, so the result is repeatable
    most = torch.zeros(nvox, dtype=cnt.dtype, device=device).scatter_reduce(0, uvox, cnt, 'amax')
    wins = cnt == most[uvox]
    labvol = torch.zeros(nvox, dtype=torch.long, device=device)
    labvol = labvol.scatter_reduce(0, uvox[wins], ulab[wins], 'amin', include_self=False)
    return labvol.view(dims)

#########

def densify_columns(white, pial, labels, faces, samples_per_voxel=1.5):
    """
    Add per-triangle interior samples so painted columns tile the sheet densely.
    Returns (white_d, pial_d, labels_d) = originals + face-interior samples.
    Label of an interior sample = label of its nearest triangle vertex (barycentric).
    """
    device, dtype = white.device, white.dtype
    f = faces.long()
    w0, w1, w2 = white[f[:, 0]], white[f[:, 1]], white[f[:, 2]]
    p0, p1, p2 = pial[f[:, 0]],  pial[f[:, 1]],  pial[f[:, 2]]
    l0, l1, l2 = labels[f[:, 0]], labels[f[:, 1]], labels[f[:, 2]]

    # #samples per triangle ~ area * density^2 (area in voxel^2, using white sheet)
    e1, e2 = w1 - w0, w2 - w0
    area = 0.5 * torch.cross(e1, e2, dim=-1).norm(dim=-1)
    n = torch.clamp((area * samples_per_voxel ** 2).ceil().long(), min=1)

    tri = torch.repeat_interleave(torch.arange(f.shape[0], device=device), n)
    g = torch.Generator(device=device).manual_seed(0)  # fixed seed: same scan, same parcellation
    r1 = torch.rand(tri.shape[0], device=device, dtype=dtype, generator=g)
    r2 = torch.rand(tri.shape[0], device=device, dtype=dtype, generator=g)
    over = r1 + r2 > 1.0
    r1[over], r2[over] = 1 - r1[over], 1 - r2[over]
    b0 = 1 - r1 - r2               # barycentric coords (b0,r1,r2)

    # interpolate white & pial endpoints at the barycentric sample
    W = b0[:, None] * w0[tri] + r1[:, None] * w1[tri] + r2[:, None] * w2[tri]
    P = b0[:, None] * p0[tri] + r1[:, None] * p1[tri] + r2[:, None] * p2[tri]

    # label = nearest vertex in barycentric sense (largest of b0,r1,r2)
    bary = torch.stack([b0, r1, r2], 1)          # (M,3)
    pick = bary.argmax(1)                        # 0,1,2
    lab_tri = torch.stack([l0[tri], l1[tri], l2[tri]], 1)
    L = lab_tri[torch.arange(tri.shape[0], device=device), pick]

    white_d = torch.cat([white, W], 0)
    pial_d  = torch.cat([pial,  P], 0)
    labels_d = torch.cat([labels, L], 0)
    return white_d, pial_d, labels_d

#####

def fill_ribbon_gaps(labvol, ribbon, connectivity=6, max_iter=20):
    device = labvol.device
    out = labvol.clone()
    ribbon = ribbon.bool()
    k = 3
    if connectivity == 6:
        # cross-shaped kernel; keep only face neighbors + center
        ker = torch.zeros(1, 1, 3, 3, 3, device=device)
        ker[0, 0, 1, 1, 1] = 1
        ker[0, 0, 0, 1, 1] = ker[0, 0, 2, 1, 1] = 1
        ker[0, 0, 1, 0, 1] = ker[0, 0, 1, 2, 1] = 1
        ker[0, 0, 1, 1, 0] = ker[0, 0, 1, 1, 2] = 1

    for _ in range(max_iter):
        todo = ribbon & (out == 0)
        if not todo.any():
            break

        v = out.float()[None, None]                       # (1,1,X,Y,Z)
        if connectivity == 26:
            dil = torch.nn.functional.max_pool3d(v, k, stride=1, padding=1)[0, 0]
        else:
            # masked max over the 6-neighborhood: max_pool with -inf outside kernel
            # emulate by max over the 6 shifted copies
            dil = torch.zeros_like(out).float()
            dil = torch.maximum(dil, out.float())
            for dim in (0, 1, 2):
                dil = torch.maximum(dil, torch.roll(out, 1, dims=dim).float())
                dil = torch.maximum(dil, torch.roll(out, -1, dims=dim).float())

        newly = todo & (dil > 0)
        if not newly.any():
            break
        out[newly] = dil[newly].long()

    return out

#######

def paint_cortical_labels_vol(ribbon_guess, w_vox, p_vox, idx_t, FSavT, L_annots, seg_parcs, label_shifts, wm_lab):

    lv_lab = wm_lab + 2
    ilv_lab = wm_lab + 3

    if False:
        maskP, info = voxelize_mesh_interior(p_vox - idx_t, FSavT, ribbon_guess.shape, M_approx=None, return_info=True)
        maskW, info = voxelize_mesh_interior(w_vox - idx_t, FSavT, ribbon_guess.shape, M_approx=None, return_info=True)
    else: # peace of mind
        maskP, info = voxelize_mesh_interior((p_vox - idx_t).to(torch.float64), FSavT, ribbon_guess.shape, M_approx=None, return_info=True)
        maskW, info = voxelize_mesh_interior((w_vox - idx_t).to(torch.float64), FSavT, ribbon_guess.shape, M_approx=None, return_info=True)

    band_mask = iterative_maxpool3d_6n_via_axes(ribbon_guess.float()[None, None, ...]).squeeze() > 0
    ribbon = (maskP & ~maskW) & band_mask

    for p in range(len(seg_parcs)):
        wd, pd, ld = densify_columns(w_vox - idx_t, p_vox - idx_t, L_annots[p], FSavT)
        labvol = paint_ribbon_columns_vote(wd, pd, ld, ribbon.shape, ribbon=ribbon)
        labvol = fill_ribbon_gaps(labvol, ribbon)
        seg_parcs[p][ribbon] = labvol[ribbon] + label_shifts[p]

        # clean wrong CSF / WM voxels
        # csf is easy
        seg_parcs[p][(seg_parcs[p] == 24) & (maskW)] = wm_lab
        # wm is a bit harder... the final label may be 24 but also (inf) lat vent. We use the closest
        labvol = torch.zeros_like(seg_parcs[p])
        labvol[seg_parcs[p] == 24] = 24
        labvol[seg_parcs[p] == lv_lab] = lv_lab
        labvol[seg_parcs[p] == ilv_lab] = ilv_lab
        labvol = fill_ribbon_gaps(labvol, torch.ones_like(seg_parcs[p], dtype=torch.bool), connectivity=6)
        to_paint = (seg_parcs[p] == wm_lab) & (~maskP)
        seg_parcs[p][to_paint] = labvol[to_paint]

    return seg_parcs


########

"""
Solid interior voxelization of a closed (genus-0) triangle mesh, robust to
self-intersections and self-contact ("kissing" sulcal banks). Pure PyTorch,
single mesh, no external dependencies.

Bulk: signed-crossing rasterizer -> integer winding volume. Deep sulcal CSF is
left empty (winding 0) as a bulk property. Streaks (the reverse-cumsum failure
mode) are detected via a per-column closure invariant and repaired by an
escalating ladder:

  L0  3-axis majority vote     (masks isolated single-axis streaks)
  L1  closure detection        (sum of signed crossings per column must be 0)
  L2  jittered re-cast         (re-rasterize defective columns off-degeneracy)
  L3  GWN column backstop       (exact, ray-free -> streak-proof guarantee)

Coordinates: continuous VOXEL-INDEX space (a vertex at voxel (i,j,k) has
coordinate (i,j,k)). Vertices are assumed already in this space.
"""


# ---------------------------------------------------------------------------
# perturbation (precision/extent aware; voxel spacing is 1)
# ---------------------------------------------------------------------------
def _perturb_vector(v, base=1e-4):
    eps = torch.finfo(v.dtype).eps
    s = max(base, 8.0 * eps * float(v.abs().max()))
    return s * torch.tensor([math.sqrt(2) - 1, math.sqrt(3) - 1, math.sqrt(5) - 2],
                            dtype=v.dtype, device=v.device)


def _project_axes(axis):
    o = [d for d in range(3) if d != axis]
    return o[0], o[1], axis


# ---------------------------------------------------------------------------
# crossing grid for ONE axis: acc (Na,Nb,Nh) in (a,b,h) layout, BEFORE cumsum.
# No face rejection (perturbation guarantees denom != 0).
# ---------------------------------------------------------------------------
def _crossing_grid(vertices, faces, cdims, axis, candidate_budget):
    device, dtype = vertices.device, vertices.dtype
    ax_a, ax_b, ax_h = _project_axes(axis)
    Na, Nb, Nh = cdims[ax_a], cdims[ax_b], cdims[ax_h]

    fa = faces.long()
    v0, v1, v2 = vertices[fa[:, 0]], vertices[fa[:, 1]], vertices[fa[:, 2]]
    a0, b0, h0 = v0[:, ax_a], v0[:, ax_b], v0[:, ax_h]
    a1, b1, h1 = v1[:, ax_a], v1[:, ax_b], v1[:, ax_h]
    a2, b2, h2 = v2[:, ax_a], v2[:, ax_b], v2[:, ax_h]

    denom = a0 * (b1 - b2) + a1 * (b2 - b0) + a2 * (b0 - b1)

    amin = torch.minimum(torch.minimum(a0, a1), a2)
    amax = torch.maximum(torch.maximum(a0, a1), a2)
    bmin = torch.minimum(torch.minimum(b0, b1), b2)
    bmax = torch.maximum(torch.maximum(b0, b1), b2)

    ia0 = torch.ceil(amin).long().clamp_(0, Na)
    ia1 = torch.floor(amax).long().clamp_(-1, Na - 1)
    jb0 = torch.ceil(bmin).long().clamp_(0, Nb)
    jb1 = torch.floor(bmax).long().clamp_(-1, Nb - 1)
    na = (ia1 - ia0 + 1).clamp_min_(0)
    nb = (jb1 - jb0 + 1).clamp_min_(0)
    count = na * nb

    acc = torch.zeros(Na * Nb * Nh, dtype=dtype, device=device)
    Fn = fa.shape[0]
    if Fn == 0:
        return acc.view(Na, Nb, Nh)

    cum = torch.cumsum(count, 0)
    off = cum - count
    cum_cpu = cum.cpu()

    bnd, s = [0], 0
    while s < Fn:
        base = 0 if s == 0 else int(cum_cpu[s - 1])
        e = int(torch.searchsorted(cum_cpu, torch.tensor(base + candidate_budget),
                                   right=True))
        e = min(max(e, s + 1), Fn)
        bnd.append(e)
        s = e

    for s, e in zip(bnd[:-1], bnd[1:]):
        c = count[s:e]
        tot = int(c.sum())
        if tot == 0:
            continue
        loc_off = off[s:e] - off[s]
        tri = torch.repeat_interleave(torch.arange(e - s, device=device), c)
        local = torch.arange(tot, device=device) - loc_off[tri]
        nb_c = nb[s:e][tri]
        di = torch.div(local, nb_c, rounding_mode="floor")
        dj = local - di * nb_c
        ia = ia0[s:e][tri] + di
        jb = jb0[s:e][tri] + dj
        pa, pb = ia.to(dtype), jb.to(dtype)

        A0, B0, H0 = a0[s:e][tri], b0[s:e][tri], h0[s:e][tri]
        A1, B1, H1 = a1[s:e][tri], b1[s:e][tri], h1[s:e][tri]
        A2, B2, H2 = a2[s:e][tri], b2[s:e][tri], h2[s:e][tri]
        D = denom[s:e][tri]

        w0 = ((B1 - B2) * (pa - A2) + (A2 - A1) * (pb - B2)) / D
        w1 = ((B2 - B0) * (pa - A2) + (A0 - A2) * (pb - B2)) / D
        w2 = 1.0 - w0 - w1
        ins = (w0 >= 0) & (w1 >= 0) & (w2 >= 0)

        w0, w1, w2 = w0[ins], w1[ins], w2[ins]
        H0, H1, H2 = H0[ins], H1[ins], H2[ins]
        ia, jb = ia[ins], jb[ins]
        s_sign = torch.sign(D[ins])

        h_cross = w0 * H0 + w1 * H1 + w2 * H2
        k = torch.floor(h_cross).long()
        keep = (k >= 0) & (k < Nh)                 # crop margin => nothing clipped
        k = k[keep]
        ia, jb, s_sign = ia[keep], jb[keep], s_sign[keep]

        flat = (ia * Nb + jb) * Nh + k
        acc.index_add_(0, flat, s_sign)

    return acc.view(Na, Nb, Nh)                    # (a,b,h)


# ---------------------------------------------------------------------------
# escalating streak repair for one axis (L1 closure + L2 jittered re-cast)
# ---------------------------------------------------------------------------
def _repair_axis(acc, vertices, faces, cdims, axis, candidate_budget, n_jitter):
    Na, Nb, Nh = acc.shape
    bad = acc.sum(-1).round() != 0                 # (Na,Nb); nonzero => streaked column
    if not bad.any() or n_jitter <= 0:
        return acc, bad

    g = torch.Generator(device="cpu").manual_seed(0)
    for _ in range(n_jitter):
        if not bad.any():
            break
        jit = (0.3 * (torch.rand(3, generator=g).to(vertices) - 0.5))
        acc_j = _crossing_grid(vertices + jit, faces, cdims, axis, candidate_budget)
        newbad = acc_j.sum(-1).round() != 0
        fixed = bad & (~newbad)
        if fixed.any():
            acc[fixed] = acc_j[fixed]              # replace only now-closed columns
        bad = bad & newbad
    return acc, bad


def _winding_from_acc(acc):
    return torch.flip(torch.cumsum(torch.flip(acc, [2]), 2), [2])


# ---------------------------------------------------------------------------
# GWN backstop (exact, ray-free): single pair-budget knob
# ---------------------------------------------------------------------------
def generalized_winding_number(points, vertices, faces,
                               pair_budget=200_000, face_chunk=50_000):
    dtype = torch.float64 if vertices.dtype == torch.float64 else torch.float32
    Vd = vertices.to(dtype)
    fa = faces.long()
    A, B, C = Vd[fa[:, 0]], Vd[fa[:, 1]], Vd[fa[:, 2]]
    out = torch.zeros(points.shape[0], dtype=dtype, device=points.device)
    inv4pi = 1.0 / (4.0 * math.pi)
    fchunk = min(face_chunk, max(fa.shape[0], 1))
    pchunk = max(1, pair_budget // fchunk)
    for ps in range(0, points.shape[0], pchunk):
        p = points[ps:ps + pchunk].to(dtype)
        acc = torch.zeros(p.shape[0], dtype=dtype, device=p.device)
        for fs in range(0, fa.shape[0], fchunk):
            a = A[fs:fs + fchunk][None] - p[:, None]
            b = B[fs:fs + fchunk][None] - p[:, None]
            c = C[fs:fs + fchunk][None] - p[:, None]
            la, lb, lc = a.norm(dim=-1), b.norm(dim=-1), c.norm(dim=-1)
            num = (a * torch.cross(b, c, dim=-1)).sum(-1)
            den = (la * lb * lc + (a * b).sum(-1) * lc
                   + (b * c).sum(-1) * la + (c * a).sum(-1) * lb)
            acc += 2.0 * torch.atan2(num, den).sum(-1)
        out[ps:ps + pchunk] = acc * inv4pi
    return out


# ---------------------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------------------
def voxelize_mesh_interior(
    vertices, faces, grid_shape,
    M_approx=None,                       # optional; used only for QC dice
    bulk_vote=True,
    axis=2,                              # used when bulk_vote=False
    refine_streaks=True, n_jitter=3,
    margin=2,
    perturb_base=1e-4,
    candidate_budget=120_000,           # rasterizer scratch (~22 MB)
    gwn_pair_budget=200_000, gwn_face_chunk=50_000,   # GWN scratch (~22 MB)
    threshold=0.5,
    return_info=False,
):
    """Boolean solid-interior volume of shape `grid_shape` (nonzero-winding).

    Single mesh in voxel-index coordinates. Robust to self-intersection and
    self-contact; deep sulcal CSF stays empty. Streaks are detected via the
    per-column closure invariant and repaired by an escalating ladder.
    """
    dtype = torch.float64 if vertices.dtype == torch.float64 else torch.float32
    device = vertices.device
    dims = [int(s) for s in grid_shape]
    faces = faces.long()

    # ---- bounding-box crop (+margin): small volumes, exact closure, faster ----
    vmin = torch.floor(vertices.min(0).values).long() - margin
    vmax = torch.ceil(vertices.max(0).values).long() + margin
    lo = torch.clamp(vmin, min=torch.zeros(3, dtype=torch.long, device=device))
    hi = torch.minimum(vmax + 1, torch.tensor(dims, device=device))
    cdims = [int(x) for x in (hi - lo)]

    # single generic perturbation, in cropped frame
    v = vertices.to(dtype) - lo.to(dtype)
    hi_c = torch.tensor(cdims, dtype=dtype, device=device) - 1.0
    v = torch.clamp(v, min=torch.zeros(3, dtype=dtype, device=device), max=hi_c)
    d = _perturb_vector(v, perturb_base)
    v = v - d

    axes = (0, 1, 2) if bulk_vote else (axis,)
    votes = torch.zeros(cdims, dtype=torch.uint8, device=device)
    survivors = torch.zeros(cdims, dtype=torch.bool, device=device)
    n_bad_total = 0

    for ax in axes:
        ax_a, ax_b, ax_h = _project_axes(ax)
        order = [ax_a, ax_b, ax_h]
        perm = [order.index(dd) for dd in range(3)]

        acc = _crossing_grid(v, faces, cdims, ax, candidate_budget)     # (a,b,h)
        if refine_streaks:
            acc, bad = _repair_axis(acc, v, faces, cdims, ax, candidate_budget, n_jitter)
            n_bad_total += int(bad.sum())
            if bad.any():
                surv_abh = bad[:, :, None].expand(-1, -1, cdims[ax_h])
                survivors |= surv_abh.permute(*perm)

        winding_abh = _winding_from_acc(acc)
        inside = (winding_abh.abs() >= threshold).permute(*perm).to(torch.uint8)
        votes += inside

    mask_c = votes >= 2 if bulk_vote else votes >= 1

    # ---- L3: exact GWN backstop on voxels in still-defective columns ----
    n_backstop = 0
    if survivors.any():
        idx = torch.nonzero(survivors, as_tuple=False)                  # cropped coords
        w = generalized_winding_number(idx.to(dtype), v + d, faces,     # same mesh
                                       pair_budget=gwn_pair_budget,
                                       face_chunk=gwn_face_chunk)
        mask_c[idx[:, 0], idx[:, 1], idx[:, 2]] = w.abs() >= threshold
        n_backstop = int(idx.shape[0])

    # ---- paste cropped mask into full grid (outside crop is exterior) ----
    mask = torch.zeros(dims, dtype=torch.bool, device=device)
    mask[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]] = mask_c

    if not return_info:
        return mask
    info = {"crop_dims": cdims, "defective_columns": n_bad_total,
            "backstop_voxels": n_backstop}
    if M_approx is not None:
        inter = (mask & M_approx.bool()).sum()
        info["dice"] = float(2 * inter / (mask.sum() + M_approx.sum()).clamp_min(1))
    return mask, info
