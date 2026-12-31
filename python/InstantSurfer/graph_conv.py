import torch
import torch.nn as nn


class CoupledSurfaceGCNLayer(nn.Module):
    def __init__(self, in_features, out_features, num_vertices, base_edges, last_layer_output_init_to_zeros=False):
        """
        Args:
            in_features: Number of input features per vertex.
            out_features: Number of output features per vertex.
            num_vertices (int): Number of vertices in a SINGLE mesh (N).
                                The layer will process graphs of size 2N.
            base_edges (Tensor): Shape (E, 2) containing the undirected
                                 edges for the standard fsaverage mesh.
        """
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.num_vertices = num_vertices

        # Trainable parameters
        if last_layer_output_init_to_zeros:
            self.weight_self = nn.Parameter(1e-6 * torch.randn([in_features, out_features]), requires_grad=True)
            self.weight_intra = nn.Parameter(1e-6 * torch.randn([in_features, out_features]), requires_grad=True)
            self.weight_cross = nn.Parameter(1e-6 * torch.randn([in_features, out_features]), requires_grad=True)
            self.bias = nn.Parameter(1e-6 * torch.randn(out_features), requires_grad=True)
        else:
            self.weight_self = nn.Parameter(1e-2 * torch.randn([in_features, out_features]), requires_grad=True)
            self.weight_intra = nn.Parameter(1e-2 * torch.randn([in_features, out_features]), requires_grad=True)
            self.weight_cross = nn.Parameter(1e-2 * torch.randn([in_features, out_features]), requires_grad=True)
            self.bias = nn.Parameter(1e-2 * torch.randn(out_features), requires_grad=True)
        # Precompute the sparse normalized adjacency matrix
        # This takes advantage of the fixed fsaverage topology
        A_intra, A_cross = self._build_coupled_adjacency(num_vertices, base_edges)

        self.register_buffer('A_intra', A_intra)
        self.register_buffer('A_cross', A_cross)



    def _build_coupled_adjacency(self, N, base_edges):
        device = base_edges.device

        # 1. Intra-mesh edges
        # Pial mesh uses nodes [0, N-1], WM mesh uses nodes [N, 2N-1]
        wm_edges = base_edges
        wm_edges_rev = base_edges[:, [1, 0]]
        pial_edges = base_edges + N
        pial_edges_rev = pial_edges[:, [1, 0]]
        intra_edges = torch.cat([wm_edges, wm_edges_rev, pial_edges, pial_edges_rev], dim=0)

        # 2. Inter-mesh "virtual" edges (Pial <-> WM)
        nodes = torch.arange(N, device=device)
        cross_edges = torch.cat([
            torch.stack([nodes, nodes + N], dim=1),
            torch.stack([nodes + N, nodes], dim=1)
        ], dim=0)

        def _normalize(edges):
            # Create unnormalized adjacency matrix
            values = torch.ones(edges.shape[0], device=device)
            A = torch.sparse_coo_tensor(edges.T, values, (2 * N, 2 * N)).coalesce()
            # Extract coalesced indices and values
            indices = A.indices()
            v = A.values()
            # Compute Degree matrix D
            # Since the graph is unweighted, bincounting the source nodes gives the degree
            degree = torch.bincount(indices[0], weights=v, minlength=2 * N)
            # Compute D^{-1/2}
            d_inv_sqrt = torch.pow(degree, -0.5)
            d_inv_sqrt[torch.isinf(d_inv_sqrt)] = 0.0
            norm_values = v * d_inv_sqrt[indices[0]] * d_inv_sqrt[indices[1]]
            return torch.sparse_coo_tensor(indices, norm_values, (2 * N, 2 * N)).coalesce()

        A_intra = _normalize(intra_edges)
        A_cross = _normalize(cross_edges)

        return A_intra, A_cross


    def forward(self, x):
        """
        Args:
            x: Tensor of shape (Batch, 2*N, in_features)
               The sequence is [Pial_Vertices, WM_Vertices] concatenated.
        """
        if True:
        #with torch.autocast(device_type='cuda', enabled=False):
            B, V, F = x.shape
            twoN = 2 * self.num_vertices

            # Self message: dense per-node transform
            self_msg = torch.matmul(x, self.weight_self)  # (B, V, Fout)
            h_intra = torch.matmul(x, self.weight_intra)  # (B, V, Fout)
            h_cross = torch.matmul(x, self.weight_cross)  # (B, V, Fout)
            h_intra_perm = h_intra.permute(1, 0, 2).reshape(V, B * self.out_features)
            h_cross_perm = h_cross.permute(1, 0, 2).reshape(V, B * self.out_features)

            # Perform sparse matrix multiplication, one mesh pair at a time
            if (V == twoN):
                out_intra = torch.sparse.mm(self.A_intra, h_intra_perm)
                out_cross = torch.sparse.mm(self.A_cross, h_cross_perm)
            else:
                top_intra = torch.sparse.mm(self.A_intra, h_intra_perm[:twoN, :])
                bot_intra = torch.sparse.mm(self.A_intra, h_intra_perm[twoN:, :])
                out_intra = torch.cat([top_intra, bot_intra], dim=0)

                top_cross = torch.sparse.mm(self.A_cross, h_cross_perm[:twoN, :])
                bot_cross = torch.sparse.mm(self.A_cross, h_cross_perm[twoN:, :])
                out_cross = torch.cat([top_cross, bot_cross], dim=0)

            neigh_msg = (out_intra + out_cross).reshape(V, B, self.out_features).permute(1, 0, 2)

            # Combine self + neighbors + bias
            out = self_msg + neigh_msg + self.bias

            return out + self.bias
