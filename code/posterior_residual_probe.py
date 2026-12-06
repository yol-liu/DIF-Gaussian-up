"""Oracle probe of GT information in a deterministic posterior mean."""

from dataclasses import dataclass

import torch
from torch import nn

from models.dense_probability import context_inputs, observation_descriptor
from models.gt_encoder import GTEncoder
from models.latent_np import LocalLatentGrid
from models.utils import index_3d


@dataclass(frozen=True)
class ProbeContext:
    data: dict
    features: dict
    pooled: torch.Tensor
    grid: torch.Tensor | None = None


@dataclass(frozen=True)
class SpatialGTFeatures:
    pooled: torch.Tensor
    volume: torch.Tensor


@dataclass(frozen=True)
class SpatialPosteriorMean:
    global_mean: torch.Tensor
    local_grid: torch.Tensor


@dataclass(frozen=True)
class PreparedQuery:
    features: torch.Tensor
    baseline: torch.Tensor


class PosteriorResidualProbe(nn.Module):
    """Train a residual through the GT posterior with the sparse decoder frozen."""

    def __init__(self, backbone, latent_dim=64, hidden_dim=64, local_dim=0, grid_res=4,
                 spatial_only=False):
        super().__init__()
        if getattr(backbone, 'use_latent', False):
            raise ValueError('A deterministic DIF-Gaussian backbone is required')
        if latent_dim < 1 or hidden_dim < 1 or local_dim < 0 or grid_res < 1:
            raise ValueError('Invalid latent or hidden dimensions or grid resolution')
        self.local_dim = local_dim
        self.backbone = backbone.requires_grad_(False).eval()
        self.gt_encoder = GTEncoder(out_ch=32)
        self.spatial_only = spatial_only
        if spatial_only:
            if not local_dim:
                raise ValueError('Spatial-only reconstruction requires local_dim > 0')
            self.grid_geometry = LocalLatentGrid(32, latent_dim, local_dim, grid_res=grid_res)
            del self.grid_geometry.prior_net, self.grid_geometry.delta_net
            self.grid_geometry.coordinate_convention = 'cell_centers'
            self.local_head = nn.Sequential(nn.AdaptiveAvgPool3d(grid_res), nn.Conv3d(32, local_dim, 1))
            self.residual_decoder = nn.Sequential(
                nn.Conv1d(local_dim + 3, hidden_dim, 1), nn.SiLU(),
                nn.Conv1d(hidden_dim, hidden_dim, 1), nn.SiLU(), nn.Conv1d(hidden_dim, 1, 1))
            nn.init.zeros_(self.residual_decoder[-1].weight)
            nn.init.zeros_(self.residual_decoder[-1].bias)
            return
        self.posterior_head = nn.Sequential(
            nn.Linear(backbone.image_encoder.ds_ch + 7 + self.gt_encoder.out_ch, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, latent_dim),
        )
        self.residual_basis = nn.Sequential(
            nn.Conv1d(2 * backbone.image_encoder.out_ch + 3, hidden_dim, kernel_size=1),
            nn.SiLU(),
            nn.Conv1d(hidden_dim, latent_dim, kernel_size=1),
        )
        nn.init.zeros_(self.residual_basis[-1].weight)
        nn.init.zeros_(self.residual_basis[-1].bias)
        self.latent_scale = latent_dim ** -0.5
        if self.local_dim:
            context_dim = backbone.image_encoder.ds_ch
            self.grid_geometry = LocalLatentGrid(context_dim, latent_dim, local_dim, grid_res=grid_res)
            del self.grid_geometry.prior_net, self.grid_geometry.delta_net
            self.grid_geometry.coordinate_convention = 'cell_centers'
            self.local_head = nn.Sequential(
                nn.Conv3d(context_dim + latent_dim + self.gt_encoder.out_ch, hidden_dim, kernel_size=1),
                nn.SiLU(),
                nn.Conv3d(hidden_dim, local_dim, kernel_size=1),
            )
            self.local_residual_basis = nn.Conv1d(hidden_dim, local_dim, kernel_size=1)
            nn.init.zeros_(self.local_residual_basis.weight)
            nn.init.zeros_(self.local_residual_basis.bias)
            self.local_scale = local_dim ** -0.5

    def train(self, mode=True):
        super().train(mode)
        self.backbone.eval()
        return self

    @torch.no_grad()
    def encode_context(self, batch):
        data = {key: value for key, value in context_inputs(batch).items()
                if key not in self.backbone.registered_point_keys}
        data = self.backbone.prepare_views(data)
        features = self.backbone.encode_projs(data)
        if self.spatial_only:
            return ProbeContext(data, features, None)
        pooled = torch.cat([features['anchor_feats'].mean(-1), observation_descriptor(data)], dim=-1)
        grid = (self.grid_geometry.pool_anchors_to_grid(features['anchor_feats'], data['points_gs'])
                if self.local_dim else None)
        return ProbeContext(data, features, pooled, grid)

    def encode_gt(self, gt_volume):
        features = self.gt_encoder(gt_volume)
        if self.spatial_only:
            return features['feat_volume']
        if not self.local_dim:
            return features['gt_global_feat']
        return SpatialGTFeatures(features['gt_global_feat'], features['feat_volume'])

    def infer_posterior_mean(self, context, gt_features):
        if self.spatial_only:
            return self.local_head(gt_features)
        gt_pooled = gt_features.pooled if self.local_dim else gt_features
        global_mean = self.posterior_head(torch.cat([context.pooled, gt_pooled], dim=-1))
        if not self.local_dim:
            return global_mean
        anchors = context.data['points_gs']
        gt_anchors = index_3d(gt_features.volume, anchors * 2.0 - 1.0)
        gt_grid = self.grid_geometry.pool_anchors_to_grid(gt_anchors, anchors)
        global_grid = global_mean[..., None, None, None].expand(-1, -1, *context.grid.shape[-3:])
        local_grid = self.local_head(torch.cat([context.grid, gt_grid, global_grid], dim=1))
        return SpatialPosteriorMean(global_mean, local_grid)

    @torch.no_grad()
    def prepare_query(self, context, query):
        query_data = {key: query[key] for key in self.backbone.registered_point_keys if key in query}
        data = {**context.data, **query_data}
        if self.spatial_only:
            return PreparedQuery(data['points'].transpose(1, 2),
                                 self.backbone.forward_points(context.features, data))
        decoder_inputs = []

        def collect_inputs(_decoder, inputs):
            decoder_inputs.append(inputs[0])

        # Reuse the exact sparse decoder path and capture its fused query features once.
        with self.backbone.point_decoder.register_forward_pre_hook(collect_inputs):
            baseline = self.backbone.forward_points(context.features, data)
        point_features, = decoder_inputs
        features = torch.cat([point_features, data['points'].transpose(1, 2)], dim=1)
        return PreparedQuery(features, baseline)

    def decode_prepared(self, prepared, z=None):
        if z is None:
            return prepared.baseline
        if self.spatial_only:
            points = prepared.features.transpose(1, 2)
            local = self.grid_geometry.interpolate_to_anchors(z, points).transpose(1, 2)
            return prepared.baseline + self.residual_decoder(torch.cat([local, prepared.features], dim=1))
        if self.local_dim:
            hidden = self.residual_basis[1](self.residual_basis[0](prepared.features))
            basis = self.residual_basis[-1](hidden)
            global_residual = (basis * z.global_mean.unsqueeze(-1)).sum(dim=1, keepdim=True) * self.latent_scale
            points = prepared.features[:, -3:].transpose(1, 2)
            local = self.grid_geometry.interpolate_to_anchors(z.local_grid, points).transpose(1, 2)
            local_residual = (self.local_residual_basis(hidden) * local).sum(dim=1, keepdim=True) * self.local_scale
            return prepared.baseline + global_residual + local_residual
        basis = self.residual_basis(prepared.features)
        residual = (basis * z.unsqueeze(-1)).sum(dim=1, keepdim=True) * self.latent_scale
        return prepared.baseline + residual
