"""GPU cone-beam FBP producing a coarse CT from sparse views.

Backprojection reuses the calibrated GeometryAdapter forward projection math:
voxel centers are mapped to detector uv with the exact same model that
generated the projections, so the reconstruction grid stays consistent with
the scanner calibration. FDK-style pipeline: cosine weighting -> Ram-Lak
filter along u -> (DSO/depth)^2-weighted backprojection.

The output is a rough attenuation volume rescaled to the uint8 GT range
[0, 255]; it is meant as an amortized prior input (same GTEncoder as the
posterior), not a diagnostic reconstruction.
"""

import torch
import torch.nn.functional as F

from geometry_adapter import GeometryAdapter


def _ramp_filter(n, device, dtype):
    """Hann-tapered Ram-Lak |f| response for an FFT of length n along u."""
    freq = torch.fft.rfftfreq(n, device=device, dtype=torch.float64)   # [0, 0.5]
    response = freq.abs() * 0.5 * (1 + torch.cos(torch.pi * freq / 0.5))
    return response.to(dtype)


def fbp_reconstruct(data, resolution=64):
    """Reconstruct a coarse CT volume from the sparse context projections.

    data:    item dict with projs [B, C, H, W] (line integrals), angles,
             volume_extent, detector_extent, DSO, DSD (see GeometryAdapter).
    res:     int (cubic) or [D, H, W] voxel count of the output grid.

    returns: coarse CT [B, 1, D, H, W], values in ~[0, 255].
    """
    adapter = GeometryAdapter(data)
    dtype = adapter.angles.dtype
    device = adapter.angles.device
    projs = data['projs'].to(dtype)                       # [B, V, 1, H, W] or [B, V, H, W]
    if projs.dim() == 5:
        if projs.shape[2] != 1:
            raise ValueError('projs must have a single channel dimension')
        projs = projs[:, :, 0]
    batch, views, height, width = projs.shape
    detector = adapter.detector                           # [B, V, 2] mm; dim0 -> z/v, dim1 -> y/u
    dso, dsd = adapter.dso, adapter.dsd                   # [B, V]

    # -- FDK cosine weighting on detector pixels (u along W, v along H)
    per_case = detector[:, 0]                             # [B, 2] (per-view identical)
    u_mm = torch.linspace(-1, 1, width, device=device, dtype=dtype) * per_case[..., 1, None] / 2   # [B, W]
    v_mm = torch.linspace(-1, 1, height, device=device, dtype=dtype) * per_case[..., 0, None] / 2  # [B, H]
    radius_sq = dsd[:, :, None, None].square() \
        + u_mm[:, None, None, :].square() + v_mm[:, None, :, None].square()                       # [B, V, H, W]
    cosine = dsd[:, :, None, None] / torch.sqrt(radius_sq)
    weighted = projs * cosine                             # [B, C, H, W]

    # -- Ram-Lak filtering along the u axis (last dim)
    n = 2 * width
    response = _ramp_filter(n, device, dtype)
    spectrum = torch.fft.rfft(weighted, n=n, dim=-1)
    filtered = torch.fft.irfft(spectrum * response, n=n, dim=-1)[..., :width]

    # -- backprojection grid: voxel centers in the adapter's [0, 1] space
    res = [resolution] * 3 if isinstance(resolution, int) else list(resolution)
    axes = [torch.linspace(0, 1, r, device=device, dtype=dtype) for r in res]
    grid = torch.stack(torch.meshgrid(*axes, indexing='ij'), -1).reshape(1, -1, 3)
    grid = grid.expand(batch, -1, -1)                     # [B, N, 3]

    # depth = DSO - rotated_x (same rotation as GeometryAdapter.project)
    physical = (grid - .5) * adapter.extent[:, None] * grid.new_tensor([1., 1., -1.])
    cosine_a, sine_a = adapter.angles.cos()[:, :, None], adapter.angles.sin()[:, :, None]
    rotated_x = cosine_a * physical[:, None, :, 0] + sine_a * physical[:, None, :, 1]
    depth = adapter.dso[..., None] - rotated_x            # [B, V, N]

    projected = adapter.project(grid)                     # {'uv': [B, V, N, 2], 'valid': [B, V, N]}
    sampled = F.grid_sample(
        filtered.reshape(batch * views, 1, height, width),
        projected['uv'].reshape(batch * views, -1, 1, 2),
        align_corners=True, mode='bilinear', padding_mode='zeros')
    sampled = sampled.reshape(batch, views, -1)           # [B, V, N]

    # (DSO/depth)^2 FDK distance weighting; invalid rays/views contribute zero
    weight = (adapter.dso[..., None] / depth.clamp_min(1e-4)).square() * projected['valid'].to(dtype)
    volume = (sampled * weight * (2 * torch.pi / views)).sum(1)   # [B, N]
    volume = volume.reshape(batch, *res).clamp_min(0)

    # rescale to the uint8 GT range so the shared GTEncoder sees comparable statistics
    peak = volume.amax(dim=(-3, -2, -1), keepdim=True).clamp_min(1e-6)
    return (volume / peak * 255)[:, None]                 # [B, 1, D, H, W]
