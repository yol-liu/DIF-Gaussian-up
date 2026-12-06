"""mean-query reconstruction + beta * sum-latent KL: a reweighted variational objective."""

import math

import torch
from models.latent_np import gaussian_kl
from losses import volume_nll, kl_warmup_scale, ssim3d_loss, tv3d_loss


def probability_loss(output, target, config, step, *, patch_target=None, kl_start_step=None, gradient_terms=None):
    samples = output['sample_predictions'].float()
    rec = config['reconstruction']
    reconstruction = volume_nll(samples, target[None], rec['likelihood'], rec['observation_sigma'])
    mse = (samples - target[None]).square().mean()
    kl_cfg = config['kl']
    metrics = {'L_volume': reconstruction.detach(), 'mse_raw': mse.detach(),
               'train_samples': samples.shape[0], 'query_count': target.shape[-1]}
    penalties = []
    for group in ('g', 'l'):
        if 'mu_q_' + group not in output['kl_infos'][0]:
            continue
        per_sample = torch.stack([gaussian_kl(info['mu_q_' + group], info['logvar_q_' + group],
                                              info['mu_p_' + group], info['logvar_p_' + group]).flatten(1)
                                  for info in output['kl_infos']])  # S,B,D (all cells included)
        per_case = per_sample.mean(0)
        raw = per_case.sum(-1).mean()
        values = per_case.mean(0) if kl_cfg['free_bits_order'] == 'batch_mean' else per_case
        free_bits_floor = kl_cfg['free_bits'] * per_case.shape[-1]
        excess = values - kl_cfg['free_bits']
        penalty = excess.relu().sum(-1).mean()
        penalties.append(penalty)
        metrics[f'KL_{group}_penalty'] = penalty.detach()
        metrics[f'KL_{group}_active_fraction'] = (excess > 0).float().mean()
        effective = penalty.detach() + free_bits_floor
        metrics.update({f'KL_{group}_raw': raw.detach(), f'KL_{group}_effective': effective.detach(),
                        f'KL_{group}_free_bits_floor': free_bits_floor,
                        f'kl_{group}_per_dim': per_case.mean(0).detach(),
                        f'KL_{group}_dimensions': per_case.shape[-1]})
        if group == 'l':
            metrics['KL_l_per_cell_normalized'] = raw.detach() / config['latent']['grid_res'] ** 3
        for source in ('p', 'q'):
            lv = output['kl_infos'][0][f'logvar_{source}_{group}'].float()
            sigma = (.5 * lv).exp()
            low, high = config['latent']['sigma_min'], config['latent']['sigma_max']
            metrics.update({f'{source}_{group}_std': sigma.mean().detach(),
                            f'{source}_{group}_variance': lv.exp().mean().detach(),
                            f'{source}_{group}_scale_near_lower': (sigma < low + .01*(high-low)).float().mean(),
                            f'{source}_{group}_scale_near_upper': (sigma > high - .01*(high-low)).float().mean()})
    if not kl_cfg.get('delay_epochs', 0):
        kl_start_step = 0
    beta = 0.0
    if kl_start_step is not None:
        warmup_step = step - kl_start_step
        beta = kl_cfg['beta_final'] * kl_warmup_scale(warmup_step, kl_cfg['warmup_steps'])
        metrics['kl_warmup_step'] = warmup_step
    metrics['kl_delay_active'] = float(kl_start_step is None)
    effective_kl = sum(penalties)
    if config['mean_code']:
        # Deterministic high-information code control: both heads learn a common mean code.
        info = output['kl_infos'][0]
        effective_kl = (info['mu_q_g'] - info['mu_p_g']).square().sum(-1).mean()
        metrics['mean_code_alignment'] = effective_kl.detach()
    weighted = beta * effective_kl
    applied_reconstruction = reconstruction if config['objective'] != 'frozen_reference' else None
    weighted_prior = None
    if 'prior_sample_predictions' in output:
        # Match the deployed predictive mean before measuring its reconstruction error.
        prior_samples = output['prior_sample_predictions'].float()
        prior_prediction = prior_samples.mean(0)
        prior_reconstruction = volume_nll(prior_prediction, target, rec['likelihood'], rec['observation_sigma'])
        weighted_prior = config['prior_reconstruction_weight'] * prior_reconstruction
        applied_reconstruction = (weighted_prior if applied_reconstruction is None
                                  else applied_reconstruction + weighted_prior)
        prior_mse = (prior_prediction - target).square().mean().detach()
        metrics.update(L_volume_prior=prior_reconstruction.detach(),
                       mse_raw_prior=prior_mse, prior_MSE=prior_mse,
                       prior_reconstruction_samples=prior_samples.shape[0],
                       weighted_prior_reconstruction=weighted_prior.detach())
    loss = weighted if applied_reconstruction is None else applied_reconstruction + weighted
    regularizer = 'mean_code_alignment' if config['mean_code'] else 'kl'
    if gradient_terms is not None:
        gradient_terms.update(reconstruction=applied_reconstruction)
        gradient_terms['prior_reconstruction'] = weighted_prior
        gradient_terms[regularizer] = weighted
    ssim_weight = config.get('ssim_weight', 0.)
    if ssim_weight > 0:
        if patch_target is None or 'patch_predictions' not in output:
            raise ValueError('CVAE SSIM requires regular patch predictions and a matching patch target')
        patch_samples = output['patch_predictions'].float()
        if patch_samples.shape[1:] != patch_target.shape:
            raise ValueError('CVAE SSIM patch target must match one reconstruction sample')
        # Compute local variances and covariance in float32 even under AMP.
        with torch.autocast(device_type=patch_samples.device.type, enabled=False):
            l_ssim = ssim3d_loss(patch_samples, patch_target[None].expand_as(patch_samples),
                                 window=config.get('ssim_window', 7))
        weighted_ssim = ssim_weight * l_ssim
        loss = loss + weighted_ssim
        metrics.update(L_ssim=l_ssim.detach(), weighted_ssim=weighted_ssim.detach())
    if 'patch_predictions' in output and config['tv_weight'] > 0:
        # Anisotropic TV on the regular K^3 query patch, decoded with the same
        # posterior states as the reconstruction samples; [S, B, 1, K^3].
        l_tv = tv3d_loss(output['patch_predictions'].float())
        weighted_tv = config['tv_weight'] * l_tv
        loss = loss + weighted_tv
        metrics.update(L_tv=l_tv.detach(), weighted_tv=weighted_tv.detach())
    metrics.update(loss=loss.detach(), warmup_beta=beta)
    metrics[f'weighted_{regularizer}'] = weighted.detach()
    metrics['posterior_decoder_views'] = config['posterior_decoder_views']
    metrics['prior_reconstruction_weight'] = config['prior_reconstruction_weight']
    return loss, metrics


def probability_term_gradient_norms(model, terms, loss_scale=1.):
    """Measure rank-local, pre-clip gradients on the latent heads without accumulating them."""
    groups = {'prior': [], 'posterior': []}
    parameters = []
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        for group in groups:
            if name.startswith((f'{group}_head.', f'local_{group}_head.')):
                groups[group].append(len(parameters))
                parameters.append(parameter)
                break

    result = {}
    for term, value in terms.items():
        gradients = (torch.autograd.grad(value * loss_scale, parameters, retain_graph=True, allow_unused=True)
                     if value is not None and value.requires_grad and parameters else ())
        for group, indices in groups.items():
            squared = [(gradients[i].detach().float() / loss_scale).square().sum()
                       for i in indices if gradients and gradients[i] is not None]
            norm = float(torch.stack(squared).sum().sqrt()) if squared else 0.
            result[f'gradient_local/{term}/{group}'] = norm if math.isfinite(norm) else None
        if term == 'prior_reconstruction' and gradients:
            # The global prior's last affine layer packs its mean and scale rows in this order.
            output_weight = model.prior_head.net[-1].weight
            for parameter, gradient in zip(parameters, gradients):
                if parameter is output_weight and gradient is not None:
                    mean_rows, scale_rows = (gradient.detach().float() / loss_scale).chunk(2, dim=0)
                    for name, rows in (('mean', mean_rows), ('scale', scale_rows)):
                        norm = float(rows.norm())
                        result[f'gradient_local/prior_reconstruction/{name}_rows'] = (
                            norm if math.isfinite(norm) else None)
                    break
    return result


def probability_gradient_norms(model, loss_scale=1.):
    groups = {'prior': [], 'posterior': [], 'shared_encoder': [], 'film': [], 'decoder': []}
    for name, parameter in model.named_parameters():
        if parameter.grad is None:
            continue
        group = ('prior' if name.startswith(('prior_head.', 'local_prior_head.')) else
                 'posterior' if name.startswith(('posterior_head.', 'local_posterior_head.', 'gt_encoder.')) else
                 'film' if name.startswith('feature_film.') else
                 'decoder' if name.startswith('point_decoder.') else 'shared_encoder')
        groups[group].append(parameter.grad.detach().float().square().sum())
    result = {}
    for name, values in groups.items():
        norm = torch.stack(values).sum().sqrt() if values else torch.tensor(0.)
        result['gradient/' + name] = float(norm) if torch.isfinite(norm) else None
    result['gradient/all_finite'] = all(value is not None for value in result.values())
    for name, value in getattr(model, 'probability_gradients', {}).items():
        result['gradient/' + name] = float(value / loss_scale) if torch.isfinite(value) else None
    return result
