from unittest.mock import patch

import pytest
import torch
from easydict import EasyDict

from models.factory import build_model
from probabilistic_config import resolve_probability
from test_probability_repair import TinyEncoder, config, paired_data


@pytest.mark.parametrize('decoder_z', ['zero', 'learned'])
def test_global_decoder_intervention_preserves_kl(decoder_z):
    cfg = config('gt_cvae')
    cfg.probabilistic = EasyDict(resolve_probability({
        'mode': 'gt_cvae', 'film_location': 'global', 'decoder_z': decoder_z,
        'latent': {'global_dim': 8, 'use_local': False},
    }))
    with patch('models.base.UNet', TinyEncoder):
        model = build_model(cfg)
    data = paired_data()
    context = model.encode_context(data)
    prior = model.infer_prior(context)
    posterior, grid = model.infer_posterior(data, context, prior=prior)
    seen = []
    handle = model.feature_film.register_forward_pre_hook(lambda module, args: seen.append(args[1]))
    state = model.sample_state(context, prior, posterior, grid, mean=True)
    changed = model.state_with_global(state, state.z_g + 1)
    handle.remove()
    torch.testing.assert_close(state.kl_info['mu_q_g'], posterior[0])
    torch.testing.assert_close(state.kl_info['mu_p_g'], prior[0])
    if decoder_z == 'zero':
        assert all(torch.count_nonzero(z) == 0 for z in seen)
        torch.testing.assert_close(state.features['gs_params']['feats'], changed.features['gs_params']['feats'])
    else:
        torch.testing.assert_close(seen[0], state.z_g)
        torch.testing.assert_close(seen[1], state.z_g + 1)


def test_zero_requires_global_only():
    with pytest.raises(ValueError):
        resolve_probability({'decoder_z': 'zero'})
    with pytest.raises(ValueError):
        resolve_probability({'decoder_z': 'zero', 'film_location': 'global', 'latent': {'use_local': True}})
