"""Fit a GT-posterior mean residual and compare it with paired held-out controls."""

import argparse
import json
from pathlib import Path
import sys
import time
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'code'))

import numpy as np
import torch
from easydict import EasyDict
from scipy.ndimage import zoom
from torch.utils.data import DataLoader, default_collate

from checkpoints import restore_rng, rng_state, weights_from_checkpoint
from datasets.dst_gs import CBCT_dataset_gs
from models.factory import build_model
from models.latent_np import BoundedGaussianHead, gaussian_kl, reparameterize
from posterior_probe_metrics import reconstruction_metrics, summarize_paired_cases
from posterior_residual_probe import PosteriorResidualProbe
from utils import convert_cuda, sitk_load


def prior_statistics(probe, prior, context):
    grid = probe.grid_geometry.pool_anchors_to_grid(context.features['anchor_feats'],
                                                    context.data['points_gs'])
    return tuple(value.movedim(-1, 1) for value in prior(grid.movedim(1, -1)))


def train_probe(probe, dataset, args, output, prior=None, validate_epoch=None):
    probe.train(prior is None)
    trainable = probe if prior is None else prior
    optimizer = torch.optim.AdamW(
        (parameter for parameter in trainable.parameters() if parameter.requires_grad), lr=args.lr)
    generator = torch.Generator().manual_seed(args.seed)
    loader = DataLoader(dataset, batch_size=1, shuffle=True, num_workers=args.workers, generator=generator)
    update = 0
    epoch = 0
    if args.resume_prior:
        checkpoint = torch.load(args.resume_prior, map_location='cpu', weights_only=False)
        prior.load_state_dict(checkpoint['prior'])
        optimizer.load_state_dict(checkpoint['optimizer'])
        epoch, update = checkpoint['epoch'], checkpoint['update']
        generator.set_state(checkpoint['loader_rng'])
        restore_rng(checkpoint['rng'])
    limit = args.epochs * len(loader) if args.epochs else args.steps
    with (output / 'train.jsonl').open('w') as log:
        while update < limit:
            dataset.set_epoch(epoch)
            for batch in loader:
                batch = convert_cuda(batch, args.device)
                context = probe.encode_context(batch)
                gt_features = probe.encode_gt(batch['gt_volume'])
                z = probe.infer_posterior_mean(context, gt_features)
                prepared = probe.prepare_query(context, batch)
                prediction = probe.decode_prepared(prepared, z)
                mse = (prediction - batch['points_gt']).square().mean()
                loss = mse
                extra = {}
                if prior is not None:
                    mu, logvar = prior_statistics(probe, prior, context)
                    target_logvar = torch.full_like(z, 2 * np.log(args.posterior_std))
                    kl = gaussian_kl(z.detach(), target_logvar, mu, logvar).mean()
                    mc = torch.stack([probe.decode_prepared(prepared, reparameterize(mu, logvar))
                                      for _ in range(args.prior_samples)]).mean(0)
                    prior_mse = (mc - batch['points_gt']).square().mean()
                    loss = kl + args.prior_weight * prior_mse
                    extra = {'kl_per_cell_channel': float(kl.detach()), 'prior_mse': float(prior_mse.detach()),
                             'loss': float(loss.detach())}
                if not torch.isfinite(loss):
                    raise FloatingPointError(f'Non-finite reconstruction loss at update {update}')
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                update += 1
                baseline = (prepared.baseline - batch['points_gt']).square().mean()
                record = {'step': update, 'case': batch['name'][0], 'mse': float(mse.detach()), **extra,
                          'baseline_mse': float(baseline), 'view_ids': batch['view_ids'][0].tolist()}
                print(json.dumps(record), file=log, flush=True)
                if update % 32 == 0 or update == limit:
                    print(f'epoch {epoch + 1} update {update}/{limit}', flush=True)
                if update >= limit:
                    break
            epoch += 1
            if args.epochs:
                checkpoint = {'prior': prior.state_dict(), 'optimizer': optimizer.state_dict(),
                              'epoch': epoch, 'update': update, 'loader_rng': generator.get_state(),
                              'rng': rng_state()}
                temporary = output / 'latest.tmp'
                torch.save(checkpoint, temporary)
                temporary.replace(output / 'latest.pth')
                if epoch % args.val_every == 0 and update < limit:
                    validate_epoch(epoch)


@torch.no_grad()
def evaluate_probe(probe, dataset, args, output, prior=None):
    probe.eval()
    rng = np.random.default_rng(args.seed)
    indices = rng.choice(len(dataset), args.val_cases, replace=False).tolist()
    # A single randomly ordered cycle gives every recipient one distinct donor.
    donors = indices[1:] + indices[:1]
    generator = torch.Generator(device=args.device).manual_seed(args.seed) if prior is not None else None
    gt_features = {}
    for index in indices:
        # Match the training dataset's GT resampling independently of query resolution.
        name = dataset.name_list[index]
        gt_features[index] = probe.encode_gt(load_oracle_volume(dataset, name, args))
    rows = []
    with (output / 'validation.jsonl').open('w') as log:
        for index, donor in zip(indices, donors):
            name = dataset.name_list[index]
            target, spacing, _ = dataset.load_ct(name)
            projs, angles, view_ids = dataset.sample_projections(name, return_ids=True)
            context_data = {
                'projs': projs, 'angles': angles, 'view_ids': view_ids,
                'points_gs': dataset.points_gs,
                'points_gs_proj': dataset.project_points(dataset.points_gs, angles),
                **dataset.geo.adapter_fields(),
            }
            context = probe.encode_context(convert_cuda(default_collate([context_data]), args.device))
            correct = probe.infer_posterior_mean(context, gt_features[index])
            swapped = probe.infer_posterior_mean(context, gt_features[donor])
            codes = {'baseline': None, 'correct': correct, 'swapped': swapped}
            if prior is not None:
                mu, logvar = prior_statistics(probe, prior, context)
                draws = [reparameterize(mu, logvar, generator) for _ in range(args.prior_samples)]
                codes.update(prior_mean=mu, prior_mc=draws)
            predictions = {arm: np.empty(target.size, dtype=np.float32) for arm in codes}
            for left in range(0, target.size, args.chunk_size):
                right = min(left + args.chunk_size, target.size)
                points = dataset.points[left:right]
                query = {'points': points, 'points_proj': dataset.project_points(points, angles)}
                prepared = probe.prepare_query(context, convert_cuda(default_collate([query]), args.device))
                for arm, z in codes.items():
                    prediction = (torch.stack([probe.decode_prepared(prepared, draw) for draw in z]).mean(0)
                                  if arm == 'prior_mc' else probe.decode_prepared(prepared, z))
                    predictions[arm][left:right] = prediction[0, 0].cpu().numpy()
            row = {'case': name, 'donor': dataset.name_list[donor], 'view_ids': view_ids.tolist(),
                   'correct_swapped_output_l1': float(np.abs(predictions['correct'] - predictions['swapped']).mean()),
                   **{arm: reconstruction_metrics(values.reshape(target.shape), target, spacing)
                      for arm, values in predictions.items()}}
            rows.append(row)
            print(json.dumps(row, allow_nan=False), file=log, flush=True)
            print(f'validated {len(rows)}/{args.val_cases}', flush=True)
    summary = summarize_paired_cases(rows, seed=args.seed)
    if prior is not None:
        for arm in ('prior_mean', 'prior_mc'):
            comparison = summarize_paired_cases([{**row, 'swapped': row[arm]} for row in rows], seed=args.seed)
            for metric, means in summary['means'].items():
                means[arm] = comparison['means'][metric]['swapped']
                summary['paired_gains'][metric][f'{arm}_minus_correct'] = (
                    comparison['paired_gains'][metric]['swapped_minus_correct'])
    summary['correct_swapped_output_l1'] = float(np.mean([row['correct_swapped_output_l1'] for row in rows]))
    return summary


def load_oracle_volume(dataset, name, args):
    path = Path(dataset.data_root) / dataset.info['image'].format(name)
    volume, _, _ = sitk_load(path, uint8=True)
    if args.gt_scale < 1:
        volume = zoom(volume, args.gt_scale, order=1, prefilter=False)
    return torch.as_tensor(volume[None, None], device=args.device, dtype=torch.float32)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path)
    parser.add_argument('--backbone', type=Path)
    parser.add_argument('--data-root', type=Path)
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--probe-checkpoint', type=Path, help='Evaluate saved probe weights without further fitting')
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--steps', type=int, default=384)
    parser.add_argument('--epochs', type=int, default=0)
    parser.add_argument('--val-every', type=int, default=10)
    parser.add_argument('--prior-init', type=Path)
    parser.add_argument('--resume-prior', type=Path)
    parser.add_argument('--train-points', type=int, default=4096)
    parser.add_argument('--val-cases', type=int, default=16)
    parser.add_argument('--eval-scale', type=float, default=.5)
    parser.add_argument('--gt-scale', type=float, default=.25)
    parser.add_argument('--local-dim', type=int, default=0, help='Optional local latent channels per grid cell')
    parser.add_argument('--grid-res', type=int, default=4)
    parser.add_argument('--spatial-only', action='store_true')
    parser.add_argument('--fit-prior', action='store_true')
    parser.add_argument('--posterior-std', type=float, default=.1)
    parser.add_argument('--prior-weight', type=float, default=.01)
    parser.add_argument('--prior-samples', type=int, default=2)
    parser.add_argument('--chunk-size', type=int, default=32768)
    parser.add_argument('--lr', type=float, default=.001)
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--seed', type=int, default=0)
    config_parser = argparse.ArgumentParser(add_help=False)
    config_parser.add_argument('--config', type=Path)
    settings, _ = config_parser.parse_known_args()
    if settings.config:
        defaults = yaml.safe_load(settings.config.read_text())
        allowed = set(vars(parser.parse_args([]))) - {'config'}
        if not isinstance(defaults, dict) or set(defaults) - allowed:
            parser.error('Invalid probe configuration keys')
        parser.set_defaults(**defaults)
    args = parser.parse_args()
    if not all((args.backbone, args.data_root, args.output_dir)):
        parser.error('backbone, data_root and output_dir are required')
    if (min(args.steps, args.train_points, args.chunk_size) < 1 or args.val_cases < 2
            or not 0 < args.gt_scale <= 1 or not 0 < args.eval_scale <= 1
            or args.lr <= 0 or min(args.workers, args.seed, args.local_dim) < 0 or args.grid_res < 2):
        parser.error('Invalid step, case, worker, seed, scale, learning rate, or query count')
    if args.device.startswith('cuda') and not torch.cuda.is_available():
        parser.error('CUDA is unavailable')
    if args.fit_prior and (not args.spatial_only or not args.probe_checkpoint
                           or not .001 < args.posterior_std < 3
                           or not np.isfinite(args.prior_weight) or args.prior_weight < 0
                           or args.prior_samples < 1):
        parser.error('Prior fitting requires a spatial probe checkpoint and valid prior settings')
    if (args.epochs < 0 or args.val_every < 1
            or ((args.epochs or args.prior_init or args.resume_prior) and not args.fit_prior)
            or (args.resume_prior and (not args.epochs or args.prior_init))):
        parser.error('Invalid prior epoch, initialization or resume settings')
    started = time.monotonic()
    torch.manual_seed(args.seed)
    checkpoint = torch.load(args.backbone, map_location='cpu', weights_only=False)
    cfg = EasyDict(checkpoint['config'])
    source_args = checkpoint['args']
    cfg.dataset.root_dir = str(args.data_root)
    cfg.dataset.ssim_patch = 0
    backbone = build_model(cfg.model)
    backbone.load_state_dict(weights_from_checkpoint(checkpoint), strict=True)
    probe = PosteriorResidualProbe(backbone, local_dim=args.local_dim, grid_res=args.grid_res,
                                  spatial_only=args.spatial_only).to(args.device)
    del checkpoint
    dataset_options = {'dst_name': source_args['dst_name'], 'cfg': cfg.dataset,
                       'num_views': source_args['num_views'], 'sample_seed': args.seed}
    train = CBCT_dataset_gs(**dataset_options, split='train', random_views=True,
                            npoint=args.train_points, load_gt_volume=True, gt_volume_scale=args.gt_scale)
    validation = CBCT_dataset_gs(**dataset_options, split='eval', out_res_scale=args.eval_scale)
    if args.val_cases > len(validation) or set(train.name_list) & set(validation.name_list):
        raise ValueError('Validation must be disjoint from train and contain enough held-out cases')
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=False)
    if args.probe_checkpoint:
        residual_weights = torch.load(args.probe_checkpoint, map_location='cpu', weights_only=True)
        expected = {key for key in probe.state_dict() if not key.startswith('backbone.')}
        if set(residual_weights) != expected:
            raise ValueError('Probe checkpoint must contain exactly the trainable residual weights')
        probe.load_state_dict(residual_weights, strict=False)
    else:
        train_probe(probe, train, args, output)
        torch.save({key: value.cpu() for key, value in probe.state_dict().items()
                    if not key.startswith('backbone.')}, output / 'probe.pth')
    prior = None
    best_mse = float('inf')
    def validate_epoch(epoch, directory=output):
        nonlocal best_mse
        directory.mkdir(parents=True, exist_ok=True)
        metrics = evaluate_probe(probe, validation, args, directory, prior=prior)
        if prior is not None and metrics['means']['mse']['prior_mean'] < best_mse:
            best_mse = metrics['means']['mse']['prior_mean']
            torch.save(prior.state_dict(), output / 'best_prior.pth')
        metrics['epoch'] = epoch
        if directory != output:
            (directory / 'summary.json').write_text(json.dumps(metrics, indent=2) + '\n')
        return metrics

    if args.fit_prior:
        probe.requires_grad_(False).eval()
        prior = BoundedGaussianHead(backbone.image_encoder.ds_ch, args.local_dim,
                                    initial_sigma=args.posterior_std).to(args.device)
        if args.prior_init:
            prior.load_state_dict(torch.load(args.prior_init, map_location='cpu', weights_only=True))
        train_probe(probe, train, args, output, prior=prior,
                    validate_epoch=lambda epoch: validate_epoch(epoch, output / f'epoch_{epoch:03d}'))
        torch.save(prior.state_dict(), output / 'prior.pth')
    summary = validate_epoch(args.epochs or None)
    protocol = ('Fit sparse prior to frozen spatial posterior means with fixed target variance'
                if args.fit_prior else 'GT oracle, frozen deterministic backbone, posterior mean, beta=0')
    summary.update({'args': vars(args), 'protocol': protocol,
                    'dataset': dataset_options['dst_name'], 'views': dataset_options['num_views'],
                    'validation_split': 'eval', 'seconds': time.monotonic() - started})
    (output / 'summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False, default=str) + '\n')
    print(json.dumps(summary, indent=2, allow_nan=False, default=str))


if __name__ == '__main__':
    main()
