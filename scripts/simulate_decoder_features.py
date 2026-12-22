"""Illustrate PointDecoder activations on a synthetic spatial feature slice."""
from pathlib import Path
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from models.point_decoder import PointDecoder

def main():
    torch.manual_seed(7)
    rng = torch.Generator().manual_seed(7)
    n = 96
    y, x = torch.meshgrid(torch.linspace(-1, 1, n), torch.linspace(-1, 1, n), indexing='ij')
    body = torch.exp(-((x/.76)**4 + (y/.87)**4))
    lung = torch.exp(-(((x-.32)/.24)**2 + ((y+.08)/.50)**2)*2)
    lung += torch.exp(-(((x+.32)/.24)**2 + ((y+.08)/.50)**2)*2)
    bone = torch.exp(-(((x/.16)**2 + ((y-.48)/.16)**2)-1).square()*4)
    basis = torch.stack([body, lung, bone, x*body, y*body])
    weights = torch.randn(256, 5, generator=rng)
    features = torch.einsum('cd,dhw->chw', weights, basis)
    # Synthetic query features stand in for the concatenated, FiLM-modulated input.
    decoder = PointDecoder([256, 256, 64, 16, 1], residual=True, use_bn=True, legacy_head=False).eval()
    acts = []
    handles = [layer.register_forward_hook(lambda mod, inp, out: acts.append(out.detach().reshape(-1,n,n)))
               for layer in decoder.mlps]
    with torch.no_grad():
        decoder(features.reshape(1,256,-1))
    for h in handles:
        h.remove()
    rows = [('Decoder input', features), ('Layer 1 · 256 channels', acts[0]),
            ('Layer 2 · 64 channels', acts[1]), ('Layer 3 · 16 channels', acts[2]),
            ('Output · 1 channel', acts[3])]
    fig, axes = plt.subplots(5, 5, figsize=(12, 12), layout='constrained')
    for row,(title,maps) in enumerate(rows):
        for col in range(5):
            ax=axes[row,col]
            if row==4 and col>0:
                ax.axis('off')
                continue
            a=maps[col].numpy()
            lim=max(float(np.abs(a).max()), 1e-8)
            ax.imshow(a, cmap='viridis' if row==4 else 'coolwarm',
                      **({} if row==4 else {'vmin':-lim,'vmax':lim}))
            ax.set_title('Output' if row==4 else f'Channel {col+1}', fontsize=9)
            ax.set_xticks([]); ax.set_yticks([])
            if col==0: ax.set_ylabel(title, fontsize=10)
    fig.suptitle('PointDecoder activations | Synthetic input, random weights', fontsize=16)
    dest=Path('docs/decoder_feature_simulation.png')
    fig.savefig(dest, dpi=150)
    plt.close(fig)
    print(dest)
if __name__=='__main__':
    main()
