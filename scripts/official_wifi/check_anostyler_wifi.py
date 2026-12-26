from pathlib import Path
from tempfile import TemporaryDirectory
import json
import pickle
import random
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

PROJECT = Path(__file__).resolve().parents[2]
LOCAL = Path(__file__).parent
sys.path.insert(0, str(PROJECT))
from scripts import run_wifi_fault_generation_baselines as benchmark
from fault_tardiff import FAULT_TYPE_NAMES


def make_input(context, normal_reference):
    # The conditioning panel packs all columns of the common input as a fixed
    # grayscale grid. The editable panel uses RGB for three aligned channels.
    locations = np.full((16, 8), .5, dtype=np.float32)
    locations.ravel()[:len(context)] = 1 / (1 + np.exp(-.5 * context))
    panel = np.repeat(np.repeat(locations, 16, axis=0), 64, axis=1)
    panel = np.repeat(panel[None], 3, axis=0)
    levels = 1 / (1 + np.exp(-.5 * normal_reference.T))
    reference = np.broadcast_to(np.repeat(levels, 64, axis=1)[:, None, :], (3, 256, 512))
    return torch.from_numpy(np.concatenate((panel, reference), axis=1)).unsqueeze(0)


def decode(image):
    image = image[..., image.shape[-2] // 2:, :]
    pixels = image.reshape(1, 3, image.shape[-2], 8, image.shape[-1] // 8)
    means = pixels.mean(dim=(2, 4))[0].T.clamp(1e-6, 1-1e-6)
    return torch.logit(means) * 2


def main():
    random.seed(123)
    np.random.seed(123)
    torch.manual_seed(123)
    torch.set_num_threads(3)
    device = torch.device('cuda')
    parts, _, _, _, _ = benchmark.prepare(device)
    train = parts['train']
    i = int(np.flatnonzero(np.asarray(train['fault']) >= 0)[0])
    ref = train['b'][i].detach().cpu()
    image = make_input(train['x'][i].detach().cpu().numpy(), ref.numpy())
    roundtrip = decode(F.interpolate(image, size=256, mode='bilinear', align_corners=False))
    assert (roundtrip-ref).abs().max() < .001, (roundtrip-ref).abs().max()
    print('[ROUNDTRIP]', float((roundtrip-ref).abs().max()), 'normalized units', flush=True)
    if len(sys.argv)==2 and sys.argv[1]=='roundtrip':
        stats=[float((decode(F.interpolate(make_input(c.numpy(), b.numpy()), size=256, mode='bilinear', align_corners=False))-b).abs().max()) for c,b in zip(parts['validation']['x'].cpu(),parts['validation']['b'].cpu(),strict=True)]
        print('[VALIDATION ROUNDTRIP]',len(stats),'max', max(stats),'median',float(np.median(stats)),flush=True)
        return

    sys.path[:0] = [str(LOCAL / piece) for piece in ('AnoStyler', 'CLIP', 'ano_deps')]
    from src.meta_shape_priors import generate_meta_mask
    from src.two_class_prompt_template import (state_level_normal_prompts, state_level_abnormal_prompts,
                                              state_level_abnormality_specific_prompts, template_level_prompts)
    from src.def_train import run_style_transfer, clip_normalize
    import clip
    from torchvision import models, utils
    model_dir = LOCAL / 'ano_reference_weights'
    clip_net, transforms = clip.load(str(model_dir/'ViT-B-32.pt'), device=device)
    clip_net.eval().requires_grad_(False)
    clip.load = lambda *args, **kwargs: (clip_net, transforms)
    network = models.vgg19(weights=None)
    network.features.load_state_dict(torch.load(model_dir/'vgg19_official_features.pth', weights_only=True, map_location='cpu'))
    vgg = network.features.to(device).eval().requires_grad_(False)
    image = image.to(device)
    category = 'Wi-Fi network telemetry grid'
    defect = FAULT_TYPE_NAMES[int(train['fault'][i])]
    label = ''.join((' ' + word.lower()) if word.isupper() else word for word in defect).strip()
    def prompt_vectors(texts):
        tokens = clip.tokenize(texts).to(device)
        with torch.no_grad():
            vectors = clip_net.encode_text(tokens).mean(0, keepdim=True)
            return F.normalize(vectors)
    good = prompt_vectors([t.format(s.format(category)) for t in template_level_prompts
                           for s in state_level_normal_prompts])
    bad = prompt_vectors([t.format(s.format(category, label)) for t in template_level_prompts
                          for s in state_level_abnormality_specific_prompts] +
                         [t.format(s.format(category)) for t in template_level_prompts
                          for s in state_level_abnormal_prompts])
    with torch.no_grad():
        features = F.normalize(clip_net.encode_image(clip_normalize(image)))
    sampled = generate_meta_mask(W=256,H=128,m_max=5,alpha=.7)
    assert sampled.any()
    mask = np.vstack((np.zeros_like(sampled),sampled))
    styles = []
    def capture(tensor, *args, **kwargs):
        styles.append(tensor.detach().cpu())
    utils.save_image = capture
    with TemporaryDirectory(prefix='ano-wifi-smoke-') as tmp:
        p = Path(tmp)
        Image.fromarray(mask).save(p/'mask.png')
        start = time.monotonic()
        run_style_transfer(p/'mask.png', image, clip_net, vgg, device, 512, 512, lambda_tv=.002,
                           lambda_pdir=9000, lambda_gdir=500, lambda_c=150, lambda_mclip=1000,
                           crop_size=128, num_crops=int(sys.argv[1]), max_step=int(sys.argv[2]),
                           lr=.0005, thresh=.7, save_img_path=p/'output.png', source_features=features,
                           text_features=bad, text_source=good)
        assert len(styles) == 1
        actual = decode(styles[0])
        assert actual.shape == (8,3) and actual.isfinite().all()
        print('[NATIVE STYLE SMOKE] seconds', round(time.monotonic()-start,3), 'max change',
              float((actual-ref).abs().max()), flush=True)
        info = dict(roundtrip_error=float((roundtrip-ref).abs().max()), elapsed=time.monotonic()-start,
                    crop_count=int(sys.argv[1]), optimization_updates=int(sys.argv[2])+1)
        (LOCAL/'ano_check_status.json').write_text(json.dumps(info))


if __name__ == '__main__':
    main()
