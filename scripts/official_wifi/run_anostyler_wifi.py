from pathlib import Path
from tempfile import TemporaryDirectory
import json
import random
import re
import sys
import time

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

from check_anostyler_wifi import make_input, decode, benchmark, FAULT_TYPE_NAMES

BASE = Path(__file__).parent
sys.path[:0] = [str(BASE / piece) for piece in ('AnoStyler', 'CLIP', 'ano_deps')]
import clip
from src import def_train
from src.meta_shape_priors import generate_meta_mask
from src.two_class_prompt_template import (state_level_normal_prompts, state_level_abnormal_prompts,
    state_level_abnormality_specific_prompts, template_level_prompts)
from torchvision import models, utils

CLASS_OFFSET = benchmark.LENGTH * benchmark.CHANNELS + benchmark.SETTINGS


class NativeStyle:
    def __init__(self, device, work, classes):
        self.device = device
        self.work = work
        self.styles = []
        self.updates = 12
        self.crops = 8
        self.size = 128
        self.calls = 0
        self.native_calls = 0
        self.started = time.monotonic()
        self.mask_paths = []
        weights = BASE / 'ano_reference_weights'
        self.clip_net, transforms = clip.load(str(weights / 'ViT-B-32.pt'), device=device)
        self.clip_net.eval().requires_grad_(False)
        clip.load = lambda *args, **kwargs: (self.clip_net, transforms)
        vgg = models.vgg19(weights=None)
        vgg.features.load_state_dict(torch.load(weights / 'vgg19_official_features.pth', weights_only=True, map_location='cpu'))
        self.vgg = vgg.features.to(device).eval().requires_grad_(False)
        category = 'Wi-Fi network telemetry grid'
        self.good = self.prompt_vectors([t.format(s.format(category)) for t in template_level_prompts
                                         for s in state_level_normal_prompts])
        self.bad = {}
        for index in classes:
            if index >= 0:
                description = re.sub(r'(?<=[a-z])(?=[A-Z])', ' ', FAULT_TYPE_NAMES[int(index)]).lower()
                self.bad[int(index)] = self.prompt_vectors([
                    t.format(s.format(category, description)) for t in template_level_prompts
                    for s in state_level_abnormality_specific_prompts
                ] + [t.format(s.format(category)) for t in template_level_prompts
                     for s in state_level_abnormal_prompts])
        for _ in range(128):
            mask = generate_meta_mask(W=256, H=128, m_max=5, alpha=.7)
            if not mask.any():
                continue
            path = work / f'mask_{len(self.mask_paths)}.png'
            Image.fromarray(np.vstack((np.zeros_like(mask), mask))).save(path)
            self.mask_paths.append(path)
            if len(self.mask_paths) == 64:
                break
        if len(self.mask_paths) != 64:
            raise RuntimeError('Could not prepare 64 nonempty official masks')
        utils.save_image = self.capture
        def_train.tqdm = lambda values: values

    @torch.no_grad()
    def prompt_vectors(self, texts):
        tokens = clip.tokenize(texts).to(self.device)
        return F.normalize(self.clip_net.encode_text(tokens).mean(0, keepdim=True))

    def capture(self, tensor, *_args, **_kwargs):
        self.styles.append(tensor.detach())

    def generate(self, context, background, category, mask):
        if category < 0:
            return torch.as_tensor(background, device=self.device)
        image = make_input(context, background).to(self.device)
        image = F.interpolate(image, size=(self.size, self.size), mode='bilinear', align_corners=False)
        with torch.no_grad():
            source = F.normalize(self.clip_net.encode_image(def_train.clip_normalize(image)))
        self.styles.clear()
        def_train.run_style_transfer(
            self.mask_paths[mask], image, self.clip_net, self.vgg, self.device, self.size, self.size,
            lambda_tv=.002, lambda_pdir=9000, lambda_gdir=500, lambda_c=150, lambda_mclip=1000,
            crop_size=self.size // 4, num_crops=self.crops, max_step=self.updates - 1,
            lr=.0005, thresh=.7, save_img_path=self.work / 'unused.png', source_features=source,
            text_features=self.bad[category], text_source=self.good,
        )
        if len(self.styles) != 1:
            raise RuntimeError('Official style generator did not produce an output')
        generated = decode(self.styles.pop())
        if not generated.isfinite().all():
            raise FloatingPointError('Original AnoStyler produced invalid image values')
        self.native_calls += 1
        return generated

    def __call__(self, context, background):
        with torch.inference_mode(False), torch.enable_grad():
            context = context.detach().cpu().numpy()
            background = background.detach().cpu().numpy()
            classes = context[:, CLASS_OFFSET:CLASS_OFFSET + benchmark.FAULT_CLASSES].argmax(1) - 1
            mask_ids = torch.randint(len(self.mask_paths), (len(context),)).tolist()
            result = torch.stack([self.generate(c, b, int(k), m) for c, b, k, m in
                                  zip(context, background, classes, mask_ids, strict=True)])
            self.calls += len(context)
            if self.calls // 128 != (self.calls - len(context)) // 128:
                print(f'[ANO GENERATION] processed={self.calls} native_edit={self.native_calls} '
                      f'elapsed={time.monotonic()-self.started:.1f}s', flush=True)
        return result, None


def main():
    random.seed(123)
    np.random.seed(123)
    torch.manual_seed(benchmark.SEED)
    torch.set_num_threads(3)
    torch.set_float32_matmul_precision('high')
    torch.backends.cudnn.allow_tf32 = True
    device = torch.device('cuda')
    parts, vocab, center, scale, lock = benchmark.prepare(device)
    validation, train, test = parts['validation'], parts['train'], parts['test']
    cohort = benchmark.cohort_line(parts, np.arange(len(test['target'])))
    from check_cohort import verify_test_keys
    verify_test_keys(parts['test']['keys'])
    shared = benchmark.shared_models(train, vocab, benchmark.BENCHMARK_STEPS, device)
    with TemporaryDirectory(prefix='ano-wifi-native-') as folder:
        generator = NativeStyle(device, Path(folder), np.unique(train['fault']))
        validation_classes = np.asarray(validation['fault'])
        eligible = np.flatnonzero(validation_classes >= 0)
        rng = np.random.default_rng(273)
        ids = np.sort(rng.choice(eligible, size=36, replace=False))
        raw_center, raw_scale = (np.asarray(lock[k]) for k in ('normalizer_mean', 'normalizer_scale'))
        real = (validation['target'][ids] - raw_center) / raw_scale
        trials = []
        for size, crops, updates in ((128, 4, 8), (128, 8, 12), (128, 8, 20)):
            generator.size, generator.crops, generator.updates = size, crops, updates
            start = time.monotonic()
            with torch.inference_mode():
                waves, _ = benchmark.draw(generator, validation, shared, center, scale, raw_scale, ids, 427)
            scores = benchmark.distribution_scores(real, (waves - raw_center) / raw_scale)
            elapsed = time.monotonic() - start
            trial = dict(size=size, crops=crops, updates=updates, vds=float(scores['VDS']),
                         fdds=float(scores['FDDS']), seconds=elapsed)
            trials.append(trial)
            print('[ANO VALIDATION]', trial, flush=True)
        chosen = min(trials, key=lambda trial: trial['fdds'])
        generator.size, generator.crops, generator.updates = (chosen[k] for k in ('size','crops','updates'))
        print('[ANO LOCKED]', chosen, flush=True)
        generator.calls = generator.native_calls = 0
        generator.started = time.monotonic()
        with torch.inference_mode():
            result = benchmark.evaluate_arm('AnoStyler-WiFi', generator, shared, train, test, vocab, center, scale,
                                            lock, draws=5, repeats=3)
        (BASE / 'ano_full_metrics.json').write_text(json.dumps(dict(row=result, cohort=cohort,
            validation=trials, chosen=chosen, native_calls=generator.native_calls,
            generation_calls=generator.calls)))


if __name__ == '__main__':
    main()
