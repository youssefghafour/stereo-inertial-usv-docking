#!/usr/bin/env python3
"""eWaSR + stereo-calibrated DA-V2. No pose, map, GPS or truth input.

All depths are optical Z in metres. Provenance: 0 invalid, 1 measured stereo,
2 monocular estimate calibrated by stereo. Water/sky never become free rays.
"""
import copy
import json
from pathlib import Path
import sys
import time

import cv2
import numpy as np
import yaml

from vessel_dataset import stereo_depth


def metric_fit(relative, stereo, support, config):
    """Robust affine inverse-depth fit; spatially held-out metric validation.

    Fills are restricted to the supported inverse-depth interval. A failed fit
    returns NO monocular metric points; it never replaces good stereo data.
    """
    valid = support & np.isfinite(relative) & np.isfinite(stereo) & (stereo > 0)
    y, x = np.nonzero(valid)
    report = {'support_pixels': int(len(x)), 'accepted': False}
    empty = np.full(stereo.shape, np.nan, np.float32)
    if len(x) < config['minimum_metric_support']:
        return empty, {**report, 'reason': 'insufficient_stereo_support'}
    # Spatial holdout, not a random duplicate pixel of the same fit.
    test = ((x//16 + y//16) % 4) == 0
    if min(int(test.sum()), int((~test).sum())) < 40:
        return empty, {**report, 'reason': 'insufficient_spatial_holdout'}
    a = relative[y, x].astype(float)
    inv = 1.0/stereo[y, x]
    lo, hi = np.percentile(inv, [5, 95])
    report['inverse_depth_span'] = float(hi-lo)
    if hi-lo < config['minimum_inverse_depth_span']:
        return empty, {**report, 'reason': 'unobservable_scale_and_offset'}
    design = np.column_stack((a, np.ones_like(a)))
    keep = ~test
    for _ in range(5):
        if keep.sum() < 40:
            return empty, {**report, 'reason': 'outlier_rejection_removed_support'}
        coef = np.linalg.lstsq(design[keep], inv[keep], rcond=None)[0]
        residual = design@coef-inv
        median = np.median(residual[keep])
        mad = 1.4826*np.median(np.abs(residual[keep]-median))
        keep = (~test) & (np.abs(residual-median) <= max(0.005, 3*mad))
    pred = design[test]@coef
    if coef[0] <= 0 or np.any(pred <= 0) or not np.isfinite(coef).all():
        return empty, {**report, 'reason': 'invalid_inverse_depth_calibration'}
    error = np.abs(1/pred-stereo[y[test], x[test]])
    rel = error/stereo[y[test], x[test]]
    report.update(scale=float(coef[0]), offset=float(coef[1]),
                  inlier_pixels=int(keep.sum()), holdout_pixels=int(test.sum()),
                  holdout_metric_p95_m=float(np.percentile(error, 95)),
                  holdout_relative_p95=float(np.percentile(rel, 95)))
    if report['holdout_relative_p95'] > config['maximum_holdout_relative_p95']:
        return empty, {**report, 'reason': 'held_out_stereo_disagreement'}
    inverse = relative*coef[0]+coef[1]
    # Do not extrapolate relative depth beyond measured calibration support.
    supported = np.isfinite(inverse) & (inverse >= lo) & (inverse <= hi)
    empty[supported] = 1/inverse[supported]
    return empty, {**report, 'accepted': True, 'reason': 'held_out_stereo_pass'}


def fuse_depth(stereo, inferred, obstacle):
    depth = np.full(stereo.shape, np.nan, np.float32)
    provenance = np.zeros(stereo.shape, np.uint8)
    fill = obstacle & np.isfinite(inferred) & (inferred > 0)
    depth[fill] = inferred[fill]; provenance[fill] = 2
    measured = obstacle & np.isfinite(stereo) & (stereo > 0)
    depth[measured] = stereo[measured]; provenance[measured] = 1
    return depth, provenance


def imu_water_mask(shape, k, up):
    """Official eWaSR IMU input: 1 BELOW horizon, 0 above; capture-time attitude."""
    h, w = shape; k = np.asarray(k).reshape(3, 3)
    y, x = np.indices((h, w), dtype=np.float32)
    return (up[0]*(x-k[0, 2])/k[0, 0] + up[1]*(y-k[1, 2])/k[1, 1] + up[2] <= 0)


class SemanticDepth:
    def __init__(self, config):
        import torch
        from torchvision.models import resnet18
        from torchvision.models._utils import IntermediateLayerGetter
        self.torch = torch
        self.config = config
        torch.set_num_threads(config['torch_threads']); cv2.setNumThreads(2)
        root = Path(config['model_directory'])
        sys.path[:0] = [str(root/'Depth-Anything-V2'), str(root/'eWaSR')]
        from depth_anything_v2.dpt import DepthAnythingV2
        from wasr.decoders import EWaSRDecoder
        # Same official eWaSR modules/key names; no unnecessary ImageNet
        # checkpoint download or training-only Lightning dependency.
        class EWaSR(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.backbone = IntermediateLayerGetter(resnet18(weights=None),
                    {'layer4': 'out', 'layer1': 'skip1', 'layer2': 'skip2', 'layer3': 'aux'})
                self.decoder = EWaSRDecoder(num_classes=3, ch=512, L=6,
                    imu=True, mixer='CCCCSS', ch_sim=256, enricher='SS', project=False)
            def forward(self, image, imu):
                f = self.backbone(image)
                return self.decoder(f['out'], f['aux'], f['skip2'], f['skip1'], imu[:, None].float())
        self.seg = EWaSR()
        state = torch.load(root/'ewasr_resnet18_imu.pth', map_location='cpu', weights_only=True)
        self.seg.load_state_dict(state.get('model', state), strict=True)
        self.seg.eval()
        self.depth = DepthAnythingV2(encoder='vits', features=64, out_channels=[48, 96, 192, 384])
        self.depth.load_state_dict(torch.load(root/'depth_anything_v2_vits.pth', map_location='cpu', weights_only=True), strict=True)
        self.depth.eval()
        self.stereo_config = yaml.safe_load((Path(__file__).resolve().parents[1]/'config/vessel_stereo_depth.yaml').read_text())

    def segment(self, bgr, k, up):
        torch = self.torch
        size = (self.config['segmentation_width'], self.config['segmentation_height'])
        rgb = cv2.cvtColor(cv2.resize(bgr, size), cv2.COLOR_BGR2RGB)
        normalized = (rgb.astype(np.float32)/255-np.array([.485, .456, .406], np.float32))/np.array([.229, .224, .225], np.float32)
        mask = cv2.resize(imu_water_mask(bgr.shape[:2], k, up).astype(np.uint8), size, interpolation=cv2.INTER_NEAREST)
        with torch.inference_mode():
            logits = self.seg(torch.from_numpy(normalized.transpose(2, 0, 1).copy())[None], torch.from_numpy(mask)[None])
            logits = torch.nn.functional.interpolate(logits, bgr.shape[:2], mode='bilinear', align_corners=False)
            probabilities = logits.softmax(1)[0].numpy()
        return probabilities

    def feature_masks(self, probabilities):
        margin = self.config['feature_boundary_margin_px']
        return [cv2.GaussianBlur(cv2.erode(
            (p[0] >= self.config['obstacle_probability']).astype(np.uint8),
            np.ones((2*margin+1, 2*margin+1), np.uint8)).astype(np.float32), (5, 5), 0)
            for p in probabilities]

    def process(self, left, right, k, baseline, up_left, up_right, segmented=None, stereo_only=False):
        if abs(baseline-.12) > 1e-5 or left.shape != right.shape:
            raise ValueError('Stereo calibration mismatch')
        started = time.monotonic(); t = started
        probabilities, right_probs = segmented if segmented is not None else (
            self.segment(left, k, up_left), self.segment(right, k, up_right))
        timing = {'ewasr_s': time.monotonic()-t}; t = time.monotonic()
        relative = (np.full(left.shape[:2],np.nan,np.float32) if stereo_only else
                    self.depth.infer_image(left, input_size=self.config['depth_anything_input_size']))
        timing['depth_anything_s'] = time.monotonic()-t; t = time.monotonic()
        scale = min(1., self.config['stereo_width']/left.shape[1])
        size = (round(left.shape[1]*scale), round(left.shape[0]*scale))
        cfg = copy.deepcopy(self.stereo_config)
        cfg['depth']['min_depth_m'] = self.config['minimum_depth_m']
        cfg['depth']['max_depth_m'] = self.config['maximum_depth_m']
        # Preserve existing LR/texture/photometric checks. Search width scales
        # with focal length, retaining the same minimum physical range.
        cfg['depth']['matcher']['numDisparities'] = int(16*np.ceil((k[0, 0]*scale*baseline/cfg['depth']['min_depth_m']+16)/16))
        mm, valid, disparity = stereo_depth(cv2.resize(left, size), cv2.resize(right, size), k[0, 0]*scale, baseline, cfg)
        stereo = mm.astype(np.float32)*.001; stereo[valid == 0] = np.nan
        stereo = cv2.resize(stereo, (left.shape[1], left.shape[0]), interpolation=cv2.INTER_NEAREST)
        timing['stereo_s'] = time.monotonic()-t; t = time.monotonic()
        obstacle = probabilities[0] >= self.config['obstacle_probability']
        if stereo_only:
            mono,fit=relative,dict(accepted=False,reason='monocular_enhancement_pending')
        else:
            mono, fit = metric_fit(relative, stereo, obstacle, self.config)
        metric, provenance = fuse_depth(stereo, mono, obstacle)
        # Exclude uncertain semantic boundaries from feature extraction, not
        # by turning wave crests into rigid obstacle features.
        masks = (None if self.config.get('_native_semantic_features', False) else
                 self.feature_masks((probabilities, right_probs)))
        timing['fusion_s'] = time.monotonic()-t; timing['total_s'] = time.monotonic()-started
        classes = probabilities.argmax(0).astype(np.uint8)
        audit = {'timing': timing, 'metric_fit': fit,
            'class_pixels': {str(i): int(np.sum(classes == i)) for i in range(3)},
            'provenance_pixels': {str(i): int(np.sum(provenance == i)) for i in range(3)},
            'stereo_points_removed_as_water': int(np.sum(np.isfinite(stereo) & (classes == 1))),
            'stereo_points_removed_as_sky': int(np.sum(np.isfinite(stereo) & (classes == 2))),
            'depth_convention': 'optical Z metres; 1 stereo / 2 stereo-calibrated monocular',
            'water_is_free_space': False}
        return {'metric': metric, 'stereo': stereo, 'relative': relative, 'classes': classes, 'obstacle':obstacle,
                'provenance': provenance, 'masks': masks, 'audit': audit}

    def enhance(self, left, measured):
        """Optional dense fill of this same source; never delay measured stereo."""
        start=time.monotonic()
        relative=self.depth.infer_image(left,input_size=self.config['depth_anything_input_size'])
        inferred,fit=metric_fit(relative,measured['stereo'],measured['obstacle'],self.config)
        metric,provenance=fuse_depth(measured['stereo'],inferred,measured['obstacle'])
        audit=copy.deepcopy(measured['audit'])
        audit['metric_fit']=fit
        audit['timing']['monocular_enhancement_s']=time.monotonic()-start
        audit['provenance_pixels']={str(i):int(np.sum(provenance==i)) for i in range(3)}
        return dict(measured,relative=relative,metric=metric,provenance=provenance,audit=audit)


def save_panel(path, left, output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 3, figsize=(13, 8))
    axes[0, 0].imshow(cv2.cvtColor(left, cv2.COLOR_BGR2RGB)); axes[0, 0].set_title('Original left RGB')
    colors = np.array([[247, 195, 37], [41, 167, 224], [90, 75, 164]], np.uint8)
    axes[0, 1].imshow(colors[output['classes']]); axes[0, 1].set_title('eWaSR: obstacle / water / sky')
    axes[0, 2].imshow(output['relative'], cmap='magma'); axes[0, 2].set_title('DA-V2: relative inverse depth')
    for ax, name in zip(axes[1, :2], ['stereo', 'metric']):
        p = ax.imshow(output[name], cmap='viridis', vmin=.5, vmax=20); ax.set_title(name+' optical Z (m)')
        fig.colorbar(p, ax=ax, shrink=.7)
    axes[1, 2].imshow(output['provenance'], vmin=0, vmax=2); axes[1, 2].set_title('0 invalid / 1 stereo / 2 inferred')
    for ax in axes.flat: ax.axis('off')
    fig.tight_layout(); fig.savefig(path, dpi=120); plt.close(fig)
