#!/usr/bin/env python3
"""Wave-only temporal front-end; reuse the unchanged stereo/DA-V2 workers."""
import json
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT/'tools'))

import cv2
import numpy as np
import torch
import yaml
from std_msgs.msg import String

import vessel_slam_semantic as original
from vessel_semantic_depth import SemanticDepth
from vessel_slam_imu_stereo import stamp_ns
from mobile_water import MobileWater


class WaveSemanticDepth(SemanticDepth):
    def __init__(self, config):
        # Reuse inherited metric processing, without loading the unused eWaSR.
        self.config = config
        self.torch = torch
        torch.set_num_threads(config['torch_threads'])
        cv2.setNumThreads(2)
        self.mobile = MobileWater(config)
        sys.path.insert(0, str(Path(config['model_directory'])/'Depth-Anything-V2'))
        from depth_anything_v2.dpt import DepthAnythingV2
        self.depth = DepthAnythingV2(encoder='vits', features=64, out_channels=[48, 96, 192, 384])
        self.depth.load_state_dict(torch.load(Path(config['model_directory'])/'depth_anything_v2_vits.pth',
                                             map_location='cpu', weights_only=True), strict=True)
        self.depth.eval()
        self.stereo_config = yaml.safe_load((ROOT/'config/vessel_stereo_depth.yaml').read_text())

    def segment(self, bgr, k, up):
        # Used only by inherited synthetic warm-up. Live pairs use named cameras.
        return self.mobile.predict(bgr, 'left', source_ns=None)[0]

    def process(self, left, right, k, baseline, up_left, up_right, segmented=None, stereo_only=False):
        if segmented is None:
            segmented = (self.mobile.predict(left, 'left', None)[0],
                         self.mobile.predict(right, 'right', None)[0])
        return super().process(left, right, k, baseline, up_left, up_right,
                               segmented=segmented, stereo_only=stereo_only)


class WaveSemanticStereo(original.SemanticStereo):
    def segment(self, message, up, brackets):
        started = time.monotonic()
        left = self.bridge.imgmsg_to_cv2(message.rgb, 'bgr8')
        right = self.bridge.imgmsg_to_cv2(message.depth, 'bgr8')
        source = stamp_ns(message.rgb.header.stamp)
        if source != stamp_ns(message.depth.header.stamp):
            raise ValueError('Temporal stereo inputs must share a source timestamp')
        (left_probs, left_audit), (right_probs, right_audit) = self.model.mobile.predict_pair(left, right, source)
        probabilities = (left_probs, right_probs)
        masks = None if self.feature_extractor is not None else self.model.feature_masks(probabilities)
        duration = time.monotonic()-started
        self.diagnostics.publish(String(data=json.dumps(dict(kind='temporal_segmentation',
            source_stamp_ns=source, cameras=[left_audit, right_audit], stereo_pair_s=duration))))
        return message, up, brackets, left, right, probabilities, masks, duration

    def work(self, job):
        message, output = super().work(job)
        output['audit']['semantic_model'] = 'Mobile WaSR-T MaSTr1325'
        timing = output['audit']['timing']
        timing['mobile_wasrt_stereo_pair_s'] = timing.pop('ewasr_s')
        return message, output


def save_wave_panel(path, left, output):
    """Keep the existing six evidence panels, labelled with the actual model."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 3, figsize=(13, 8))
    axes[0, 0].imshow(cv2.cvtColor(left, cv2.COLOR_BGR2RGB))
    axes[0, 0].set_title('Original left RGB')
    colors = np.array([[247, 195, 37], [41, 167, 224], [90, 75, 164]], np.uint8)
    axes[0, 1].imshow(colors[output['classes']])
    axes[0, 1].set_title('Mobile WaSR-T: obstacle / water / sky')
    axes[0, 2].imshow(output['relative'], cmap='magma')
    axes[0, 2].set_title('DA-V2: relative inverse depth')
    for ax, name in zip(axes[1, :2], ['stereo', 'metric']):
        p = ax.imshow(output[name], cmap='viridis', vmin=.5, vmax=20)
        ax.set_title(name+' optical Z (m)')
        fig.colorbar(p, ax=ax, shrink=.7)
    axes[1, 2].imshow(output['provenance'], vmin=0, vmax=2)
    axes[1, 2].set_title('0 invalid / 1 stereo / 2 inferred')
    for ax in axes.flat:
        ax.axis('off')
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main():
    # Dependency injection is confined to this process; no calm file is changed.
    original.SemanticDepth = WaveSemanticDepth
    original.SemanticStereo = WaveSemanticStereo
    original.save_panel = save_wave_panel
    original.main()


if __name__ == '__main__':
    main()
