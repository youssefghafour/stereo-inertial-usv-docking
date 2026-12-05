#!/usr/bin/env python3
"""Measured stereo + Mobile WaSR-T only. Depth Anything is never loaded."""
from pathlib import Path
import sys
import time

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path[:0]=[str(HERE.parent/'wave_docking'),str(ROOT/'tools')]
import wave_semantic as previous
import vessel_slam_semantic as original
from vessel_semantic_depth import SemanticDepth
from mobile_water import MobileWater
import cv2
import torch
import yaml


class MeasuredDepth(SemanticDepth):
    def __init__(self,config):
        self.config=config;self.torch=torch
        torch.set_num_threads(config['torch_threads']);cv2.setNumThreads(2)
        self.mobile=MobileWater(config)
        self.stereo_config=yaml.safe_load((ROOT/'config/vessel_stereo_depth.yaml').read_text())

    def segment(self,bgr,k,up):
        return self.mobile.predict(bgr,'left',None)[0]

    def process(self,left,right,k,baseline,up_left,up_right,segmented=None,stereo_only=True):
        if segmented is None:
            segmented=(self.mobile.predict(left,'left',None)[0],self.mobile.predict(right,'right',None)[0])
        result=super().process(left,right,k,baseline,up_left,up_right,segmented=segmented,stereo_only=True)
        result['audit']['metric_fit']=dict(accepted=False,reason='Depth_Anything_disabled_in_free_motion_experiment')
        return result


class MeasuredStereo(previous.WaveSemanticStereo):
    def enhance(self,job):
        # Existing asynchronous slot forwards the same measured stereo to RTAB-Map.
        # It performs no monocular inference and introduces no inferred depth.
        message,left,result=job
        with self.enhanced_lock:self.enhanced_ready=(message,result)
        source=original.stamp_ns(message.rgb.header.stamp)
        if self.evidence and source*1e-9-self.last_evidence>=self.config['evidence_period_s']:
            self.last_evidence=source*1e-9
            self.evidence_worker.submit((message,left,result))


def panel(path,left,result):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,3,figsize=(12,4))
    axes[0].imshow(cv2.cvtColor(left,cv2.COLOR_BGR2RGB));axes[0].set_title('Left RGB')
    axes[1].imshow(result['classes'],vmin=0,vmax=2);axes[1].set_title('Mobile WaSR-T')
    axes[2].imshow(result['metric'],vmin=.5,vmax=20);axes[2].set_title('Measured stereo metres; no DA-V2')
    for ax in axes:ax.axis('off')
    fig.tight_layout();fig.savefig(path,dpi=100);plt.close(fig)


if __name__=='__main__':
    original.SemanticDepth=MeasuredDepth;original.SemanticStereo=MeasuredStereo;original.save_panel=panel
    original.main()
