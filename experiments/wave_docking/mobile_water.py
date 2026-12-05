"""Official Mobile WaSR-T inference, with independent stamped camera histories.

No pose, map, GPS or truth input. This checkpoint has no IMU input: the existing
Stereo/IMU estimator and capture-time map transforms still consume the IMU.
"""
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import hashlib
from pathlib import Path
import sys
import threading
import time

import cv2
import numpy as np
import torch


class CameraHistory:
    def __init__(self, model, maximum_age_s):
        self.model = model
        self.maximum_age_ns = round(maximum_age_s * 1e9)
        self.stamps = deque(maxlen=5)
        self.lock = threading.Lock()

    def prepare(self, stamp):
        if not isinstance(stamp, int) or stamp <= 0:
            raise ValueError('Temporal input requires a positive integer source timestamp')
        if self.stamps and stamp == self.stamps[-1]:
            raise ValueError('Duplicate camera exposure cannot advance temporal history')
        reason = None
        if self.stamps and stamp < self.stamps[-1]:
            reason = 'source_clock_reset'
        elif self.stamps and stamp - self.stamps[0] > self.maximum_age_ns:
            reason = 'expired_context'
        if reason:
            self.clear()
        return reason

    def clear(self):
        self.model.clear_state()
        self.stamps.clear()


class MobileWater:
    def __init__(self, config):
        settings = config['mobile_wasrt']
        source = Path(settings['source_directory'])
        weights = Path(settings['checkpoint'])
        if hashlib.sha256(weights.read_bytes()).hexdigest() != settings['checkpoint_sha256']:
            raise ValueError('Mobile WaSR-T checkpoint differs from the evaluated checkpoint')
        sys.path.insert(0, str(source))
        from wasr_t.mobile_wasr_t import wasr_temporal_lraspp_mobilenetv3
        torch.set_num_threads(config['torch_threads'])
        self.pair_pool = (ThreadPoolExecutor(max_workers=2)
                          if config.get('parallel_stereo_semantics', False) else None)
        self.size = (256, 192)  # Official checkpoint training resolution.
        self.mean = np.array([.485, .456, .406], np.float32)
        self.std = np.array([.229, .224, .225], np.float32)
        state = torch.load(weights, map_location='cpu', weights_only=True)
        self.streams = {}
        for name in ('left', 'right'):
            model = wasr_temporal_lraspp_mobilenetv3(pretrained=False, sequential=True).eval()
            model.load_state_dict(state.get('model', state), strict=True)
            model.clear_state()
            self.streams[name] = CameraHistory(model, config['maximum_source_age_s'])

    def predict_pair(self, left, right, source_ns):
        if self.pair_pool is None:
            return self.predict(left, 'left', source_ns), self.predict(right, 'right', source_ns)
        # Independent left/right model histories, same capture stamp. No reuse
        # of a previous exposure's water mask and no change to network inputs.
        a = self.pair_pool.submit(self.predict, left, 'left', source_ns)
        b = self.pair_pool.submit(self.predict, right, 'right', source_ns)
        return a.result(), b.result()

    def close(self):
        if self.pair_pool is not None:
            self.pair_pool.shutdown(wait=True)

    def predict(self, bgr, camera, source_ns=None):
        stream = self.streams[camera]
        with stream.lock, torch.inference_mode():
            start = time.monotonic()
            if source_ns is None:
                # Synthetic startup calls must never contribute temporal memory.
                stream.clear()
                reason = 'discarded_warmup'
            else:
                reason = stream.prepare(source_ns)
            history = list(stream.stamps)
            rgb = cv2.cvtColor(cv2.resize(bgr, self.size), cv2.COLOR_BGR2RGB)
            normalized = (rgb.astype(np.float32)/255 - self.mean)/self.std
            tensor = torch.from_numpy(normalized.transpose(2, 0, 1).copy())[None]
            try:
                logits = stream.model({'image': tensor})['out']
                probabilities = torch.nn.functional.interpolate(
                    logits, bgr.shape[:2], mode='bilinear', align_corners=False).softmax(1)[0].numpy()
                if not np.isfinite(probabilities).all():
                    raise ValueError('Nonfinite mobile segmentation output')
            except Exception:
                stream.clear()
                raise
            if source_ns is None:
                stream.clear()
            else:
                stream.stamps.append(source_ns)
            return probabilities, dict(camera=camera, source_stamp_ns=source_ns,
                history_source_stamps_ns=history, reset_reason=reason,
                duration_s=time.monotonic()-start, network_input_wh=list(self.size),
                semantic_model='Mobile WaSR-T MaSTr1325')
