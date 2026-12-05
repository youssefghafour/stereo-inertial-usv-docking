"""Valid-only spatial support for mapped-approach stereo obstacles.

Keep the original 5x5 window, 0.25 px median tolerance and 12-pixel support.
An invalid stereo return cannot supply a median; a different disparity surface
cannot supply support. This veto is independent of target, map and desired path.
All retained points are preserved, rather than selecting one voxel representative.
"""
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


def supported_obstacles(depth, disparity, k, camera, cfg, original_good=None):
    v,u=np.indices(depth.shape)
    lateral=-(u-k[0,2])*depth/k[0,0]
    height=camera[2]-(v-k[1,2])*depth/k[1,1]
    eligible=(np.isfinite(depth)&(depth>=cfg['minimum_depth_m']) &
              (np.hypot(depth,lateral)<=cfg['maximum_depth_m']) &
              (height>=cfg['minimum_height_m'])&(height<=cfg['maximum_height_m']) &
              np.isfinite(disparity)&(disparity>0))
    valid_disparity=np.where(eligible,disparity,np.nan)
    windows=sliding_window_view(np.pad(valid_disparity,2,constant_values=np.nan),(5,5))[eligible]
    # Each selected window contains its finite central pixel: no all-NaN median.
    median=np.full(depth.shape,np.nan,dtype=np.float32)
    support=np.zeros(depth.shape,dtype=np.uint8)
    if len(windows):
        median[eligible]=np.nanmedian(windows,axis=(-2,-1))
        support[eligible]=np.sum(np.abs(windows-disparity[eligible,None,None])<=.25,axis=(-2,-1))
    good=eligible&(np.abs(disparity-median)<=.25)&(support>=12)
    if original_good is not None:
        good &= original_good  # Additional veto only; never re-enable a rejected return.
    points=np.column_stack((camera[0]+depth[good],camera[1]+lateral[good]))
    return dict(good=good,points=points,pixels=np.column_stack(np.nonzero(good))[:,::-1],
                median=median,support=support,eligible=eligible,height=height)
