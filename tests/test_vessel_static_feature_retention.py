"""Focused temporal-mask checks; no ROS publishers or simulator."""
import json
from pathlib import Path
import sys

import cv2
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'tools'))
from vessel_static_feature_retention import StaticFeatureRetention
from vessel_semantic_features import exclusion_masks


def fixture():
    config=dict(maximum_tracks=300,maximum_gap_s=.2,maximum_semantic_age_s=.75,
        maximum_depth_m=3.,minimum_track_observations=3,forward_backward_px=1.,
        epipolar_px=1.,minimum_patch_correlation=.9,rigid_residual_m=.03,restore_radius_px=4)
    rng=np.random.default_rng(15)
    left=cv2.GaussianBlur(rng.integers(0,256,(240,320,3),dtype=np.uint8),(3,3),.6)
    right=np.zeros_like(left);right[:,:-16]=left[:,16:]
    k=np.array([[240.,0,160],[0,240,120],[0,0,1.]])
    uv=np.array([(x,y) for x in range(48,280,20) for y in range(40,200,20)],np.float32)
    z=240*.12/16
    xyz=np.column_stack(((uv[:,0]-160)*z/240,(uv[:,1]-120)*z/240,np.full(len(uv),z)))
    packet=dict(points=xyz,keypoints=np.column_stack((uv,np.zeros((len(uv),5)))),base_camera=np.eye(4))
    return StaticFeatureRetention(config),left,right,k,packet


def probabilities(kind):
    p=np.full((3,240,320),.01,np.float32);p[kind]=.98
    return [p.copy(),p.copy()]


def step(tracker,left,right,k,packet,time,kind):
    p=probabilities(kind);m=exclusion_masks(p,.7,3)
    result,audit=tracker.prepare(left,right,p,m,k,.12,np.eye(3),round(time*1e9))
    tracker.remember(packet,p)
    return result,audit


def test_false_water_requires_three_current_supported_observations():
    t,l,r,k,f=fixture()
    step(t,l,r,k,f,1.,0)
    _,a=step(t,l,r,k,f,1.06,1)
    assert a['restored_tracks']==0
    before=l.copy();mask,a=step(t,l,r,k,f,1.12,1)
    assert a['restored_tracks']>=15 and a['restored_pixels'][0]>0
    assert a['maximum_semantic_age_s']<=.12+1e-7
    assert np.count_nonzero(mask[0]) < .15*mask[0].size
    np.testing.assert_array_equal(before,l)


def test_never_seed_from_water_or_override_sky():
    t,l,r,k,f=fixture()
    for now in (1.,1.06,1.12,1.18):
        mask,a=step(t,l,r,k,f,now,1)
        assert not mask[0].any()
    step(t,l,r,k,f,1.24,0);step(t,l,r,k,f,1.30,0)
    mask,a=step(t,l,r,k,f,1.36,2)
    assert not mask[0].any() and not mask[1].any()


def test_semantic_evidence_expires_despite_continuous_flow():
    t,l,r,k,f=fixture();step(t,l,r,k,f,1.,0)
    for now in np.arange(1.06,1.85,.06):
        mask,a=step(t,l,r,k,f,float(now),1)
    assert not mask[0].any()


def test_reject_inconsistent_right_image_and_clock_gaps():
    t,l,r,k,f=fixture();step(t,l,r,k,f,1.,0);step(t,l,r,k,f,1.06,0)
    wrong=np.random.default_rng(13).integers(0,256,r.shape,dtype=np.uint8)
    mask,a=step(t,l,wrong,k,f,1.12,1)
    assert not mask[0].any()
    t,l,r,k,f=fixture();step(t,l,r,k,f,1.,0)
    for now in (1.5,.5):
        mask,a=step(t,l,r,k,f,now,1)
        assert not mask[0].any()


def test_current_coordinates_follow_translation():
    t,l,r,k,f=fixture();step(t,l,r,k,f,1.,0)
    step(t,l,r,k,f,1.06,0)
    affine=np.float32([[1,0,4],[0,1,2]])
    nl=cv2.warpAffine(l,affine,(320,240));nr=cv2.warpAffine(r,affine,(320,240))
    p=probabilities(1);m=exclusion_masks(p,.7,3)
    mask,a=t.prepare(nl,nr,p,m,k,.12,np.eye(3),1120000000)
    assert a['restored_tracks']>=15
    new=t.state['tracks']['left']
    old=f['keypoints'][:,:2]
    matched=np.argmin(np.linalg.norm(new[:,None,:]-old[None,:,:],axis=2),axis=1)
    shift=new-old[matched]
    np.testing.assert_allclose(np.median(shift,axis=0),[4,2],atol=.2)


def test_no_orientation_means_no_retention():
    t,l,r,k,f=fixture();step(t,l,r,k,f,1.,0)
    p=probabilities(1);m=exclusion_masks(p,.7,3)
    mask,a=t.prepare(l,r,p,m,k,.12,None,1060000000)
    assert not mask[0].any() and t.state is None


def test_measured_camera_rotation_transports_previous_stereo_tracks():
    from scipy.spatial.transform import Rotation
    t,l,r,k,f=fixture();step(t,l,r,k,f,1.,0);step(t,l,r,k,f,1.06,0)
    rotation=Rotation.from_euler('xyz',[.5,1.2,1.8],degrees=True).as_matrix()
    left_h=k@rotation.T@np.linalg.inv(k)
    z=f['points'][0,2]
    right_h=k@rotation.T@(np.eye(3)-np.outer(rotation@np.array([.12,0,0]),[0,0,1])/z)@np.linalg.inv(k)
    nl=cv2.warpPerspective(l,left_h,(320,240));nr=cv2.warpPerspective(l,right_h,(320,240))
    p=probabilities(1);m=exclusion_masks(p,.7,3)
    _,a=t.prepare(nl,nr,p,m,k,.12,rotation,1120000000)
    assert a['restored_tracks']>=15
    expected=t.pixels(f['points']@rotation,k)
    current=t.state['tracks']['left']
    residual=np.linalg.norm(current[:,None,:]-expected[None,:,:],axis=2).min(axis=1)
    assert np.percentile(residual,95)<1.
