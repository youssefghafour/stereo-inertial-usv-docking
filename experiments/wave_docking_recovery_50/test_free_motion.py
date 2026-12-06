import importlib.util
import json
import math
from pathlib import Path
import sys

import numpy as np
import pytest

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path[:0]=[str(HERE),str(ROOT/'tools')]
from free_motion import AzimuthDrive, free_plan, guidance, sample_segment


def drive():
    return AzimuthDrive(ROOT/'data/vehicle_assets/drones/selene.scn',{})


@pytest.mark.parametrize('wrench',[[4,0,0],[-4,0,0],[0,4,0],[0,-4,0],[0,0,1],[0,0,-1],[2,2,.5]])
def test_actual_mounts_recover_surge_sway_and_yaw(wrench):
    d=drive();angles=np.full(4,math.pi)
    _,desired,_,_=d.allocate(wrench,angles,3.)
    pwm,_,actual,forces=d.allocate(wrench,desired,3.)
    assert np.allclose(actual,wrench,atol=.02)
    assert all(1100<=v<=1900 for v in pwm)
    assert max(abs(forces))<=3.
    assert all(0<=a<=2*math.pi for a in desired)
    np.testing.assert_allclose(np.interp(pwm,d.pwm,d.force),forces,atol=1e-6)


def test_cleanup_finishes_after_repeated_interrupts():
    import os
    import signal
    spec=importlib.util.spec_from_file_location('wave50_cleanup',HERE/'run_wave_docking.py')
    runner=importlib.util.module_from_spec(spec);spec.loader.exec_module(runner)
    handlers={s:signal.getsignal(s) for s in (signal.SIGINT,signal.SIGTERM)}
    with runner.completing_shutdown():
        os.kill(os.getpid(),signal.SIGINT)
        os.kill(os.getpid(),signal.SIGTERM)
        assert all(signal.getsignal(s)==signal.SIG_IGN for s in handlers)
    assert all(signal.getsignal(s)==h for s,h in handlers.items())


def test_cleanup_stops_children_after_launch_parent_exited(monkeypatch):
    from types import SimpleNamespace
    import signal
    spec=importlib.util.spec_from_file_location('wave50_orphan_cleanup',HERE/'run_wave_docking.py')
    runner=importlib.util.module_from_spec(spec);spec.loader.exec_module(runner)
    alive=True;sent=[]
    def kill_group(pgid,sig):
        nonlocal alive
        sent.append((pgid,sig));alive=False
    monkeypatch.setattr(runner,'group_running',lambda pgid:alive)
    monkeypatch.setattr(runner.os,'killpg',kill_group)
    runner.stop(SimpleNamespace(pid=123456,poll=lambda:0))
    assert sent==[(123456,signal.SIGINT)]


def test_steering_does_not_assume_instantaneous_servo_motion():
    d=drive();_,_,actual,_=d.allocate([0,4,0],[math.pi]*4,3.)
    assert abs(actual[1])<1e-3  # Forward axes cannot already supply sideways force.


def test_rotate_at_rest_is_allowed_and_neutral_is_exact():
    d=drive();pwm,angles,audit=d.step([0,0,.1],[0,0,0],[math.pi]*4,1.,3.)
    assert min(pwm)<1500<max(pwm) and audit['delivered_wrench'][2]>0
    assert d.step([0,0,.1],[0,0,0],angles,2.,3.,neutral=True)[0]==[1500.]*4
    with pytest.raises(ValueError):d.allocate([math.nan,0,0],angles,3.)


def fixture():
    pc=json.loads((ROOT/'config/berth_path_demo.json').read_text());pc['path_step_m']=.025
    mc=json.loads((ROOT/'config/mapped_berth_approach.json').read_text())
    cfg=dict(numerical_epsilon_m=.0005,forward_clearance_m=.15)
    snap=dict(grid=np.zeros((120,120),np.int8),meta=dict(origin=[-3.,-3.],resolution=.1),generation=1)
    return snap,pc,mc,cfg


def test_lateral_and_rotation_paths_use_full_hull():
    snap,pc,mc,cfg=fixture()
    for goal in [[0,2,0],[0,0,math.pi/2],[-2,0,0]]:
        plan=free_plan([0,0,0],goal,snap,pc,mc,cfg)
        assert plan and np.allclose(plan['path'][-1],goal)
        assert plan['clearance_m']>=.15
    snap['grid'][25:40,25:40]=100
    assert free_plan([0,0,0],[2,0,0],snap,pc,mc,cfg) is None


def test_swept_corner_motion_is_bounded_including_pivots():
    p=sample_segment([0,0,0],[2,1,math.pi/2],.005,.8)
    assert np.max(np.linalg.norm(np.diff(p[:,:2],axis=0),axis=1)+.8*abs(np.diff(p[:,2])))<=.005+1e-10


def test_follower_has_real_lateral_and_standstill_yaw_demands():
    cfg=dict(maximum_sway_speed_mps=.1,maximum_reverse_speed_mps=.1,maximum_yaw_rate_rad_s=.15)
    v,_,_=guidance(np.array([[0,0,0],[0,1,0]]),[0,0,0],0,.3,cfg)
    assert v[0]==0 and v[1]>0
    v,_,_=guidance(np.array([[0,0,0],[0,0,1.]]),[0,0,0],0,.3,cfg)
    assert np.allclose(v[:2],0) and v[2]>0


def test_ros_drive_and_coordinator_ownership(tmp_path, monkeypatch):
    import rclpy
    import gps_imu_quay_approach
    # Test this checkout even when another docking_sim is in the ROS overlay.
    monkeypatch.setattr(gps_imu_quay_approach, 'get_package_share_directory', lambda _: str(ROOT))
    from drive_node import FreeDrive
    cfg=json.loads((ROOT/'config/full_mock_slam_internal_docking.json').read_text())
    cfg.update(json.loads((ROOT/'config/vessel_post_pair_docking.json').read_text()))
    cfg['wave_control']=json.loads((HERE/'wave_config.json').read_text())
    cfg.update(map_size_xy_m=[4.,4.],resolution_m=.1,localisation_description='Offline test, no pose source')
    rclpy.init(args=['--ros-args','-p','use_sim_time:=true'])
    node=FreeDrive(tmp_path,cfg)
    try:
        from std_msgs.msg import String
        topics={s.topic_name for s in node.subscriptions}
        assert '/sensors/odometry' not in topics and '/localization/odometry' in topics
        assert '/servo_states' in topics
        assert not any('image' in t or 'rgbd' in t for t in topics)
        first=[[0,0,0],[5,0,0]]
        node.receive(String(data=json.dumps(dict(sequence=0,mode='path',goal_epoch=1,path=first,reference_path=first))))
        node.receive(String(data=json.dumps(dict(sequence=1,mode='path',goal_epoch=1,path=[[0,1,0],[5,0,0]],reference_path=[[0,1,0],[5,0,0]]))))
        np.testing.assert_array_equal(node.reference,first)
        assert not node.reference.flags.writeable
        node.guard(String(data=json.dumps(dict(timed_out=True,active_timeout_events=1))))
        assert not node.halted and node.intent['mode']=='path'
    finally:
        node.publish([1500.]*4);node.log.close();node.destroy_node();rclpy.shutdown()
    spec=importlib.util.spec_from_file_location('free_coordinator',HERE/'wave_docking.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    from continuous_mock_approach import Evidence
    folder=tmp_path/'parent';folder.mkdir()
    rclpy.init(args=['--ros-args','-p','use_sim_time:=true'])
    evidence=Evidence(folder);parent=module.FreeDocking(folder,None,cfg,evidence)
    try:
        assert not any('thruster_setpoints' in p.topic_name or 'servo_setpoints' in p.topic_name for p in parent.publishers)
        parent.publish([1500.]*4)
    finally:
        parent.close();parent.destroy_node();evidence.file.close();rclpy.shutdown()


def drift_config():
    return json.loads((HERE/'wave_config.json').read_text())['free_motion']


@pytest.fixture
def frozen_post_capture():
    from decoupled_stereo import freeze
    from vessel_wave_pose import capture_pose
    history=[dict(stamp_s=t,position=[0.,0.,0.],quaternion=[0.,0.,0.,1.],yaw=0.)
             for t in (9.95,10.05)]
    pose,audit=capture_pose(history,10.,.2)
    assert audit['reason']=='accepted'
    depth=np.full((480,640),5.,np.float32)
    job=freeze(dict(pose=pose,depth=depth,good=np.ones_like(depth,bool),
        k=np.array([[440.,0,320],[0,440.,240],[0,0,1]]),left=np.zeros((480,640,3),np.uint8),
        source=10.,rgb_stamp=10.,depth_stamp=10.,activation_stamp=1.,map_generation=3,
        camera=[.596,.06,.23],enqueue_mono=0.,phase_at_enqueue='VISUAL_BERTH_SELECTION'))
    boxes=[dict(index=i,class_name='post',confidence=c,xyxy=[x-8,210,x+8,235])
           for i,(x,c) in enumerate([(180,.9),(320,.88),(460,.80)])]
    cfg=json.loads((ROOT/'config/full_mock_slam_internal_docking.json').read_text())
    cfg.update(json.loads((ROOT/'config/vessel_post_pair_docking.json').read_text()))
    pc=json.loads((ROOT/'config/berth_path_demo.json').read_text())
    return job,boxes,cfg,pc


def test_nested_capture_audit_reproduces_original_partial_lock(frozen_post_capture):
    from post_pair_docking import PostPairLandmarks
    job,boxes,cfg,pc=frozen_post_capture
    book=PostPairLandmarks(cfg,pc)
    # Reproduce both recorded failures without starting ROS or loading a model.
    with pytest.raises(TypeError,match='mappingproxy'):
        book.observe(boxes,job,10.5)
    assert book.locked_id=='post_pair_001' and book.target() is None


@pytest.mark.parametrize('with_interpolation_audit',[True,False])
def test_wave_detection_worker_saves_frozen_capture_and_keeps_lock(
        frozen_post_capture,tmp_path,with_interpolation_audit):
    from types import MappingProxyType,SimpleNamespace
    from decoupled_stereo import freeze,plain
    spec=importlib.util.spec_from_file_location('capture_fix_coordinator',HERE/'wave_docking.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    from post_pair_docking import PostPairLandmarks
    job,boxes,cfg,pc=frozen_post_capture
    if not with_interpolation_audit:
        pose=dict(job['pose']);pose.pop('capture_interpolation')
        job=freeze(dict(job,pose=pose))
    prediction=SimpleNamespace(boxes=[SimpleNamespace(cls=np.array(1),conf=np.array(b['confidence']),
        xyxy=[SimpleNamespace(cpu=lambda b=b:np.array(b['xyxy']))]) for b in boxes],
        plot=lambda:np.zeros((480,640,3),np.uint8))
    node=object.__new__(module.FreeDocking)
    node.model=SimpleNamespace(names={1:'post'},predict=lambda **_: [prediction])
    node.pc=pc;node.output=tmp_path;node.landmarks=PostPairLandmarks(cfg,pc)
    import threading
    node.lock=threading.RLock();node.phase='VISUAL_BERTH_SELECTION';node.now=lambda:10.5
    for name in ('association_discarded','association_accepted','seen_after_lock',
                 'persistent_cycles','out_of_view_cycles','association_completed'):
        setattr(node,name,0)
    node.association_latencies=[];events=[];published=[]
    node.evidence=SimpleNamespace(write=lambda kind,**fields:events.append(dict(kind=kind,**fields)))
    node.landmark_pub=SimpleNamespace(publish=published.append)
    node.image_pub=SimpleNamespace(publish=lambda _:None)
    from builtin_interfaces.msg import Time
    node.get_clock=lambda:SimpleNamespace(now=lambda:SimpleNamespace(to_msg=lambda:Time(sec=10)))
    node.detection_job(job)  # Actual inherited association, publication and evidence path.
    saved=json.loads((tmp_path/'selected_capture.json').read_text())
    target=node.landmarks.target()
    assert node.association_completed==node.association_accepted==1
    assert saved['landmark']['berth_id']=='post_pair_001'
    assert saved['pose']==plain(job['pose'])
    assert json.loads(published[0].data)['post_pair_001']['capture_pose']==saved['pose']
    if with_interpolation_audit:
        assert isinstance(job['pose']['capture_interpolation'],MappingProxyType)
        target['capture_pose']['capture_interpolation']['reason']='changed_local_copy'
        assert node.landmarks.target()['capture_pose']['capture_interpolation']['reason']=='accepted'
    assert isinstance(job,MappingProxyType) and not job['depth'].flags.writeable
    original_gap=node.landmarks.target()['coarse_gap']
    # A later camera pose / disappearance must not move the saved target.
    newer_pose=plain(job['pose']);newer_pose.update(stamp_s=11.,position=[2.,0.,0.])
    newer=freeze(dict(job,pose=newer_pose,source=11.,rgb_stamp=11.,depth_stamp=11.))
    prediction.boxes=[];node.now=lambda:11.5;node.detection_job(newer)
    assert node.association_completed==2 and node.landmarks.target()['coarse_gap']==original_gap
    assert events[-1]['decision']['stored_target_available']


def test_predictive_lateral_demand_opposes_developing_drift():
    from drift_recovery import DriftCompensator
    cfg=drift_config();d=DriftCompensator(cfg['drift']);path=np.array([[0.,0,0],[8,0,0]])
    d.velocity_update([.3,.06],0,1.,'slam_map')
    v,a=d.correct([.3,0,0],[2,0,0],path,path,False,cfg)
    assert v[1]<0 and a['predicted_cross_track_m']>0 and abs(v[1])<=.1


def test_recovery_speed_reaches_guidance_and_feedback_without_changing_normal_limits():
    from drift_recovery import DriftCompensator,motion_limits
    cfg=drift_config()
    cfg['drift'].update(recovery_surge_mps=.20,recovery_sway_mps=.20)
    d=DriftCompensator(cfg['drift'])
    for path,axis in [(np.array([[0.,0,0],[0,2.,0]]),1),(np.array([[0.,0,0],[2.,0,0]]),0)]:
        for recovering in (False,True):
            limits=motion_limits(cfg,recovering)
            desired,_,_=guidance(path,[0.,0.,0.],0,.20,limits)
            commanded,_=d.correct(desired,[0.,0.,0.],path,path,recovering,cfg)
            expected=.20 if recovering or axis==0 else .10
            assert commanded[axis]==pytest.approx(expected)
    assert cfg['maximum_sway_speed_mps']==.10  # Shared config is never mutated.


def test_prediction_triggers_recovery_before_one_metre_and_hysteresis():
    from drift_recovery import recovery_decision
    cfg=drift_config()['drift'];path=np.array([[0.,0,0],[8,0,0]])
    active,goal,a=recovery_decision(path,[2,.95,0],.1,False,cfg)
    assert active and a['predicted_reference_cross_track_m']>1 and goal[1]==0
    assert recovery_decision(path,[2,.5,0],0,True,cfg)[0]
    assert not recovery_decision(path,[2,.1,0],0,True,cfg)[0]


def test_recovery_logging_preserves_existing_decisions_and_names_blockers():
    from drift_recovery import recovery_decision
    cfg=drift_config()['drift'];path=np.array([[0.,0,0],[8,0,0]])
    for active in (False,True):
        for cross in (-1.1,-.2,0.,.15,.2,.21,.95,1.1):
            for velocity in (-.2,0.,.2):
                predicted=cross+cfg['prediction_s']*velocity
                expected=(not(abs(cross)<=cfg['recovery_exit_m'] and abs(predicted)<=cfg['recovery_exit_m'])
                          if active else max(abs(cross),abs(predicted))>=cfg['recovery_enter_m'])
                result,_,audit=recovery_decision(path,[2,cross,.3],velocity,active,cfg)
                assert result==expected
                assert audit['stability_dwell_s']==0 and not audit['covariance_gate_used']
                assert not audit['heading_gate_used'] and not audit['tracking_status_gate_used']
    _,_,audit=recovery_decision(path,[2,.15,0],.1,True,cfg)
    assert audit['exit_blockers']==['predicted_cross_track_above_exit']
    _,_,audit=recovery_decision(path,[2,.3,0],-.2,True,cfg)
    assert audit['exit_blockers']==['current_cross_track_above_exit']


def test_frame_change_resets_velocity_but_preserves_force_memory():
    from drift_recovery import DriftCompensator
    cfg=drift_config()['drift'];d=DriftCompensator(cfg)
    for t in np.arange(0,30,.1): d.observe_correction([0,2,0],0,float(t),'gps',True)
    old=d.correction_enu.copy();assert old[1]>1.
    d.velocity_update([1,0],0,1,'gps_enu')
    d.velocity_update([0,.2],math.pi/2,2,'slam_map')
    np.testing.assert_allclose(d.velocity,[-.2,0],atol=1e-9)
    np.testing.assert_array_equal(d.correction_enu,old)
    np.testing.assert_allclose(d.feedforward(math.pi/2)[:2],[old[1],0],atol=1e-9)


def test_duplicate_measurement_does_not_advance_filter():
    from drift_recovery import DriftCompensator
    d=DriftCompensator(drift_config()['drift'])
    d.velocity_update([.2,.1],0,1.,'slam_map')
    before=d.velocity.copy();d.velocity_update([3,3],0,1.,'slam_map')
    np.testing.assert_array_equal(d.velocity,before)


def test_simple_lateral_recovery_converges_with_constant_disturbance():
    from drift_recovery import DriftCompensator,recovery_decision
    cfg=drift_config();d=DriftCompensator(cfg['drift']);ref=np.array([[0.,0,0],[8,0,0]])
    pose=np.array([2.,1.2,0.]);velocity=np.zeros(2);recovering=False;entered=False
    for i in range(400):
        d.velocity_update(velocity,0,i*.1,'slam_map')
        recovering,goal,_=recovery_decision(ref,pose,float(d.velocity[1]),recovering,cfg['drift'])
        entered|=recovering
        path=np.array([pose,goal]) if recovering else ref
        v,_,_=guidance(path,pose,0,.3,cfg)
        v,a=d.correct(v,pose,path,ref,recovering,cfg)
        velocity=v[:2]+[0,.025]  # Kinematic test, not a Stonefish dynamics claim.
        pose[:2]+=velocity*.1
    assert entered and abs(pose[1])<.2 and not recovering


def test_feedforward_never_bypasses_force_or_pwm_limits():
    d=drive();pwm,angles,audit=d.step([.3,.1,.1],[0,0,0],[math.pi]*4,1,3,feedforward=[0,100,0])
    assert max(abs(x) for x in audit['forces'])<=3 and all(1100<=v<=1900 for v in pwm)


def test_semantic_warmup_uses_the_same_native_feature_configuration(tmp_path):
    spec=importlib.util.spec_from_file_location('wave50_runner',HERE/'run_wave_docking.py')
    runner=importlib.util.module_from_spec(spec);spec.loader.exec_module(runner)
    command=runner.warm_semantic_command(tmp_path)
    assert f'feature_config:={tmp_path}/slam.yaml' in command
    assert f'semantic_config:={tmp_path}/semantic.json' in command
    assert 'use_sim_time:=true' in command
    assert 'semantic_vo:=true' in (HERE/'run_wave_docking.py').read_text()




