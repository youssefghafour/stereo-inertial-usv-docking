#!/usr/bin/env python3
"""One configured GPS-to-real-SLAM staged docking run, with immutable evidence."""
import argparse
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import shlex
import signal
import subprocess
import sys
import time
import yaml

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BASELINE = HERE.parent/'wave_docking/baseline'
LABEL = '50% waves: Stereo/IMU SLAM docking with predictive drift compensation and path recovery.'
FILES = ['tools/semantic_slam_docking.py', 'tools/build_vessel_site.py', 'src/vessel_slam_simulator.cpp', 'launch/vessel_site.launch.py', 'launch/vessel_stereo_inertial_slam.launch.py', 'tools/vessel_slam_semantic.py', 'tools/mock_docking_maps.py', 'tools/continuous_mock_approach.py', 'tools/full_mock_slam_docking.py', 'tools/post_pair_docking.py', 'config/vessel_post_pair_docking.json', 'tools/post_pair_progress.py', 'tools/berth_path_demo.py', 'tools/vessel_semantic_depth.py']
CURRENT_SLAM_FILES = {'tools/vessel_slam_semantic.py', 'tools/vessel_slam_imu_stereo.py',
    'tools/vessel_wave_pose.py', 'tools/vessel_graph_map.py', 'tools/vessel_semantic_depth.py',
    'experiments/wave_docking/wave_command_timing.py', 'experiments/wave_docking/wave_docking.py',
    'experiments/wave_docking/mobile_water.py', 'experiments/wave_docking/wave_semantic.py',
    'tools/vessel_semantic_features.py', 'src/vessel_semantic_features.cpp',
    'launch/vessel_stereo_inertial_slam.launch.py', 'src/vessel_slam_simulator.cpp'}


def prepare(out, post_pair=False, recovery_step1=False, recovery_step2=False, close_range_stereo=False):
    if (out/'ATTEMPT_STARTED.json').exists():
        raise FileExistsError('Started evidence cannot be reused')
    out.mkdir(parents=True, exist_ok=True)
    cfg = json.loads((ROOT/'config/docking_profile.json').read_text())
    cfg.update(spawn_ned=[8.,17.5,.07], gps_wait_pose_site_xy=[8.,5.5],
               no_gps_start=False, gps_trigger_distance_m=10., goal_selection_distance_m=7.,
               maximum_runtime_sim_s=300., maximum_runtime_wall_s=3600.)
    cfg['motion_overrides']['gps_maximum_force_per_thruster_n'] = 15.
    cfg['wave_control']['motion_overrides']['gps_maximum_force_per_thruster_n'] = 15.
    cfg['detector_weights'] = os.environ.get('USV_DETECTOR_WEIGHTS', str(ROOT/'models/post_detector.pt'))
    runtime = json.loads((ROOT/'config/runtime_profile.json').read_text())
    runtime['presentation_centre'] = [8.,10.,-.5]
    workspace = Path(os.environ.get('USV_WORKSPACE', str(ROOT.parents[1])))
    runtime['engine_library_dir'] = str(workspace/'reference/stonefish_performance_install/lib')
    semantic = json.loads((ROOT/'config/semantic_profile.json').read_text())
    cache = Path(os.environ.get('USV_MODEL_CACHE', str(Path.home()/'.cache/usv-docking')))
    semantic['model_directory'] = str(cache)
    semantic['mobile_wasrt']['source_directory'] = str(cache/'WaSR-T')
    semantic['mobile_wasrt']['checkpoint'] = str(cache/'wasrt_mobile_mastr1325.pth')
    semantic['warm_ready_file'] = str(out.resolve()/'SEMANTIC_READY.json')
    semantic.pop('static_feature_retention', None)
    for name,data in [('docking.json',cfg),('runtime.json',runtime),('semantic.json',semantic)]:
        (out/name).write_text(json.dumps(data,indent=2)+'\n')
    for name in ('slam','fusion'):
        (out/(name+'.yaml')).write_bytes((ROOT/'config'/(name+'_profile.yaml')).read_bytes())
    files=set(FILES)|CURRENT_SLAM_FILES|{str(p.relative_to(ROOT)) for p in HERE.glob('*.py')}
    (out/'runtime_source_hashes.json').write_text(json.dumps({p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest()
        for p in sorted(files) if (ROOT/p).is_file()},indent=2))
    return cfg


def group_running(pgid):
    """A launch parent can exit while its ROS children remain in its session."""
    for entry in Path('/proc').iterdir():
        if not entry.name.isdigit():
            continue
        try:
            fields = (entry/'stat').read_text().rsplit(')', 1)[1].split()
            if int(fields[2]) == pgid and fields[0] != 'Z':
                return True
        except (FileNotFoundError, ProcessLookupError, PermissionError):
            continue
    return False


def stop(proc):
    # Every child is launched with start_new_session=True. Clean that whole
    # process group even if its leader has already exited.
    for sig, grace in [(signal.SIGINT, 40.), (signal.SIGTERM, 15.), (signal.SIGKILL, 5.)]:
        proc.poll()
        if not group_running(proc.pid):
            return
        try:
            os.killpg(proc.pid, sig)
        except ProcessLookupError:
            return
        deadline = time.monotonic()+grace
        while time.monotonic() < deadline and group_running(proc.pid):
            proc.poll()
            time.sleep(.1)
    proc.poll()


@contextmanager
def completing_shutdown():
    """Repeated Ctrl+C must not interrupt cleanup or evidence persistence."""
    previous = {sig: signal.signal(sig, signal.SIG_IGN)
                for sig in (signal.SIGINT, signal.SIGTERM)}
    try:
        yield
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)


def warm_semantic_command(out):
    """Load neural models before departure, without starting VO, TF or EKF."""
    return [sys.executable, str(HERE/'wave_semantic.py'),
            '--ros-args', '-p', 'use_sim_time:=true',
            '-p', f'semantic_config:={out}/semantic.json',
            '-p', f'feature_config:={out}/slam.yaml',
            '-p', f'semantic_evidence:={out}/perception']


def slam_activation_pending(out, processes):
    # The controller writes this marker only at the GPS camera-on transition.
    # No pre-departure image or IMU sample may initialise the estimator.
    return 'slam' not in processes and (out/'ACTIVATE_SLAM.json').exists()


def report(out, reason):
    def read(name): return json.loads((out/name).read_text()) if (out/name).exists() else {}
    data = read('full_docking_summary.json'); evaluation = read('evaluation_summary.json')
    good = data.get('success', False)
    text = [LABEL, '', '**'+('DOCKING GOAL HELD' if good else 'INCOMPLETE / FAILED DOCKING ATTEMPT')+'**', '',
        f'- Termination: {data.get("termination_reason") or reason}; last phase: {data.get("phase")}.',
        f'- GPS trigger: {data.get("gps_trigger")}.',
        f'- Accumulated map: {data.get("accumulated_map")}.',
        f'- Selected berth: {data.get("selected_id")}; replanning: {data.get("replans")}.',
        f'- Pre-dock arrival: {data.get("predock_arrival")}.',
        f'- Entry geometry: {data.get("geometry_unavailable_reason")}; gate crossing: {data.get("gate_crossing")}.',
        f'- Final errors/speed: {data.get("final_metrics")}; HOLD: {data.get("final_hold_s",0)} s.',
        f'- Travel: {evaluation.get("travelled_m")} m; powered: {evaluation.get("powered_travelled_m")} m.',
        f'- MainPier contact messages: {evaluation.get("mainpier_contacts")}; other-body contacts are unverified.',
        '', 'GPS drives the initial leg. After handoff, the navigation pose comes from RTAB-Map Stereo/IMU through /localization/odometry. '
        'Stonefish truth is confined to a separate evaluator process, without pose/TF publishers. '
        'No complete site map is loaded by the planner. Unknown cells remain grey; free white; occupied black. '
        'With graph_reprojection enabled, historical measured endpoints and free rays are rebuilt from optimized RTAB-Map keyframe anchors; graph_map_rebuilt events record completed revisions. '
        'Depth Anything V2 is disabled; all metric depth comes from measured stereo. '
        'Mobile WaSR-T MaSTr1325 removes water/sky; a water mask does not certify free space. '
        'Target geometry is identified in the saved landmark evidence; post-pair mode uses individual detected post faces. '
        'The legacy MOCK_SLAM_OVERLAP phase name is inherited code; no MockSlamPoseProvider runs in this experiment. '
        'This is not a production or sim-to-real accuracy claim.',
        '', 'Exact command:', '```bash', (out/'command.txt').read_text().strip(), '```']
    (out/'REPORT.md').write_text('\n'.join(text)+'\n')
    wave_files = [str(p.relative_to(ROOT)) for p in sorted(HERE.glob('*.py'))]
    wave_files.append(str((HERE/'wave_config.json').relative_to(ROOT)))
    profile_name = read('docking.json').get('control_profile')
    if profile_name in ('recovery_step1', 'recovery_step2'):
        wave_files.append(str((HERE/(profile_name+'.json')).relative_to(ROOT)))
    wave_files.append(str((HERE/'README.md').relative_to(ROOT)))
    (out/'files.txt').write_text('\n'.join(wave_files+[str(out.relative_to(ROOT))+'/'])+'\n')


def main():
    p=argparse.ArgumentParser(); p.add_argument('--output',type=Path,required=True)
    p.add_argument('--prepare-only',action='store_true'); p.add_argument('--post-pair',action='store_true')
    profiles=p.add_mutually_exclusive_group()
    profiles.add_argument('--recovery-step1',action='store_true')
    profiles.add_argument('--recovery-step2',action='store_true')
    profiles.add_argument('--close-range-stereo',action='store_true',
        help='Opt-in sparse epipolar matcher; locked normal settings remain unchanged')
    args=p.parse_args(); out=args.output.resolve()
    if args.prepare_only: prepare(out, post_pair=True, recovery_step1=args.recovery_step1, recovery_step2=args.recovery_step2, close_range_stereo=args.close_range_stereo); return
    if (out/'ATTEMPT_STARTED.json').exists(): raise FileExistsError('Output already used; refusing another run')
    if not out.exists(): prepare(out, post_pair=True, recovery_step1=args.recovery_step1, recovery_step2=args.recovery_step2, close_range_stereo=args.close_range_stereo)
    cfg=json.loads((out/'docking.json').read_text())
    runtime=json.loads((out/'runtime.json').read_text())
    qualification = out/'offline_qualification.json'
    if not qualification.exists() or not json.loads(qualification.read_text()).get('passed'):
        raise RuntimeError('This variant must pass its recorded-map and model qualification first')
    if not (out/'offline_pass.json').exists() or not json.loads((out/'offline_pass.json').read_text()).get('passed'):
        raise RuntimeError('This variant must pass its focused tests first')
    environment={k:os.environ.get(k) for k in ['DISPLAY','XAUTHORITY','ROS_DOMAIN_ID','ROS_LOCALHOST_ONLY',
        'RMW_IMPLEMENTATION','OMP_NUM_THREADS','YOLO_CONFIG_DIR','MPLCONFIGDIR','PYTHONDONTWRITEBYTECODE']}
    (out/'command.txt').write_text('cd '+shlex.quote(str(ROOT))+' && source /opt/ros/jazzy/setup.bash && '
        'source '+shlex.quote(str(Path(os.environ.get('USV_WORKSPACE',str(ROOT.parents[1])))/'install/setup.bash'))+' && '+
        ' '.join(k+'='+shlex.quote(v) for k,v in environment.items() if v is not None)+' '+
        shlex.join([sys.executable,str(Path(__file__).resolve()),'--output',str(out)])+'\n')
    (out/'ATTEMPT_STARTED.json').write_text(json.dumps(dict(started=time.time(),environment=environment),indent=2))
    source=out/'tested_source'
    for file in sorted(set(FILES) | CURRENT_SLAM_FILES):
        src = BASELINE/file if file not in CURRENT_SLAM_FILES and (BASELINE/file).exists() else ROOT/file
        dest=source/file;dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes(src.read_bytes())
    for src in HERE.glob('*.py'):
        (source/src.name).write_bytes(src.read_bytes())
    (source/'wave_config.json').write_bytes((HERE/'wave_config.json').read_bytes())
    (source/'slam_processing.json').write_bytes((HERE/'slam_processing.json').read_bytes())
    profile_name = cfg.get('control_profile')
    if profile_name in ('recovery_step1', 'recovery_step2'):
        (source/(profile_name+'.json')).write_bytes((HERE/(profile_name+'.json')).read_bytes())
    procs={};logs=[];reason='PROCESS_FAILURE';start=time.monotonic();slam_started=None;audited=False
    def launch(name,argv):
        log=(out/(name+'.log')).open('x'); logs.append(log)
        (out/(name+'_argv.json')).write_text(json.dumps(argv,indent=2))
        procs[name]=subprocess.Popen(argv,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    def launch_slam():
        launch('slam',['ros2','launch','docking_sim','vessel_stereo_inertial_slam.launch.py',
            'start_simulation:=false','stereo_imu_fusion:=true','imu_stereo_filter:=true','semantic_depth:=true',
            'semantic_vo:=true',
            f'continue_with_last_map_correction:={str(cfg.get("continue_with_last_map_correction", False)).lower()}',
            f'localisation_script:={ROOT}/tools/vessel_slam_localisation.py',
            f'start_semantic_node:={str("semantic" not in procs).lower()}',
            f'semantic_script:={HERE}/wave_semantic.py',f'semantic_python:={sys.executable}',
            f'semantic_config:={out}/semantic.json',f'semantic_evidence:={out}/perception',
            f'slam_config:={out}/slam.yaml',f'fusion_config:={out}/fusion.yaml',
            f'database_path:={out}/rtabmap.db','run_test:=false'])
    def interrupt(*_):
        raise KeyboardInterrupt()
    signal.signal(signal.SIGTERM, interrupt)
    try:
        launch('controller',[sys.executable,str(HERE/'wave_docking.py'),'--output',str(out)])
        launch('evaluator',[sys.executable,str(HERE/'wave_docking.py'),'--evaluator','--output',str(out)])
        while not (out/'CONTROLLER_READY').exists():
            if procs['controller'].poll() is not None: raise RuntimeError('Controller failed before simulation')
            if time.monotonic()-start>90: raise RuntimeError('Model warm-up did not complete')
            time.sleep(.2)
        launch('drive',[sys.executable,str(HERE/'drive_node.py'),'--output',str(out)])
        drive_start=time.monotonic()
        while not (out/'DRIVE_READY.json').exists():
            if procs['drive'].poll() is not None:raise RuntimeError('Independent drive failed')
            if time.monotonic()-drive_start>40:raise RuntimeError('Independent drive did not initialise')
            time.sleep(.2)
        if cfg.get('warm_before_departure'):
            launch('semantic', warm_semantic_command(out));warm_started=time.monotonic()
            while not (out/'SEMANTIC_READY.json').exists():
                if procs['semantic'].poll() is not None:raise RuntimeError('Semantic warm-up process exited')
                if time.monotonic()-warm_started>180:raise RuntimeError('Semantic warm-up did not complete')
                time.sleep(.2)
        launch('simulation',['ros2','launch','docking_sim','vessel_site.launch.py',f'runtime_config:={out}/runtime.json',
            'camera_profile:=slam_accuracy','camera_mode:=stereo','inspection_cameras:=false','contact_monitor:=true',
            f'ocean_state:={float(runtime.get("ocean_state",0.))}','rain:=0','fog:=0','snow:=0','sea_spray:=0','control_source:=manual','use_sim_time:=true',
            f'realtime_factor:={cfg.get("realtime_factor",.15)}','graphics_quality:=minimal','presentation_gui:=true','window_width:=1100','window_height:=700',
            'start_stereo_adapter:=false','start_weather_node:=false','spawn_x:=8','spawn_y:=17.5','spawn_heading_deg:=270'])
        launch('record',['ros2','bag','record','-o',str(out/'bag'),'/clock','/tf','/tf_static','/sensors/gps','/sensors/imu',
            '/localization/odometry','/selene/slam/odom_info','/selene/slam/semantic_diagnostics',
            '/selene/slam/odom','/selene/slam/mapData','/selene/slam/mapGraph',
            '/thruster_setpoints','/selene/manual/thruster_setpoints','/selene/control/status',
            '/servo_states','/servo_setpoints','/selene/manual/servo_setpoints','/selene/free_motion/intent','/selene/free_motion/telemetry',
            '/thruster_states','/sensors/odometry',
            '/selene/navigation/observed_map','/selene/navigation/path','/selene/navigation/landmarks'])
        while cfg['maximum_runtime_wall_s']<=0 or time.monotonic()-start<cfg['maximum_runtime_wall_s']:
            if procs['controller'].poll() is not None:
                reason='CONTROLLER_FINISHED' if procs['controller'].returncode==0 else 'CONTROLLER_PROCESS_FAILURE';break
            if procs['drive'].poll() is not None:reason='INDEPENDENT_DRIVE_PROCESS_EXIT';break
            if procs['simulation'].poll() is not None: reason='STONEFISH_PROCESS_EXIT';break
            if 'slam' in procs and procs['slam'].poll() is not None: reason='SLAM_PROCESS_EXIT';break
            if 'semantic' in procs and procs['semantic'].poll() is not None: reason='SLAM_PROCESS_EXIT';break
            if slam_activation_pending(out, procs):
                launch_slam()
                slam_started=time.monotonic()
            if slam_started and not audited and time.monotonic()-slam_started>30:
                audited=True
                with (out/'ros_graph_audit.txt').open('x') as log:
                    for command in [['node','list','--no-daemon'],*[
                        ['topic','info',t,'--verbose'] for t in ['/sensors/odometry','/localization/odometry','/tf',
                            '/selene/slam/navigation_rgbd','/selene/sensors/stereo_native/left/image_color']]]:
                        log.write(shlex.join(['ros2',*command])+'\n');log.flush()
                        subprocess.run(['ros2',*command],stdout=log,stderr=subprocess.STDOUT,timeout=15)
            time.sleep(.3)
        else: reason='WALL_EXPERIMENT_DURATION_COMPLETE'
    except KeyboardInterrupt: reason='MANUAL_INTERRUPTION'
    except Exception as exc:
        reason='PROCESS_FAILURE: '+repr(exc)
        (out/'process_failure.json').write_text(json.dumps(dict(reason=reason),indent=2))
    finally:
        with completing_shutdown():
            print('Stopping demo processes and saving evidence; please wait for cleanup.', flush=True)
            for name in ['controller','drive','evaluator','record','slam','semantic','simulation']:
                if name in procs: stop(procs[name])
            for log in logs:log.close()
            (out/'exit_codes.json').write_text(json.dumps(dict(reason=reason,wall_s=time.monotonic()-start,
                processes={k:p.returncode for k,p in procs.items()}),indent=2))
            subprocess.run(['git','status','--short'],cwd=ROOT,stdout=(out/'git_status_after.txt').open('w'))
            report(out,reason)
            if (out/'maps/accumulated_final.npz').exists():
                subprocess.run([sys.executable,str(HERE.parent/'wave_docking/export_clean_maps.py'),'--output',str(out)],check=True)
    print(reason,flush=True)


if __name__=='__main__':main()
