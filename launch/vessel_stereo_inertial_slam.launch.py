"""Custom Selene site with stereo/IMU RTAB-Map; calm water by default."""

import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import xml.etree.ElementTree as ET

from ament_index_python.packages import get_package_prefix, get_package_share_directory
from launch import LaunchDescription
from launch.actions import (
    DeclareLaunchArgument,
    EmitEvent,
    ExecuteProcess,
    IncludeLaunchDescription,
    OpaqueFunction,
    RegisterEventHandler,
    TimerAction,
)
from launch.conditions import IfCondition
from launch.event_handlers import OnProcessExit
from launch.events import Shutdown
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def start(context):
    share = Path(get_package_share_directory('docking_sim'))

    def get(name):
        return LaunchConfiguration(name).perform(context)

    runtime_path = Path(get('runtime_config'))
    runtime = json.loads(runtime_path.read_text())
    camera_profile = get('camera_profile')
    if camera_profile not in runtime['camera_profiles']:
        raise ValueError(f'Unknown stereo camera profile: {camera_profile}')
    if float(runtime['stereo']['baseline_m']) != 0.12:
        raise ValueError('Selene stereo baseline must remain 0.12 m')
    spec = importlib.util.spec_from_file_location(
        'selene_builder', share / 'tools/build_vessel_site.py'
    )
    builder = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(builder)
    stereo = runtime['stereo']
    imu = ET.parse(share / 'data/vehicle_assets/drones/selene.scn').find(
        "robot/sensor[@type='imu']/origin"
    )
    common = {'use_sim_time': True}
    params = get('slam_config')
    fusion = get('stereo_imu_fusion').lower() == 'true'
    imu_stereo = get('imu_stereo_filter').lower() == 'true'
    semantic = get('semantic_depth').lower() == 'true'
    semantic_vo = get('semantic_vo').lower() == 'true'
    if semantic_vo and not semantic:
        raise ValueError('semantic_vo requires the existing semantic_depth processor')
    if semantic and not imu_stereo:
        raise ValueError('Semantic depth requires imu_stereo_filter and Stereo/IMU fusion')
    if imu_stereo and not fusion:
        raise ValueError('IMU stereo filtering requires the Stereo/IMU fusion profile')
    if imu_stereo:
        import yaml
        wave_params = yaml.safe_load(Path(params).read_text())
        inertial_params = yaml.safe_load(Path(get('fusion_config')).read_text())
        vo_params = wave_params['/selene/slam/stereo_odometry']['ros__parameters']
        ekf_params = inertial_params['/selene/slam/imu_fusion']['ros__parameters']
        if (vo_params.get('guess_frame_id', '') or not ekf_params.get('imu0_relative', False)
                or ekf_params.get('odom0') != '/selene/slam/visual_odom_local'):
            raise ValueError('IMU mask mode retains the established VO/IMU frame convention: '
                             'guess_frame_id empty, imu0_relative=true and aligned visual_odom_local input')
    filtered_input = [('rgbd_image', '/selene/slam/imu_stereo')] if imu_stereo else []
    vo_input = [('rgbd_image', '/selene/slam/semantic_stereo')] if semantic_vo else filtered_input
    prefix = '/selene/slam/stereo'
    # A fresh directory per invocation preserves earlier maps; no delete_db flag.
    database = get('database_path') or str(
        Path(tempfile.mkdtemp(prefix='selene_slam_')) / 'rtabmap.db'
    )
    Path(database).expanduser().parent.mkdir(parents=True, exist_ok=True)
    site = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(str(share / 'launch/vessel_site.launch.py')),
        launch_arguments={
            'runtime_config': str(runtime_path),
            'camera_profile': camera_profile,
            'camera_mode': 'stereo',
            'inspection_cameras': 'false',
            'ocean_state': get('ocean_state'),
            'rain': '0',
            'fog': '0',
            'sea_spray': '0',
            'snow': '0',
            'control_source': 'manual',
            'use_sim_time': 'true',
            'realtime_factor': get('realtime_factor'),
            'graphics_quality': 'minimal',
            'presentation_gui': get('presentation_gui'),
            'window_width': get('window_width'),
            'window_height': get('window_height'),
            'start_stereo_adapter': 'false',
            'start_weather_node': 'false',
            'spawn_x': get('spawn_x'),
            'spawn_y': get('spawn_y'),
            'spawn_heading_deg': get('spawn_heading_deg'),
        }.items(),
    )
    sensors = Node(
        package='docking_sim',
        executable='vessel_slam_frames.py',
        output='screen',
        parameters=[
            common,
            {
                'baseline': float(stereo['baseline_m']),
                'camera_xyz': [float(stereo[k]) for k in ('x_m', 'y_center_m', 'z_m')],
                'camera_rpy': [float(v) for v in builder.CAMERA_RPY.split()],
                'imu_xyz': [float(v) for v in imu.get('xyz').split()],
                'imu_rpy': [float(v) for v in imu.get('rpy').split()],
            },
        ],
    )
    adapter = Node(
        package='docking_sim',
        executable='stereo_adapter.py',
        output='screen',
        parameters=[
            common,
            {
                'baseline': float(stereo['baseline_m']),
                'input_prefix': '/selene/sensors/stereo_native',
                'output_prefix': prefix,
                'output_image': 'image_rect',
                'validate_rectification': True,
                'pair_tolerance_s': 0.001,
                'exact_sync': True,
                'reliable_input': True,
            },
        ],
    )
    images = [
        (f'{side}/{name}', f'{prefix}/{side}/{name}')
        for side in ('left', 'right')
        for name in ('image_rect', 'camera_info')
    ]
    sync = Node(
        package='rtabmap_sync',
        executable='stereo_sync',
        name='stereo_sync',
        namespace='/selene/slam',
        parameters=[params],
        remappings=images,
        output='screen',
    )
    vo_env = {'OMP_NUM_THREADS': '2'}
    if get('vo_receive_probe'):
        probe = Path(get('vo_receive_probe')).resolve(strict=True)
        vo_env['LD_PRELOAD'] = str(probe)
    odom = Node(
        package='rtabmap_odom',
        executable='stereo_odometry',
        name='stereo_odometry',
        namespace='/selene/slam',
        parameters=[params, {'publish_tf': False}] if fusion else [params],
        additional_env=vo_env,
        remappings=[('imu', '/selene/slam/imu')] +
                   ([('odom', '/selene/slam/visual_odom')] if fusion else []) + vo_input,
        output='screen',
    )
    slam = Node(
        package='rtabmap_slam',
        executable='rtabmap',
        name='rtabmap',
        namespace='/selene/slam',
        parameters=[params, {'database_path': database}] +
                   ([{'subscribe_odom_info': False, 'approx_sync': True}] if fusion else []),
        additional_env={'OMP_NUM_THREADS': '2'},
        remappings=[('imu', '/selene/slam/imu')] + ([('map', '/map')] if fusion else []) +
                   ([('rgbd_image', '/selene/slam/semantic_rgbd')] if semantic else filtered_input),
        output='screen',
    )
    viz = Node(
        package='rtabmap_viz',
        executable='rtabmap_viz',
        namespace='/selene/slam',
        parameters=[
            common,
            {'frame_id': 'selene/base_link', 'subscribe_rgbd': True, 'subscribe_depth': False},
        ],
        condition=IfCondition(LaunchConfiguration('visualization')),
        output='screen',
    )
    print(f'Selene SLAM database: {database}')
    actions = ([site] if get('start_simulation').lower() == 'true' else []) + [sensors, adapter, sync, odom, slam, viz]
    required_processes = [sensors, adapter, sync, odom, slam]
    if imu_stereo:
        processor_cmd = [sys.executable, get('imu_stereo_script'), '--ros-args', '-p', 'use_sim_time:=true']
        if semantic_vo:
            processor_cmd += ['-p', 'publish_horizon_stereo:=false']
        processor = ExecuteProcess(cmd=processor_cmd, output='screen')
        actions.append(processor)
        required_processes.append(processor)
        if semantic and get('start_semantic_node').lower() == 'true':
            dense = ExecuteProcess(cmd=[get('semantic_python'), get('semantic_script'),
                '--ros-args', '-p', 'use_sim_time:=true', '-p', 'semantic_config:='+get('semantic_config'),
                '-p', 'semantic_evidence:='+get('semantic_evidence'),
                '-p', 'feature_config:='+(params if semantic_vo else '')], output='screen')
            actions.append(dense)
            required_processes.append(dense)
    if fusion:
        actions += [
            Node(package='robot_localization', executable='ekf_node',
                 namespace='/selene/slam', name='imu_fusion', output='screen',
                 parameters=[get('fusion_config')],
                 remappings=[('odometry/filtered', '/selene/slam/odom')]),
            ExecuteProcess(cmd=[sys.executable, get('localisation_script'),
                                '--ros-args', '-p', 'use_sim_time:=true', '-p',
                                'continue_with_last_map_correction:='+get('continue_with_last_map_correction')], output='screen'),
        ]
    # An estimator failure must stop an unattended motion test too.
    for required in required_processes:
        actions.append(
            RegisterEventHandler(
                OnProcessExit(
                    target_action=required,
                    on_exit=[EmitEvent(event=Shutdown(reason='Required SLAM process exited'))],
                )
            )
        )
    record_path = get('record_path')
    if record_path:
        actions.append(
            ExecuteProcess(
                cmd=[
                    str(
                        Path(get_package_prefix('docking_sim'))
                        / 'lib/docking_sim/record_selene_slam.sh'
                    ),
                    record_path,
                ],
                output='screen',
                sigterm_timeout='20',
            )
        )
    if get('run_test').lower() == 'true':
        motion = Node(
            package='docking_sim',
            executable='selene_slam_motion.py',
            output='screen',
            parameters=[common],
            arguments=['--phase-file', get('motion_profile')] if get('motion_profile') else [],
        )
        actions += [
            RegisterEventHandler(
                OnProcessExit(
                    target_action=motion,
                    on_exit=[EmitEvent(event=Shutdown(reason='Bounded test finished'))],
                )
            ),
            TimerAction(period=12.0, actions=[motion]),
        ]
    return actions


def generate_launch_description():
    share = Path(get_package_share_directory('docking_sim'))
    return LaunchDescription(
        [
            DeclareLaunchArgument(
                'runtime_config', default_value=str(share / 'config/vessel_runtime.json')
            ),
            DeclareLaunchArgument('spawn_x', default_value='8'),
            DeclareLaunchArgument('start_simulation', default_value='true'),
            DeclareLaunchArgument('spawn_y', default_value='8'),
            DeclareLaunchArgument('spawn_heading_deg', default_value='180'),
            DeclareLaunchArgument('camera_profile', default_value='benchmark'),
            DeclareLaunchArgument('realtime_factor', default_value='1.0'),
            DeclareLaunchArgument('ocean_state', default_value='0',
                                  description='Native wave strength [0,2], not metres'),
            DeclareLaunchArgument('motion_profile', default_value=''),
            DeclareLaunchArgument('visualization', default_value='false'),
            DeclareLaunchArgument('presentation_gui', default_value='false'),
            DeclareLaunchArgument('window_width', default_value=''),
            DeclareLaunchArgument('window_height', default_value=''),
            DeclareLaunchArgument('semantic_depth', default_value='false'),
            DeclareLaunchArgument('semantic_vo', default_value='false',
                                  description='Native semantic keypoint selection on original stereo, replacing the horizon mask'),
            DeclareLaunchArgument('vo_receive_probe', default_value='',
                                  description='Optional measurement-only rmw take probe shared library'),
            DeclareLaunchArgument('start_semantic_node', default_value='true',
                                  description='False when the runner already warmed the semantic node'),
            DeclareLaunchArgument('semantic_python', default_value='/tmp/selene_semantic_slam/venv/bin/python'),
            DeclareLaunchArgument('semantic_script', default_value=str(share / 'tools/vessel_slam_semantic.py')),
            DeclareLaunchArgument('semantic_config', default_value=str(share / 'config/vessel_semantic_depth.json')),
            DeclareLaunchArgument('semantic_evidence', default_value=''),
            DeclareLaunchArgument('stereo_imu_fusion', default_value='false'),
            DeclareLaunchArgument('imu_stereo_filter', default_value='false'),
            DeclareLaunchArgument('imu_stereo_script', default_value=str(share / 'tools/vessel_slam_imu_stereo.py')),
            DeclareLaunchArgument('fusion_config', default_value=str(share / 'config/vessel_stereo_imu_fusion.yaml')),
            DeclareLaunchArgument('localisation_script', default_value=str(share / 'tools/vessel_slam_localisation.py')),
            DeclareLaunchArgument('continue_with_last_map_correction', default_value='false'),
            DeclareLaunchArgument('database_path', default_value=''),
            DeclareLaunchArgument(
                'slam_config', default_value=str(share / 'config/vessel_stereo_slam.yaml')
            ),
            DeclareLaunchArgument('record_path', default_value=''),
            DeclareLaunchArgument(
                'run_test',
                default_value='false',
                description='Run the bounded manual trajectory and stop the launch',
            ),
            OpaqueFunction(function=start),
        ]
    )
