"""Custom docking site plus Selene, bow stereo cameras, and one command source."""
import importlib.util
import json
import math
import os
import tempfile
from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction, TimerAction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


OPTIONS = {
    "inspection_cameras": "inspection_cameras",
    "sim_rate": "physics_rate_hz",
    "render_rate": "render_rate_hz",
    "camera_profile": "onboard_camera_profile",
    "ocean_state": "ocean_state",
    "wave_amplitude_scale": "wave_amplitude_scale",
    "graphics_quality": "graphics_quality",
    "window_width": "window_width",
    "window_height": "window_height",
    "sensor_reliability": "sensor_reliability",
}
WEATHER_EFFECTS = ("rain", "fog", "sea_spray", "snow")


def _unit_interval(context, name):
    value = float(LaunchConfiguration(name).perform(context))
    if not math.isfinite(value) or not 0.0 <= value <= 1.0:
        raise ValueError(f"{name} must be finite and in [0.0, 1.0]")
    return value


def start(context):
    share = Path(get_package_share_directory("docking_sim"))
    get = lambda name: LaunchConfiguration(name).perform(context)
    runtime = json.loads(Path(get("runtime_config")).read_text())
    weather = {name: _unit_interval(context, name) for name in WEATHER_EFFECTS}
    runtime["camera_mode"] = get("camera_mode")

    for argument, key in OPTIONS.items():
        if get(argument):
            previous = runtime[key]
            runtime[key] = (
                get(argument).lower() == "true"
                if isinstance(previous, bool)
                else type(previous)(get(argument))
            )

    runtime.setdefault("stereo", {})
    for argument, key in (
        ("stereo_baseline", "baseline_m"),
        ("stereo_x", "x_m"),
        ("stereo_y_center", "y_center_m"),
        ("stereo_z", "z_m"),
    ):
        if get(argument):
            runtime["stereo"][key] = float(get(argument))

    for key in ("physics_rate_hz", "render_rate_hz", "wave_amplitude_scale"):
        if not math.isfinite(runtime[key]) or runtime[key] <= 0:
            raise ValueError(f"Invalid {key}")
    if runtime["wave_amplitude_scale"] > 4:
        raise ValueError("wave_amplitude_scale must be in (0, 4]")
    if runtime["graphics_quality"] not in ("minimal", "low", "medium", "high"):
        raise ValueError("Unknown graphics_quality")

    if any(get(key) for key in ("camera_width", "camera_height", "camera_rate")):
        settings = runtime["camera_profiles"][runtime["onboard_camera_profile"]].copy()
        for argument, key, cast in (
            ("camera_width", "width", int),
            ("camera_height", "height", int),
            ("camera_rate", "rate_hz", float),
        ):
            if get(argument):
                settings[key] = cast(get(argument))
        runtime["camera_profiles"]["custom"] = settings
        runtime["onboard_camera_profile"] = "custom"

    spec = importlib.util.spec_from_file_location("vessel_builder", share / "tools/build_vessel_site.py")
    builder = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(builder)
    site = json.loads(Path(get("config")).read_text())
    spawn = json.loads((share / "config/vessel_spawn.json").read_text())
    for key in ("x", "y", "z", "heading_deg"):
        if get("spawn_" + key):
            spawn[key] = float(get("spawn_" + key))

    tree, report = builder.generate(share, site, spawn, runtime["inspection_cameras"],
                                    get("contact_monitor").lower() == "true", runtime)
    with tempfile.NamedTemporaryFile(prefix="custom_site_", suffix=".scn", delete=False) as file:
        tree.write(file, encoding="utf-8", xml_declaration=True)
        scenario = file.name

    library = Path(get("stonefish_library_dir") or share.parents[3] / runtime["engine_library_dir"])
    if not (library / "libStonefish.so").is_file():
        raise RuntimeError(f"Missing {library}/libStonefish.so; build the isolated engine using INTEGRATION.md")

    source = get("control_source")
    if source not in ("manual", "sitl"):
        raise ValueError("control_source must be manual or sitl")
    print(f"Selene scenario: {scenario}; engine: {library}; {report}; visual weather: {weather}")
    sim_time = get("use_sim_time").lower() == "true"
    dataset_mode = get("dataset_mode").lower() == "true"
    if dataset_mode and (source != "manual" or not sim_time):
        raise ValueError("Dataset mode requires the custom site, manual source and simulation time")

    guard = Node(
        package="docking_sim", executable="vessel_command_guard.py",
        parameters=[{"source": source, "use_sim_time": sim_time}], output="screen"
    )
    stereo_adapter = Node(
        package="docking_sim", executable="stereo_adapter.py", output="screen",
        parameters=[{
            "baseline": float(runtime["stereo"].get("baseline_m", 0.12)),
            "pair_tolerance_s": float(get("stereo_pair_tolerance")),
            "input_prefix": "/selene/sensors/stereo_native",
            "output_prefix": "/selene/sensors/stereo",
            "use_sim_time": sim_time,
        }],
    )
    weather_node = Node(
        package="docking_sim", executable="site_weather_node.py", output="screen",
        parameters=[{
            **weather,
            "input_prefix": "/selene/sensors/stereo_native",
            "output_prefix": "/selene/sensors/stereo_weather",
            "queue_size": 3,
            "pair_tolerance_s": float(get("weather_pair_tolerance")),
            "use_sim_time": sim_time,
        }],
    )
    simulator = Node(
        package="docking_sim" if sim_time or dataset_mode else "stonefish_ros2",
        executable=("vessel_dataset_simulator" if dataset_mode else
                    "vessel_slam_simulator" if sim_time else "stonefish_simulator"),
        output="screen",
        parameters=[{
            "use_sim_time": sim_time,
            "sensor_simulation_timestamps": True,
            "render_rate_hz": float(runtime["render_rate_hz"]),
            "realtime_factor": float(get("realtime_factor")),
            "presentation_gui": get("presentation_gui").lower() == "true",
            "presentation_centre": [float(v) for v in runtime.get("presentation_centre", [2., 8.8, -.5])],
            "youssef_keyboard_control": source == "manual",
        }],
        additional_env={
            "LD_LIBRARY_PATH": str(library) + ":" + os.environ.get("LD_LIBRARY_PATH", ""),
            "SF_WAVE_ASYNC": "1",
            "SF_WAVE_ALL_COMPONENTS": "1",
            "SF_WAVE_ONE_SHOT": "0",
            "SF_WAVE_AMPLITUDE_SCALE": str(runtime["wave_amplitude_scale"]),
        },
        arguments=[
            str(share / "data"), scenario, str(runtime["physics_rate_hz"]),
            str(runtime["window_width"]), str(runtime["window_height"]),
            runtime["graphics_quality"],
        ],
    )

    actions = [] if dataset_mode else [guard]
    if runtime["camera_mode"] == "stereo" and get("start_stereo_adapter").lower() == "true":
        actions.append(stereo_adapter)
    if get("start_weather_node").lower() == "true" and (runtime["camera_mode"] == "stereo" or any(weather.values())):
        actions.append(weather_node)
    actions.append(TimerAction(period=1.0, actions=[simulator]))
    if source == "sitl":
        actions.append(Node(
            package="sitl_interface", executable="sitl_interface", output="screen",
            parameters=[{"sensor_reliability": runtime["sensor_reliability"], "use_sim_time": sim_time}],
            remappings=[
                ("/thruster_setpoints", "/selene/sitl/thruster_setpoints"),
                ("/servo_setpoints", "/selene/sitl/servo_setpoints"),
            ],
        ))
    return actions


def generate_launch_description():
    share = Path(get_package_share_directory("docking_sim"))
    arguments = [
        DeclareLaunchArgument("config", default_value=str(share / "config/site_environment.json")),
        DeclareLaunchArgument("runtime_config", default_value=str(share / "config/vessel_runtime.json")),
        DeclareLaunchArgument("control_source", default_value="manual"),
        DeclareLaunchArgument("dataset_mode", default_value="false",
                              description="Opt-in paused stereo collection frontend; no controls"),
        DeclareLaunchArgument("use_sim_time", default_value="false",
                              description="Use the opt-in physics-clock SLAM frontend (minimal graphics)"),
        DeclareLaunchArgument("start_stereo_adapter", default_value="true"),
        DeclareLaunchArgument("realtime_factor", default_value="1.0"),
        DeclareLaunchArgument("presentation_gui", default_value="false",
                              description="Interactive Stonefish GUI and live approach overlay; stereo timing unchanged"),
        DeclareLaunchArgument("start_weather_node", default_value="true"),
        DeclareLaunchArgument(
            "camera_mode", default_value="stereo", choices=["stereo", "left_only"],
            description="Native stereo pair or only its left camera (no stereo adapter)",
        ),
        DeclareLaunchArgument("contact_monitor", default_value="false"),
        DeclareLaunchArgument("stereo_pair_tolerance", default_value="0.025"),
        DeclareLaunchArgument(
            "weather_pair_tolerance", default_value="0.100",
            description="Maximum native left/right timestamp separation for weather processing",
        ),
        DeclareLaunchArgument("rain", default_value="0.0", description="Visual rain intensity [0,1]"),
        DeclareLaunchArgument("fog", default_value="0.0", description="Image-space fog intensity [0,1]"),
        DeclareLaunchArgument("sea_spray", default_value="0.0", description="Lens/mist spray intensity [0,1]"),
        DeclareLaunchArgument("snow", default_value="0.0", description="Visual above-water snow intensity [0,1]"),
    ]
    arguments += [DeclareLaunchArgument(name, default_value="") for name in OPTIONS]
    arguments += [DeclareLaunchArgument(name, default_value="") for name in (
        "stonefish_library_dir", "camera_width", "camera_height", "camera_rate",
        "stereo_baseline", "stereo_x", "stereo_y_center", "stereo_z",
        "spawn_x", "spawn_y", "spawn_z", "spawn_heading_deg",
    )]
    return LaunchDescription(arguments + [OpaqueFunction(function=start)])
