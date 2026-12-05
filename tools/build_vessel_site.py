#!/usr/bin/env python3
"""Compose the docking site with Selene and a configurable bow stereo pair."""
import argparse
import copy
import importlib.util
import json
import math
from pathlib import Path
import xml.etree.ElementTree as ET


CAMERA_RPY = "1.57079632679 0 1.57079632679"


def _positive_finite(value, name):
    value = float(value)
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be positive and finite")
    return value


def _add_stereo_pair(robot, runtime):
    """Replace upstream RGB+depth sensors with stereo or its unchanged left camera."""
    camera_mode = runtime.get("camera_mode", "stereo")
    if camera_mode not in ("stereo", "left_only"):
        raise ValueError("camera_mode must be stereo or left_only")
    profile_name = runtime.get("onboard_camera_profile", "original")
    profiles = runtime.get("camera_profiles", {})
    settings = profiles.get(profile_name)
    if settings is None:
        if profile_name != "original":
            raise ValueError(f"Unknown camera profile: {profile_name}")
        settings = {"width": 1280, "height": 720, "rate_hz": 60}

    width = int(settings["width"])
    height = int(settings["height"])
    rate = _positive_finite(settings["rate_hz"], "camera rate")
    if width != settings["width"] or height != settings["height"] or min(width, height) <= 0:
        raise ValueError("Camera dimensions must be positive integers")

    stereo = runtime.get("stereo", {})
    baseline = _positive_finite(stereo.get("baseline_m", 0.12), "stereo baseline")
    x = float(stereo.get("x_m", 0.596))
    y_center = float(stereo.get("y_center_m", 0.0))
    z = float(stereo.get("z_m", -0.23))
    for value, name in ((x, "stereo x"), (y_center, "stereo y"), (z, "stereo z")):
        if not math.isfinite(value):
            raise ValueError(f"{name} must be finite")

    old_color = robot.find("sensor[@type='camera']")
    if old_color is None:
        raise ValueError("The upstream Selene RGB camera was not found")
    specs = copy.deepcopy(old_color.find("specs"))
    specs.set("resolution_x", str(width))
    specs.set("resolution_y", str(height))

    # Remove upstream Ccam and Dcam. They are RGB+depth, not stereo.
    for sensor in list(robot.findall("sensor")):
        if sensor.get("type") in ("camera", "depthcamera"):
            robot.remove(sensor)

    for side, y in (("left", y_center - baseline / 2.0),
                    ("right", y_center + baseline / 2.0)):
        if camera_mode == "left_only" and side == "right":
            continue
        camera = ET.Element(
            "sensor", name=f"Stereo{side.capitalize()}",
            type="camera", rate=str(rate)
        )
        camera.append(copy.deepcopy(specs))
        ET.SubElement(camera, "origin", xyz=f"{x} {y} {z}", rpy=CAMERA_RPY)
        ET.SubElement(camera, "link", name="Base")
        ET.SubElement(
            camera, "ros_publisher",
            topic=f"/selene/sensors/stereo_native/{side}"
        )
        if runtime.get("stereo_start_disabled", False):
            ET.SubElement(camera, "ros_service",
                          set_enabled=f"/selene/sensors/stereo_native/{side}/set_enabled")
        robot.append(camera)

    # Move the visible ZED body from its old location to the bow crossbar.
    # The mesh has baked-in coordinates, so this offset aligns its centre with x=0.596, z=-0.23.
    zed = robot.find("base_link/external_part[@name='zed_camera']/compound_transform")
    if zed is not None:
        zed.set("xyz", "0.0 0 0.1")

    # Remove the old short camera pedestal. The central aluminium rail is part
    # of Aluminium.obj and must be edited separately if it is also to disappear.
    base = robot.find("base_link")
    old_column = base.find("external_part[@name='camera_column']") if base is not None else None
    if old_column is not None:
        base.remove(old_column)

    return {"baseline_m": baseline, "x_m": x, "y_center_m": y_center, "z_m": z}


def generate(share, site, spawn, inspection=False, contacts=False, runtime=None):
    spec = importlib.util.spec_from_file_location(
        "site_builder", share / "tools/build_site_environment.py"
    )
    builder = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(builder)
    tree, report = builder.generate(site, inspection)
    root = tree.getroot()
    runtime = runtime or {}

    # Stonefish's mean sea surface is z=0. Represent an optional tidal rise by
    # changing the fixed site's vertical datum, not the boat/camera mounting or
    # the wave amplitude. NED z grows downward. Normal scenes remain unchanged.
    rise = float(runtime.get("mean_water_level_rise_m", 0.0))
    if not math.isfinite(rise):
        raise ValueError("mean_water_level_rise_m must be finite")
    if rise:
        for transform in root.findall("static/world_transform"):
            xyz = list(map(float, transform.get("xyz").split()))
            xyz[2] += rise
            transform.set("xyz", " ".join(f"{v:.9f}" for v in xyz))
    report["water_datum"] = dict(mean_water_level_rise_m=rise,
        fixed_site_ned_z_shift_m=rise,
        mean_water_to_deck_top_m=site["deck_height"]-rise,
        mean_water_to_deck_underside_m=site["deck_height"]-site["pier_thickness"]-rise)

    state = float(runtime.get("ocean_state", 0))
    if not math.isfinite(state) or not 0 <= state <= 2:
        raise ValueError("ocean_state must be finite and in [0, 2]")
    root.find("environment/ocean/waves").set("height", str(state))
    # Optional fixed daylight for repeatable camera experiments. Solar angles
    # are independent of the host clock and do not change site geometry.
    sun = root.find("environment/atmosphere/sun")
    for key, attribute, lower, upper in (
        ("sun_azimuth_deg", "azimuth", 0, 360),
        ("sun_elevation_deg", "elevation", -90, 90),
    ):
        if key in runtime:
            value = float(runtime[key])
            if not math.isfinite(value) or not lower <= value <= upper:
                raise ValueError(f"{key} must be finite and in [{lower}, {upper}]")
            sun.set(attribute, str(value))
    report["sun_angles_deg"] = {key: float(sun.get(key)) for key in ("azimuth", "elevation")}

    vendor = share / "data/vehicle_assets"
    for group, filename in (("materials", "materials.scn"), ("looks", "looks.scn")):
        upstream = ET.parse(vendor / "materials" / filename).getroot().find(group)
        for element in upstream:
            if element.tag == "friction_table":
                for friction in element:
                    friction.set("material2", friction.get("material1"))
            for attr in ("texture", "normal_map"):
                if attr in element.attrib:
                    element.set(attr, "vehicle_assets/" + element.get(attr).removeprefix("../"))
            root.find(group).append(element)

    robot = ET.parse(vendor / "drones/selene.scn").getroot().find("robot")
    for mesh in robot.iter("mesh"):
        mesh.set("filename", "vehicle_assets/" + mesh.get("filename").removeprefix("../"))

    stereo_report = _add_stereo_pair(robot, runtime)

    ros_sub = robot.find("ros_subscriber")
    if ros_sub is not None:
        ros_sub.set("initial_thruster_setpoint", "1500.0")

    for key in ("x", "y", "z", "heading_deg"):
        if not math.isfinite(spawn[key]):
            raise ValueError(f"Non-finite spawn {key}")

    yaw = math.radians(site["heading_deg"])
    x = spawn["x"] * math.cos(yaw) - spawn["y"] * math.sin(yaw)
    y = spawn["x"] * math.sin(yaw) + spawn["y"] * math.cos(yaw)
    heading = yaw + math.radians(spawn["heading_deg"])
    robot.find("world_transform").set("xyz", f'{x} {y} {spawn["z"]}')
    robot.find("world_transform").set("rpy", f"0 0 {heading}")
    root.append(robot)

    if contacts:
        contact = ET.SubElement(root, "contact", name="SeleneMainPierContact")
        ET.SubElement(contact, "first_body", name="selene/Base")
        ET.SubElement(contact, "second_body", name="MainPier")
        ET.SubElement(contact, "history", points="1")
        ET.SubElement(contact, "ros_publisher", topic="/selene/inspection/pier_contact")

    if inspection:
        camera = ET.SubElement(root, "sensor", name="selene_closeup", type="camera", rate="2")
        ET.SubElement(camera, "specs", resolution_x="1000", resolution_y="800", horizontal_fov="60")
        dx, dy = 3.0, 4.0
        cx = x + dx * math.cos(yaw) - dy * math.sin(yaw)
        cy = y + dx * math.sin(yaw) + dy * math.cos(yaw)
        ET.SubElement(
            camera, "world_transform", xyz=f"{cx} {cy} -2.5",
            rpy=f"{math.atan2(5, 2.5)} 0 {yaw + math.atan2(-3, 4)}"
        )
        ET.SubElement(camera, "ros_publisher", topic="/selene/inspection/closeup")

    report["selene_spawn_ned"] = [x, y, spawn["z"], heading]
    report["stereo"] = stereo_report
    report["runtime"] = runtime
    root.append(ET.Comment(
        "Launch supplies SF_WAVE_AMPLITUDE_SCALE="
        + str(runtime.get("wave_amplitude_scale", 1.0))
        + "; bow stereo profile " + runtime.get("onboard_camera_profile", "original")
    ))
    ET.indent(root)
    return tree, report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--share", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--runtime-config", type=Path)
    args = parser.parse_args()
    runtime_path = args.runtime_config or args.share / "config/vessel_runtime.json"
    tree, report = generate(
        args.share,
        json.loads((args.share / "config/site_environment.json").read_text()),
        json.loads((args.share / "config/vessel_spawn.json").read_text()),
        runtime=json.loads(runtime_path.read_text()),
    )
    tree.write(args.output, encoding="utf-8", xml_declaration=True)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
