#!/usr/bin/env python3
"""Collect native stereo pairs, derive conservative depth offline, and validate files."""

import argparse
from contextlib import contextmanager
import csv
from datetime import datetime, timezone
import fcntl
import hashlib
import io
import json
import math
import os
from pathlib import Path
import sys
import time
import uuid

import cv2
import numpy as np
import yaml


PROFILES = ('sunrise', 'noon', 'afternoon', 'sunset')
TOOL = 'selene_stereo_dataset_v1'
OPTICAL_TO_BODY = np.array([[0, 0, 1], [1, 0, 0], [0, 1, 0]], dtype=float)


def atomic_bytes(path, data):
    """Commit a file only after its complete contents reach the filesystem."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name('.' + path.name + '.' + uuid.uuid4().hex + '.tmp')
    try:
        with temporary.open('xb') as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        descriptor = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)
    finally:
        temporary.unlink(missing_ok=True)


def atomic_json(path, value):
    """Write strict JSON; NaN must never become apparently valid metadata."""
    atomic_bytes(path, (json.dumps(value, indent=2, allow_nan=False) + '\n').encode())


def digest(path):
    """Hash complete files for safe resume and corruption detection."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_png(path, array):
    """Encode without lossy conversion, then atomically install the PNG."""
    success, encoded = cv2.imencode('.png', array, [cv2.IMWRITE_PNG_COMPRESSION, 3])
    if not success:
        raise RuntimeError(f'PNG encoding failed: {path}')
    atomic_bytes(path, encoded.tobytes())
    return digest(path)


def angles(step):
    """Exclude the duplicate 360-degree pose and reject ambiguous steps."""
    if not isinstance(step, int) or step < 1 or step >= 360 or 360 % step:
        raise ValueError('angle_step must be a positive integer divisor of 360 below 360')
    return list(range(0, 360, step))


def load_config(path):
    """Validate fixed camera requirements and matcher settings before capture."""
    config = yaml.safe_load(Path(path).read_text())
    c, d = config['collection'], config['depth']
    if (c['width'], c['height'], c['baseline_m'], c['camera_rate_hz']) != (640, 480, 0.12, 20):
        raise ValueError('This collector requires the existing 640x480, 20 Hz, 0.12 m benchmark')
    if c['ocean_state'] or any(c['weather'].values()) or c['sun_intensity_scale'] != 1.0:
        raise ValueError('Only calm weather and full native solar intensity are supported')
    if not 0 < d['min_depth_m'] < d['max_depth_m'] <= 65.535:
        raise ValueError('Depth range must fit uint16 millimetres')
    matcher = d['matcher']
    if matcher['numDisparities'] <= 0 or matcher['numDisparities'] % 16:
        raise ValueError('numDisparities must be a positive multiple of 16')
    if matcher['blockSize'] < 3 or matcher['blockSize'] % 2 != 1:
        raise ValueError('blockSize must be odd and at least 3')
    if not 0 < c['synchronization_tolerance_ns'] <= 1000000:
        raise ValueError('Stereo synchronization tolerance must be at most 1 ms')
    if not 0 < c['position_tolerance_m'] <= 0.03 or not 0 < c['yaw_tolerance_deg'] <= 0.25:
        raise ValueError('Pose tolerances cannot exceed 0.03 m and 0.25 degrees')
    if not np.isfinite(c['fixed_xyz_m']).all() or len(c['fixed_xyz_m']) != 3:
        raise ValueError('A finite fixed XYZ is required')
    return config


def sun_direction(azimuth_deg, elevation_deg):
    """Reproduce the inspected OpenGLAtmosphere NED direction toward the sun."""
    az, el = np.radians([azimuth_deg, elevation_deg])
    return np.array([np.cos(az) * np.cos(el), np.sin(az) * np.cos(el), -np.sin(el)])


def check_calibration(left, right, geometry, config):
    """Require ideal pinhole rectification and verify actual optical extrinsics."""
    c = config['collection']
    for side, info in (('left', left), ('right', right)):
        if (info['width'], info['height']) != (c['width'], c['height']):
            raise ValueError('Unexpected CameraInfo dimensions')
        if info['frame_id'] != c[side + '_frame']:
            raise ValueError('Unexpected optical frame ID')
        if not np.allclose(info['d'], 0, atol=1e-10):
            raise ValueError(
                'Distortion requires real rectification; refusing identity rectification'
            )
        if not np.allclose(np.reshape(info['r'], (3, 3)), np.eye(3), atol=1e-10):
            raise ValueError('Non-identity rectification requires an explicit remap')
        intrinsic = np.reshape(info['k'], (3, 3))
        projection = np.reshape(info['p'], (3, 4))
        if not np.isfinite(intrinsic).all() or intrinsic[0, 0] <= 0:
            raise ValueError('Invalid intrinsic matrix')
        if not np.allclose(projection[:, :3], intrinsic) or not np.allclose(projection[1:, 3], 0):
            raise ValueError('Inconsistent intrinsic/projection matrices')
        rotation = geometry['base_to_' + side + '_optical']['rotation']
        if not np.allclose(np.reshape(rotation, (3, 3)), OPTICAL_TO_BODY, atol=1e-5):
            raise ValueError('Camera optical axes do not map to the Selene FRD body correctly')
    baseline = geometry['baseline_m']
    if not math.isclose(baseline, c['baseline_m'], abs_tol=1e-5):
        raise ValueError('Measured stereo baseline differs from 0.12 m')
    relative = geometry['left_to_right_optical']
    if not np.allclose(relative['translation'], [baseline, 0, 0], atol=1e-5):
        raise ValueError('Baseline is not along left optical +X')
    if not np.allclose(np.reshape(relative['rotation'], (3, 3)), np.eye(3), atol=1e-5):
        raise ValueError('Stereo cameras are not parallel')
    if not np.allclose(left['k'], right['k']):
        raise ValueError('Different stereo intrinsics')
    if left['p'][3] != 0 or not math.isclose(
        right['p'][3], -right['p'][0] * baseline, abs_tol=1e-6
    ):
        raise ValueError('Right projection must contain -fx * baseline')
    return baseline


def stereo_depth(left_bgr, right_bgr, fx, baseline, config):
    """Calculate metric left depth; consistency/texture failures remain invalid."""
    d = config['depth']
    params = d['matcher'].copy()
    mode = params.pop('mode')
    if mode != 'SGBM_3WAY':
        raise ValueError('Supported matcher mode is SGBM_3WAY')
    params['mode'] = cv2.STEREO_SGBM_MODE_SGBM_3WAY
    left = cv2.cvtColor(left_bgr, cv2.COLOR_BGR2GRAY)
    right = cv2.cvtColor(right_bgr, cv2.COLOR_BGR2GRAY)
    disparity = cv2.StereoSGBM_create(**params).compute(left, right).astype(np.float32) / 16
    params['minDisparity'] = -params['minDisparity'] - params['numDisparities'] + 1
    reverse = cv2.StereoSGBM_create(**params).compute(right, left).astype(np.float32) / 16
    yy, xx = np.indices(disparity.shape)
    xr = np.rint(xx - disparity).astype(np.int32)
    inside = (xr >= 0) & (xr < disparity.shape[1])
    xr_safe = np.clip(xr, 0, disparity.shape[1] - 1)
    reverse_sample = reverse[yy, xr_safe]
    consistent = np.abs(disparity + reverse_sample) <= d['left_right_max_error_px']
    gray = left.astype(np.float32)
    window = (d['texture_window'],) * 2
    mean = cv2.boxFilter(gray, -1, window)
    variance = np.maximum(cv2.boxFilter(gray * gray, -1, window) - mean * mean, 0)
    texture = variance >= d['min_local_stddev'] ** 2
    photometric = np.abs(gray - right[yy, xr_safe].astype(np.float32))
    with np.errstate(divide='ignore', invalid='ignore'):
        metres = fx * baseline / disparity
    maximum = d['matcher']['minDisparity'] + d['matcher']['numDisparities'] - 1
    # A solution pinned to the search boundary is not a resolved stereo match.
    resolved = (disparity < maximum - d['disparity_boundary_margin_px']) & (
        reverse_sample > -maximum + d['disparity_boundary_margin_px']
    )
    valid = (
        inside
        & (disparity > 0)
        & (reverse_sample < 0)
        & consistent
        & texture
        & resolved
        & (photometric <= d['max_photometric_error'])
        & np.isfinite(metres)
        & (metres >= d['min_depth_m'])
        & (metres <= d['max_depth_m'])
    )
    depth = np.zeros(disparity.shape, dtype=np.uint16)
    depth[valid] = np.rint(metres[valid] * 1000).astype(np.uint16)
    return depth, valid.astype(np.uint8) * 255, disparity


def paths_for(profile, yaw):
    """Use one basename for all five sample artifacts."""
    name = f'yaw_{yaw:03d}'
    return {
        key + '_path': f'{profile}/{directory}/{name}.{extension}'
        for key, directory, extension in [
            ('left', 'left', 'png'),
            ('right', 'right', 'png'),
            ('depth', 'depth_left', 'png'),
            ('validity', 'validity', 'png'),
            ('metadata', 'metadata', 'json'),
        ]
    }


def check_pose(metadata, config):
    """Check measured capture pose independently of the commanded pose."""
    c = config['collection']
    error = float(np.linalg.norm(np.array(metadata['measured_xyz_m']) - c['fixed_xyz_m']))
    yaw_error = abs(
        (metadata['measured_yaw_deg'] - metadata['commanded_yaw_deg'] + 180) % 360 - 180
    )
    if not math.isfinite(error + yaw_error) or error >= c['position_tolerance_m']:
        raise ValueError('Position tolerance exceeded')
    if yaw_error >= c['yaw_tolerance_deg']:
        raise ValueError('Yaw tolerance exceeded')
    if (
        not math.isfinite(metadata['angular_velocity_rad_s'])
        or abs(metadata['angular_velocity_rad_s']) >= c['angular_velocity_tolerance_rad_s']
    ):
        raise ValueError('Boat is still rotating')
    return error, yaw_error


def check_sample(root, metadata, config, require_depth=True):
    """Validate a committed sample, including file hashes and depth representation."""
    c, d = config['collection'], config['depth']
    yaw, profile = metadata['commanded_yaw_deg'], metadata['lighting_profile']
    if profile not in PROFILES or yaw not in range(360):
        raise ValueError('Invalid profile/yaw')
    if (metadata['width'], metadata['height']) != (c['width'], c['height']):
        raise ValueError('Incorrect metadata dimensions')
    for side in ('left', 'right'):
        if metadata[side + '_frame_id'] != c[side + '_frame'] or not np.allclose(
            metadata[side + '_intrinsics'], metadata[side + '_camera_info']['k']
        ):
            raise ValueError('Inconsistent metadata frame/intrinsics')
    expected_paths = paths_for(profile, yaw)
    if any(metadata[key] != value for key, value in expected_paths.items()):
        raise ValueError('Unexpected sample path')
    position_error, yaw_error = check_pose(metadata, config)
    if abs(position_error - metadata['position_error_m']) > 1e-9:
        raise ValueError('Incorrect recorded position error')
    delta = abs(metadata['left_timestamp_ns'] - metadata['right_timestamp_ns'])
    if delta >= c['synchronization_tolerance_ns'] or delta != metadata['timestamp_difference_ns']:
        raise ValueError('Stereo timestamps do not meet synchronization threshold')
    if metadata['capture_stamp_ns'] != metadata['left_timestamp_ns']:
        raise ValueError('Image does not belong to this capture transaction')
    check_calibration(
        metadata['left_camera_info'], metadata['right_camera_info'], metadata, config
    )
    light = c['lighting'][profile]
    if not np.allclose(
        metadata['sun_direction_ned'],
        sun_direction(light['azimuth_deg'], light['elevation_deg']),
        atol=1e-6,
    ):
        raise ValueError('Sun direction does not match the lighting profile')
    if metadata['sun_intensity_scale'] != c['sun_intensity_scale']:
        raise ValueError('Sun intensity changed')
    if (
        metadata['sun_azimuth_deg'] != light['azimuth_deg']
        or metadata['sun_elevation_deg'] != light['elevation_deg']
    ):
        raise ValueError('Incorrect sun angles')
    if (
        metadata['auto_exposure'] != c['auto_exposure']
        or metadata['exposure_compensation_ev'] != c['exposure_compensation_ev']
    ):
        raise ValueError('Exposure settings changed')
    arrays = {}
    keys = ('left', 'right', 'depth', 'validity') if require_depth else ('left', 'right')
    for key in keys:
        path = root / metadata[key + '_path']
        if digest(path) != metadata['sha256'][key]:
            raise ValueError(f'Corrupt {key} file: {path}')
        array = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        shape = (
            (c['height'], c['width'], 3) if key in ('left', 'right') else (c['height'], c['width'])
        )
        if array is None or array.shape != shape:
            raise ValueError(f'Unexpected {key} image dimensions')
        arrays[key] = array
    if require_depth:
        depth, validity = arrays['depth'], arrays['validity']
        if (
            metadata['state'] != 'complete'
            or depth.dtype != np.uint16
            or validity.dtype != np.uint8
        ):
            raise ValueError('Depth must be a committed, genuine uint16 PNG')
        if not np.isin(validity, [0, 255]).all() or not np.array_equal(depth > 0, validity == 255):
            raise ValueError('Invalid depth must be zero with an explicit binary validity mask')
        values = depth[depth > 0]
        if values.size and (
            values.min() < d['min_depth_m'] * 1000 - 0.5
            or values.max() > d['max_depth_m'] * 1000 + 0.5
        ):
            raise ValueError('Depth outside useful metric range')
        percentage = 100 * np.count_nonzero(depth) / depth.size
        if abs(percentage - metadata['valid_depth_percentage']) > 1e-9:
            raise ValueError('Incorrect valid-depth percentage')
    return position_error, yaw_error


def metadata_files(root):
    """Enumerate only atomically committed metadata, never temporary files."""
    return sorted(
        path for profile in PROFILES for path in (root / profile / 'metadata').glob('yaw_*.json')
    )


def manifest_value(value):
    """Serialize structured fields identically for writing and validation."""
    return (
        json.dumps(value, separators=(',', ':'), allow_nan=False)
        if isinstance(value, (list, dict, bool)) or value is None
        else str(value)
    )


def write_manifest(root):
    """Rebuild a unique manifest from committed metadata after interruptions."""
    rows = [json.loads(path.read_text()) for path in metadata_files(root)]
    rows = [row for row in rows if row['state'] == 'complete']
    if not rows:
        return
    stream = io.StringIO(newline='')
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
    writer.writeheader()
    for row in rows:
        writer.writerow({key: manifest_value(value) for key, value in row.items()})
    atomic_bytes(root / 'manifest.csv', stream.getvalue().encode())


def process_depth(root, config):
    """Run only after raw capture; metadata is the sample's final commit marker."""
    cv2.setNumThreads(1)
    cv2.setRNGSeed(config['collection']['seed'])
    files = metadata_files(root)
    for index, path in enumerate(files):
        metadata = json.loads(path.read_text())
        if metadata['state'] == 'complete':
            check_sample(root, metadata, config)
            continue
        check_sample(root, metadata, config, require_depth=False)
        left = cv2.imread(str(root / metadata['left_path']))
        right = cv2.imread(str(root / metadata['right_path']))
        depth, validity, _ = stereo_depth(
            left, right, metadata['left_camera_info']['k'][0], metadata['baseline_m'], config
        )
        metadata['sha256']['depth'] = write_png(root / metadata['depth_path'], depth)
        metadata['sha256']['validity'] = write_png(root / metadata['validity_path'], validity)
        metadata['valid_depth_percentage'] = 100 * np.count_nonzero(depth) / depth.size
        values = depth[depth > 0].astype(float) / 1000
        metadata['depth_percentiles_m'] = (
            np.percentile(values, [5, 50, 95]).tolist() if values.size else []
        )
        metadata['state'] = 'complete'
        atomic_json(path, metadata)
        if (index + 1) % 36 == 0 or index + 1 == len(files):
            print(f'Depth processed: {index + 1}/{len(files)}', flush=True)
    write_manifest(root)


def validate(root, expected_samples=1440, recompute=False):
    """Check counts, calibration, poses, synchronization, hashes and manifest bijection."""
    root = Path(root)
    run = json.loads((root / 'dataset.json').read_text())
    config = load_config(root / 'calibration/stereo_depth.yaml')
    if run['config'] != config:
        raise ValueError('Saved depth configuration differs from collection configuration')
    wanted = {(profile, yaw) for profile in run['profiles'] for yaw in angles(run['angle_step'])}
    if len(wanted) != expected_samples:
        raise ValueError(
            f'Expected {expected_samples} samples, configuration describes {len(wanted)}'
        )
    calibration = {
        side: yaml.safe_load((root / f'calibration/{side}_camera_info.yaml').read_text())
        for side in ('left', 'right')
    }
    records, percentages, errors, stamps = {}, {}, [], set()
    for path in metadata_files(root):
        m = json.loads(path.read_text())
        key = (m['lighting_profile'], m['commanded_yaw_deg'])
        if key in records:
            raise ValueError('Duplicate profile/yaw')
        errors.append(check_sample(root, m, config))
        for side, info in calibration.items():
            if info['frame_id'] != m[side + '_frame_id'] or any(
                not np.allclose(info[field], m[side + '_camera_info'][field], atol=1e-6)
                for field in ('k', 'p', 'd', 'r')
            ):
                raise ValueError('Included calibration does not match the samples')
        if m['left_timestamp_ns'] in stamps:
            raise ValueError('Repeated image pair timestamp')
        stamps.add(m['left_timestamp_ns'])
        records[key] = m
        percentages.setdefault(key[0], []).append(m['valid_depth_percentage'])
        if recompute:
            depth, validity, _ = stereo_depth(
                cv2.imread(str(root / m['left_path'])),
                cv2.imread(str(root / m['right_path'])),
                m['left_camera_info']['k'][0],
                m['baseline_m'],
                config,
            )
            for key_image, generated in (('depth', depth), ('validity', validity)):
                saved = cv2.imread(str(root / m[key_image + '_path']), cv2.IMREAD_UNCHANGED)
                if not np.array_equal(saved, generated):
                    raise ValueError(
                        'Saved depth does not reproduce from raw stereo and calibration'
                    )
    missing, extra = wanted - records.keys(), records.keys() - wanted
    if missing or extra:
        raise ValueError(
            f'Missing samples: {sorted(missing)}; unexpected samples: {sorted(extra)}'
        )
    for profile in PROFILES:
        for directory in ('left', 'right', 'depth_left', 'validity'):
            found = {p.stem for p in (root / profile / directory).glob('*.png')}
            expected = {f'yaw_{yaw:03d}' for p, yaw in wanted if p == profile}
            if found != expected:
                raise ValueError(f'Orphan or missing images in {profile}/{directory}')
    with (root / 'manifest.csv').open(newline='') as stream:
        rows = list(csv.DictReader(stream))
    seen = set()
    for row in rows:
        key = (row['lighting_profile'], int(row['commanded_yaw_deg']))
        if key in seen or key not in records:
            raise ValueError('Duplicate/unexpected manifest row')
        seen.add(key)
        if row != {key: manifest_value(value) for key, value in records[key].items()}:
            raise ValueError('Manifest does not match committed metadata')
    if seen != wanted or len(rows) != expected_samples:
        raise ValueError('Manifest must have exactly one row per sample')
    summary = {
        'valid': True,
        'samples': len(records),
        'missing_samples': [],
        'max_position_error_m': max(e[0] for e in errors),
        'max_yaw_error_deg': max(e[1] for e in errors),
        'max_timestamp_difference_ns': max(m['timestamp_difference_ns'] for m in records.values()),
        'valid_depth_percentage': {
            p: {'mean': float(np.mean(v)), 'min': min(v), 'max': max(v)}
            for p, v in percentages.items()
        },
        'disk_bytes': sum(p.stat().st_size for p in root.rglob('*') if p.is_file()),
        'recomputed_depth': recompute,
    }
    atomic_json(root / 'validation.json', summary)
    return summary


@contextmanager
def dataset_lock(root):
    """Exclude simultaneous writers, including explicit overwrite operations."""
    root.parent.mkdir(parents=True, exist_ok=True)
    with (root.parent / ('.' + root.name + '.collector.lock')).open('a') as stream:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def prepare(root, config, profiles, step, resume=False, overwrite=False):
    """Never silently replace data; keep explicit overwrites as sibling backups."""
    if resume and overwrite:
        raise ValueError('Choose resume or overwrite, not both')
    requested = {'tool': TOOL, 'profiles': profiles, 'angle_step': step, 'config': config}
    marker = root / 'dataset.json'
    if root.exists() and any(root.iterdir()):
        if not marker.exists() or json.loads(marker.read_text()).get('tool') != TOOL:
            raise ValueError(
                'Output contains unrelated files; choose a different output directory'
            )
        previous = json.loads(marker.read_text())
        if overwrite:
            backup = root.with_name(
                root.name
                + '.backup-'
                + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S')
                + '-'
                + uuid.uuid4().hex[:6]
            )
            root.rename(backup)
            print(f'Previous dataset preserved at {backup}', flush=True)
        elif not resume:
            raise ValueError('Dataset exists: use --resume or explicit --overwrite')
        elif previous != requested:
            raise ValueError('Resume requires identical profiles, angles and configuration')
        else:
            return
    root.mkdir(parents=True, exist_ok=True)
    atomic_json(marker, requested)
    atomic_bytes(
        root / 'calibration/stereo_depth.yaml', yaml.safe_dump(config, sort_keys=False).encode()
    )


def collect(args, config, profiles):
    """Capture through ROS only after discovering native interfaces; no depth in callbacks."""
    import rclpy
    from rclpy.parameter import Parameter
    from rclpy.parameter_client import AsyncParameterClient
    from sensor_msgs.msg import CameraInfo, Image
    from stonefish_ros2.srv import Respawn

    root, c = args.output, config['collection']
    prepare(root, config, profiles, args.angle_step, args.resume, args.overwrite)
    requested = [(p, yaw) for p in profiles for yaw in angles(args.angle_step)]
    existing = {}
    for path in metadata_files(root):
        m = json.loads(path.read_text())
        try:
            check_sample(root, m, config, require_depth=m['state'] == 'complete')
            existing[(m['lighting_profile'], m['commanded_yaw_deg'])] = m
        except (ValueError, OSError, KeyError) as error:
            print(f'Recapturing invalid sample {path}: {error}', flush=True)
    if len(existing) == len(requested):
        process_depth(root, config)
        return validate(root, len(requested))
    rclpy.init(args=sys.argv)
    node = rclpy.create_node('vessel_dataset_collector')
    cache, subscriptions = {}, []
    topics = {}
    for side in ('left', 'right'):
        for suffix, cls in (('image_color', Image), ('camera_info', CameraInfo)):
            key = side + '/' + suffix
            topics[key] = c['input_prefix'].rstrip('/') + '/' + key

            def receive(message, name=key):
                stamp = message.header.stamp.sec * 1000000000 + message.header.stamp.nanosec
                cache.setdefault(stamp, {})[name] = message
                while len(cache) > 8:
                    del cache[min(cache)]

            # Native image_transport publishers are RELIABLE; use matching delivery.
            subscriptions.append(node.create_subscription(cls, topics[key], receive, 20))
    client = node.create_client(Respawn, '/selene/dataset/capture')
    parameters = AsyncParameterClient(node, '/vessel_dataset_simulator')
    rejected, captured, replayed = [], 0, 0

    def wait_for(predicate, timeout, description):
        deadline = time.monotonic() + timeout
        while not predicate():
            if not rclpy.ok() or time.monotonic() >= deadline:
                raise RuntimeError('Timed out waiting for ' + description)
            rclpy.spin_once(node, timeout_sec=0.05)

    try:
        wait_for(
            lambda: client.service_is_ready() and parameters.services_are_ready(),
            120,
            'dataset host',
        )
        wait_for(
            lambda: all(node.count_publishers(topic) == 1 for topic in topics.values()),
            20,
            'exactly one publisher for each native stereo interface',
        )
        atomic_json(
            root / 'live_interfaces.json',
            {
                'topics': node.get_topic_names_and_types(),
                'services': node.get_service_names_and_types(),
                'subscription_qos': 'RELIABLE depth=20',
            },
        )
        last_stamp = -1
        for profile in profiles:
            light = c['lighting'][profile]
            future = parameters.set_parameters(
                [
                    Parameter('sun_azimuth_deg', value=float(light['azimuth_deg'])),
                    Parameter('sun_elevation_deg', value=float(light['elevation_deg'])),
                    Parameter('settling_pairs', value=int(c['settling_pairs'])),
                    Parameter(
                        'exposure_compensation_ev', value=float(c['exposure_compensation_ev'])
                    ),
                ]
            )
            wait_for(future.done, 10, 'lighting settings')
            if not all(result.successful for result in future.result().results):
                raise RuntimeError('Simulator rejected capture parameters')
            print(
                f'Capturing {profile}: azimuth {light["azimuth_deg"]}, elevation '
                f'{light["elevation_deg"]}, solar intensity scale 1.0',
                flush=True,
            )
            for yaw in angles(args.angle_step):
                request = Respawn.Request()
                request.name = 'selene'
                request.origin.position.x, request.origin.position.y, request.origin.position.z = (
                    c['fixed_xyz_m']
                )
                request.origin.orientation.z = math.sin(math.radians(yaw) / 2)
                request.origin.orientation.w = math.cos(math.radians(yaw) / 2)
                future = client.call_async(request)
                wait_for(future.done, 60, 'synchronized frozen-time capture')
                response = future.result()
                if not response.success:
                    raise RuntimeError(response.message)
                metadata = json.loads(response.message)
                stamp = metadata['capture_stamp_ns']
                wait_for(lambda: len(cache.get(stamp, {})) == 4, 20, 'both images and CameraInfo')
                if stamp <= last_stamp:
                    raise ValueError('Stale or repeated stereo pair')
                last_stamp = stamp
                messages = cache.pop(stamp)
                metadata.update(
                    lighting_profile=profile,
                    sample_identifier=f'{profile}/yaw_{yaw:03d}',
                    commanded_yaw_deg=yaw,
                    left_timestamp_ns=stamp,
                    right_timestamp_ns=stamp,
                    timestamp_difference_ns=0,
                    width=c['width'],
                    height=c['height'],
                    seed=c['seed'],
                    fixed_xyz_m=c['fixed_xyz_m'],
                    solar_irradiance_native_rgb=[1.474, 1.8504, 1.91198],
                    solar_irradiance_units='W m^-2 nm^-1 at model RGB wavelengths',
                    exposure_adaptation_coefficient=0.1,
                    rectification='identity: native parallel ideal pinhole cameras',
                    valid_depth_percentage=None,
                    depth_percentiles_m=[],
                    state='raw',
                    sha256={},
                    **paths_for(profile, yaw),
                )
                images = {}
                for side in ('left', 'right'):
                    image, info = messages[side + '/image_color'], messages[side + '/camera_info']
                    if image.encoding != 'rgb8' or (image.width, image.height) != (640, 480):
                        raise ValueError('Expected native 640x480 RGB8')
                    if image.header.frame_id != info.header.frame_id:
                        raise ValueError('Image and CameraInfo optical frames differ')
                    metadata[side + '_frame_id'] = image.header.frame_id
                    metadata[side + '_camera_info'] = {
                        'width': info.width,
                        'height': info.height,
                        'frame_id': info.header.frame_id,
                        'distortion_model': info.distortion_model,
                        **{
                            key: [float(value) for value in getattr(info, key)]
                            for key in ('k', 'd', 'r', 'p')
                        },
                    }
                    metadata[side + '_intrinsics'] = [float(value) for value in info.k]
                    rgb = np.frombuffer(image.data, dtype=np.uint8).reshape(
                        image.height, image.step
                    )
                    rgb = rgb[:, : image.width * 3].reshape(image.height, image.width, 3)
                    images[side] = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
                check_calibration(
                    metadata['left_camera_info'], metadata['right_camera_info'], metadata, config
                )
                metadata['position_error_m'], metadata['yaw_error_deg'] = check_pose(
                    metadata, config
                )
                for side in ('left', 'right'):
                    calibration_path = root / f'calibration/{side}_camera_info.yaml'
                    info = metadata[side + '_camera_info']
                    if calibration_path.exists():
                        saved = yaml.safe_load(calibration_path.read_text())
                        if (
                            not np.allclose(saved['p'], info['p'], atol=1e-6)
                            or saved['k'] != info['k']
                        ):
                            raise ValueError('Calibration changed during collection')
                    else:
                        atomic_bytes(
                            calibration_path, yaml.safe_dump(info, sort_keys=False).encode()
                        )
                if (profile, yaw) in existing:
                    # Replay captures to reproduce exposure adaptation and simulation
                    # time exactly when resuming; valid files are never written twice.
                    replayed += 1
                else:
                    for side in ('left', 'right'):
                        metadata['sha256'][side] = write_png(
                            root / metadata[side + '_path'], images[side]
                        )
                    atomic_json(root / metadata['metadata_path'], metadata)
                    captured += 1
                if (yaw // args.angle_step + 1) % 10 == 0 or args.angle_step != 1:
                    print(
                        f'{profile} yaw {yaw:03d}: raw stereo committed; '
                        f'{captured} new, {replayed} replayed',
                        flush=True,
                    )
    except Exception as error:
        rejected.append(
            {'profile': locals().get('profile'), 'yaw': locals().get('yaw'), 'reason': str(error)}
        )
        raise
    finally:
        present = {
            (
                json.loads(p.read_text())['lighting_profile'],
                json.loads(p.read_text())['commanded_yaw_deg'],
            )
            for p in metadata_files(root)
        }
        atomic_json(
            root / 'collection_report.json',
            {
                'new_raw_samples': captured,
                'replayed_samples': replayed,
                'rejected_samples': rejected,
                'missing_samples': sorted(set(requested) - present),
                'note': (
                    'Ground truth used only for placement and capture validation; '
                    'no control/SLAM nodes.'
                ),
            },
        )
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
    process_depth(root, config)
    return validate(root, len(requested))


def main():
    """Provide collection, offline processing and independent validation commands."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('collect', 'depth', 'validate'))
    parser.add_argument('--output', type=Path, default=Path('validation/dataset'))
    parser.add_argument('--config', type=Path)
    parser.add_argument('--profiles', default=','.join(PROFILES))
    parser.add_argument('--angle-step', type=int, default=1)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--overwrite', action='store_true')
    parser.add_argument('--expected-samples', type=int, default=1440)
    parser.add_argument('--recompute-depth', action='store_true')
    arguments = sys.argv[1:]
    if '--ros-args' in arguments:
        arguments = arguments[: arguments.index('--ros-args')]
    args = parser.parse_args(arguments)
    args.output = args.output.expanduser().resolve()
    profiles = args.profiles.split(',')
    if len(set(profiles)) != len(profiles) or any(p not in PROFILES for p in profiles):
        parser.error('Profiles must be unique members of sunrise,noon,afternoon,sunset')
    angles(args.angle_step)
    cv2.setNumThreads(1)
    try:
        with dataset_lock(args.output):
            if args.command == 'collect':
                if args.config is None:
                    parser.error('--config is required for collection')
                summary = collect(args, load_config(args.config), profiles)
            else:
                config = load_config(args.output / 'calibration/stereo_depth.yaml')
                if args.command == 'depth':
                    process_depth(args.output, config)
                summary = validate(args.output, args.expected_samples, args.recompute_depth)
        print(json.dumps(summary, indent=2), flush=True)
    except (ValueError, RuntimeError, OSError, KeyError) as error:
        print(f'DATASET FAILED: {error}', file=sys.stderr, flush=True)
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
