"""Wave-only map/report process. No localisation or actuator computation here."""
import copy
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import queue
import signal
import sys
import threading
import time

BASELINE = Path(__file__).resolve().parent/'baseline/tools'


def report_snapshot(node, now):
    """Small coherent metadata copy plus references to immutable map arrays."""
    with node.lock:
        main = node.local_map.view()
        entry = node.entry_map.view() if node.entry_map is not None else None
        target = node.landmarks.target()
        landmarks = copy.deepcopy(node.landmarks.items)
        stats = dict(main['stats'])
        entry_stats = dict(entry['stats']) if entry else None
        rates = node.rates.snapshot(now, time.monotonic())
        if node.preflight is None and node.active and rates['simulation_duration_s'] >= 3:
            node.preflight = rates
        controller = dict(label=node.cfg['label'], phase=node.phase, termination_reason=node.reason,
            gps_trigger=node.trigger, map=stats, persistent_landmarks=len(landmarks),
            selected_berth_id=node.landmarks.locked_id, selected_landmark=target,
            selected_available_without_new_detection_cycles=node.persistent_cycles,
            selected_out_of_view_cycles=node.out_of_view_cycles, selected_seen_cycles=node.seen_after_lock,
            replan_requests=node.replan_requests, replans_completed=node.replan_completions,
            accepted_plans=node.accepted_plans, direction_sequences=copy.deepcopy(node.direction_sequences),
            measured_reverse_travel_m=node.reverse_travel,
            goal_hold_s=max(0., now-node.hold_since) if node.hold_since is not None else 0.,
            metrics=dict(node.metrics), stereo_rates=rates, first_three_second_input=node.preflight,
            depth_jobs=node.depth_worker.completed, detection_jobs=node.detect_worker.completed,
            planner_jobs=node.plan_worker.completed,
            limitations=[node.cfg['localisation_description'],
                'Unknown remains distinct from observed free space.',
                'Stereo free cells describe observed rays in the existing height band.',
                'No additional runtime safety-stop layers were introduced.'])
        full = dict(label=node.cfg['label'], phase=node.phase, phase_history=copy.deepcopy(node.phase_history),
            termination_reason=node.reason, gps_trigger=node.trigger, accumulated_map=stats,
            entry_map=entry_stats, entry_started_at=node.entry_start,
            entry_observations=node.entry_observations, landmark=target, selected_id=node.landmarks.locked_id,
            association_jobs=dict(submitted=node.detect_worker.submitted, completed=node.association_completed,
                replaced=node.detect_worker.replaced, discarded=node.association_discarded, accepted=node.association_accepted),
            seen_cycles=node.seen_after_lock, outside_image_cycles=node.out_of_view_cycles,
            persistent_without_detection_cycles=node.persistent_cycles,
            replans=dict(requested=node.replan_requests, completed=node.replan_completions, accepted=node.accepted_plans),
            direction_sequences=copy.deepcopy(node.direction_sequences), predock_arrival=copy.deepcopy(node.predock_arrival),
            geometry=copy.deepcopy(node.geometry), geometry_unavailable_reason=node.geometry_reason,
            gate_crossing=copy.deepcopy(node.gate_crossing), final_metrics=copy.deepcopy(node.final_metrics),
            final_hold_s=node.final_hold.duration, png_errors=list(node.png_errors), map_bundles=sorted(node.captured),
            success=bool(node.reason == 'INTERNAL_DOCKING_GOAL_HELD' and node.gate_crossed and
                node.geometry is not None and node.predock_arrival is not None and
                node.entry_observations > 0 and node.final_hold.duration >= 10.))
        payload = dict(kind='report', source_ros_s=now, active=node.active, controller=controller,
            full=full, landmarks=landmarks, accumulated=main['snapshot'],
            entry=entry['snapshot'] if entry else None)
        if node.cfg.get('target_mode') == 'post_pair' and node.geometry and node.pose:
            from post_pair_docking import bow_to_wall
            payload['bow_gap_m'] = bow_to_wall(node.pose, node.geometry, node.mc['hull_half_length_m'])
    return payload


def occupancy_message(snapshot, stamp):
    """Runs in the report process; preserve signed unknown/free/occupied values."""
    from array import array
    from nav_msgs.msg import OccupancyGrid
    msg = OccupancyGrid()
    msg.header.frame_id = 'map'
    ns = round(stamp*1e9)
    msg.header.stamp.sec, msg.header.stamp.nanosec = divmod(ns, 1000000000)
    grid, meta = snapshot['grid'], snapshot['meta']
    msg.info.height, msg.info.width = map(int, grid.shape)
    msg.info.resolution = float(meta['resolution'])
    msg.info.origin.position.x, msg.info.origin.position.y = map(float, meta['origin'][:2])
    msg.info.origin.orientation.w = 1.
    # Binary signed-byte transfer avoids constructing millions of Python ints.
    msg.data = array('b', grid.tobytes(order='C'))
    return msg


def process_main(jobs, ready, output):
    sys.path.insert(0, str(BASELINE))
    import rclpy
    from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy
    from rclpy.signals import SignalHandlerOptions
    from nav_msgs.msg import OccupancyGrid
    from std_msgs.msg import String
    from mock_docking_maps import save_map_bundle
    from vessel_dataset import atomic_json

    output = Path(output)
    # Parent handles manual interruption and submits final evidence before STOP.
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    rclpy.init(args=['--ros-args', '-p', 'use_sim_time:=true'],
               signal_handler_options=SignalHandlerOptions.NO)
    node = rclpy.create_node('selene_wave_reporter')
    qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE,
                     durability=DurabilityPolicy.TRANSIENT_LOCAL)
    main_pub = node.create_publisher(OccupancyGrid, '/selene/navigation/observed_map', qos)
    entry_pub = node.create_publisher(OccupancyGrid, '/selene/navigation/entry_submap', 1)
    text_pub = node.create_publisher(String, '/selene/berth_approach/presentation', 1)
    topics = [p.topic_name for p in node.publishers]
    atomic_json(output/'REPORTER_READY.json', dict(pid=os.getpid(), parent_pid=os.getppid(),
        publishers=topics, use_sim_time=True, source='controller immutable SLAM-map snapshots'))
    ready.set()
    with (output/'report_process.jsonl').open('x', buffering=1) as log:
        try:
            while True:
                job = jobs.get()
                if job is None:
                    break
                start = time.monotonic()
                try:
                    if job['kind'] == 'capture':
                        save_map_bundle(job['stem'], job['bundle'])
                    else:
                        if job['active']:
                            main_pub.publish(occupancy_message(job['accumulated'], job['source_ros_s']))
                        if job['entry'] is not None:
                            entry_pub.publish(occupancy_message(job['entry'], job['source_ros_s']))
                        for name, value in [('controller_summary.json', job['controller']),
                                            ('full_docking_summary.json', job['full']),
                                            ('landmarks.json', job['landmarks'])]:
                            atomic_json(output/name, value)
                        text_pub.publish(String(data='GPS -> Stereo/IMU SLAM\n'+job['full']['phase']+
                            '\nLocked: '+str(job['full']['selected_id'])+'\nReal SLAM pose; no truth feedback'))
                    log.write(json.dumps(dict(kind=job['kind'], pid=os.getpid(),
                        source_ros_s=job.get('source_ros_s'), start_monotonic_s=start,
                        queue_wait_s=start-job['queued_monotonic_s'], duration_s=time.monotonic()-start,
                        generation=job.get('accumulated', {}).get('generation'))) + '\n')
                except Exception as error:
                    log.write(json.dumps(dict(kind='report_error', job_kind=job['kind'], error=repr(error)))+'\n')
        finally:
            node.destroy_node()
            rclpy.try_shutdown()


class ReportProcess:
    """Bounded IPC. Only reporting/capture workers call send; never control."""
    def __init__(self, output):
        self.output = Path(output)
        context = mp.get_context('spawn')  # Never fork a live ROS/DDS context.
        self.jobs = context.Queue(maxsize=2)
        ready = context.Event()
        self.process = context.Process(target=process_main, args=(self.jobs, ready, str(output)),
                                       name='selene_wave_reporter', daemon=True)
        self.process.start()
        if not ready.wait(30.):
            self.process.terminate()
            self.process.join(5.)
            raise RuntimeError('Map/report process did not initialise')

    def send(self, job):
        job = dict(job, queued_monotonic_s=time.monotonic())
        while self.process.is_alive():
            try:
                self.jobs.put(job, timeout=.2)
                return
            except queue.Full:
                pass
        raise RuntimeError('Map/report process exited: '+str(self.process.exitcode))

    def close(self):
        deadline = time.monotonic()+30.
        sent = False
        while self.process.is_alive() and time.monotonic() < deadline:
            try:
                self.jobs.put(None, timeout=.2)
                sent = True
                break
            except queue.Full:
                pass
        if sent:
            self.process.join(max(0., deadline-time.monotonic()))
        forced = self.process.is_alive()
        if forced:
            self.process.terminate()
            self.process.join(5.)
        (self.output/'report_process_exit.json').write_text(json.dumps(dict(
            pid=self.process.pid, exitcode=self.process.exitcode, forced=forced))+'\n')
        if forced or self.process.exitcode != 0:
            self.jobs.cancel_join_thread()
        self.jobs.close()
        if not forced and self.process.exitcode == 0:
            self.jobs.join_thread()


class ProcessMapWriter:
    """Keep the existing phase-capture API; serialization runs off control."""
    def __init__(self, reporter, on_error):
        self.jobs = queue.Queue()
        self.reporter, self.on_error = reporter, on_error
        self.thread = threading.Thread(target=self.run, name='map_capture_handoff', daemon=True)
        self.thread.start()

    def submit(self, stem, bundle):
        self.jobs.put((stem, bundle))

    def run(self):
        while True:
            item = self.jobs.get()
            try:
                if item is None:
                    return
                stem, bundle = item
                self.reporter.send(dict(kind='capture', stem=str(stem), bundle=bundle))
            except Exception as error:
                self.on_error(error)
            finally:
                self.jobs.task_done()

    def close(self):
        self.jobs.put(None)
        self.jobs.join()
        self.thread.join()
