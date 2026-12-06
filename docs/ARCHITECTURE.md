# Current pipeline

1. The generated custom-site scene and upstream Selene vehicle run in Stonefish.
   GPS/IMU drive the coarse approach; mapping activates at 15 m. GPS guidance
   ends and initial target selection opens at 7 m from the coarse GPS reference.
2. Native left/right colour images and CameraInfo are synchronised by source
   stamp. The run profile uses 1920×1440 at 20 Hz, baseline 0.12 m, and camera
   mounting 0.23 m above the vehicle datum; the earlier 640×480 profile is retained.
3. Mobile WaSR-T masks water and sky. Native RTAB-Map features are excluded by
   semantics without painting artificial image edges. Stereo supplies metric
   depth. A water mask alone is not treated as observed free space.
4. RTAB-Map F2M visual odometry, IMU and a separate EKF supply the navigation-facing
   `/localization/odometry`. The camera-to-base transform is applied once. The
   architecture is stereo-inertial odometry/mapping, not tightly coupled VIO with
   IMU bias estimation. Unstable IMU-constrained bundle adjustment stays disabled.
5. Observations are projected with capture-time interpolated estimated poses.
   Occupancy retains unknown/free/occupied states; pose-graph updates rebuild
   historical observations through their keyframe anchors where enabled.
6. The RF-DETR post model identifies individual structures. Pairs are projected
   into the observed map, checked geometrically and locked as a persistent entrance.
   The stored entrance survives temporary disappearance from the camera.
7. One complete observed-map route is locked through approach and entry. Independent
   drive publication uses two-second predictive cross-track control and fixed
   diagonal thruster steering, with the existing force/PWM limits. Prediction uses
   recent motion and model residuals, not wave hydrodynamics. During VO loss, fresh
   EKF poses can use the last map correction; this provides command continuity,
   not guaranteed localisation accuracy. Sway/yaw and bounded signed motion are
   available; earlier car-like planning modules remain unchanged.
8. A separate evaluator records Stonefish truth and contacts. It does not publish
   navigation pose or TF. GPS initial anchoring/overlap is distinct from SLAM pose
   estimation after the handoff.

## Repository layout

- `launch/`: neutral-named custom-site and Stereo/IMU launch files.
- `tools/`, `src/`: authored perception, mapping, localisation, geometry, evaluator
  and simulator integration utilities.
- `experiments/wave_docking_recovery_50/`: current matrix runner and path controller.
  Its historical directory name does not force 50% waves; the wrapper selects waves.
- `experiments/wave_docking/baseline/`: frozen **project-authored** inherited modules,
  retained because the current implementation imports them. They are not third-party
  source. Older `mock` class/file/phase names reflect development history; the public
  runner launches real Stereo/IMU localisation, not MockSlamProvider.
- `patches/`: our diffs against linked upstream revisions, applied at setup.
- `results/`: selected preserved comparison evidence; raw bags/databases are omitted.

The original export changed packaging, filenames and dependency paths. The map metadata
serializer also writes unavailable/nonfinite diagnostic timestamps as JSON null,
so a missing entry timestamp cannot truncate PNG sidecar generation. It does not
alter map cells, pose estimates or motion settings. Previously saved evidence is
not rewritten in the working project. The later controller/continuity update is
documented separately in [Predictive control](PREDICTIVE_CONTROL.md), including
its offline-only qualification and remaining tracking-loss limitation.
