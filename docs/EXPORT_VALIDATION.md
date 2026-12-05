# Publication-copy validation

Validated 2026-12-05, without starting Stonefish or modifying the working project's runtime files.

- Python syntax, JSON parsing and shell syntax: passed.
- Four upstream patches checked against pinned source archives: passed; the setup tool's reverse dry-runs also passed. See `patch_validation.json` and `setup_patch_validation.json`.
- Neutral-named simulator binaries, native semantic feature library and ROS conversion probe: CMake Release build/install passed against the existing local Jazzy/Stonefish dependencies, using a temporary build/install directory.
- **118 offline tests passed**, including the actual Python-to-ROS-to-RTAB-Map camera transform conversion, semantics, map reprojection, pose interpolation, path guidance and command ownership. See `offline_tests.txt`.
- Saved-map planning / measured-stereo / Mobile WaSR-T qualification passed. It found 5,190 measured-depth pixels and a 4.347 m route on the fixture. This is an offline fixture result, not a new docking trial. See `offline_qualification.json`.
- Custom-site generation and preserved native stereo topic names passed without simulation.
- Authored file names are neutral. Externally defined ROS topics/frame IDs and upstream filenames in patch context retain their interface names.
- Downloaded source, model weights, upstream vehicle assets, build outputs, raw recordings and the instructor's scene are excluded from Git.

The dependency-fetch/build recipe has not been tested as a clean OS installation: patches were tested on pinned archives and our package was built against the installed dependencies. No new live docking success is claimed by this packaging validation.

Packaging changes fix paths and imports, replace private saved-run configuration dependencies with standalone profiles and fixtures, and serialize missing diagnostic timestamps as JSON null. Controller gains, map values, localisation algorithms and motion constraints were not tuned for publication. Original runtime files and evidence remain in the working project.
