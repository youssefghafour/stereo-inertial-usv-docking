# Control/continuity update validation — 2026-12-06

- Public-export offline suite: **148 passed, 4 skipped**. See `control_update_tests.txt`.
- Three native ROS conversion-probe cases were skipped because that optional executable was unavailable. One optional Mobile WaSR-T test expected a different model-cache location. The separately executed measured-stereo/semantic qualification did load the available model and passed.
- Existing installed native feature library was used. No new public native build or clean-machine installation test was performed.
- Saved-map/semantic qualification: passed, 5,190 metric-depth pixels, 4.347 m route, 2.440 m raw clearance on its fixture. See `control_update_validation.json`.
- Shell syntax and whitespace checks passed.
- Control checks include motor bounds, actual measured steering during transition, neutral shutdown, prediction, full 3-D velocity projection, route persistence and command equivalence with VO loss toggled.
- Portable map/configuration fixtures replace movable archived-run dependencies. Runtime controller settings were not altered to make these startup tests pass.
- Earlier working-project verification: 86 focused tests and both offline qualification stages passed.
- **No Stonefish simulation was started for this publication update.** The predictive controller's live effect and long-dropout localisation accuracy remain unverified.

Commands (from an installed export workspace, with the documented dependencies):

```bash
bash scripts/test.sh
bash run_demo.sh --check-only
```

For details and mathematical-plant comparisons see [Predictive control](PREDICTIVE_CONTROL.md). Those comparisons are not live docking results.
