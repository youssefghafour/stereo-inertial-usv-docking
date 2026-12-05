# Selected recorded comparisons

These files are copied from existing `validation/0` runs, not new tests performed
during publication. Personal absolute paths were redacted; numeric measurements
were preserved. Full raw recordings and per-generation history stay in the original
workspace. A terminal phase label alone does not establish success.

| Run | Last saved phase | Completed goal HOLD | Recorded HOLD (s) |
| --- | --- | --- | --- |
| [waves_0_f2m_2000_goal7m](waves_0_f2m_2000_goal7m/full_docking_summary.json) | GOAL_HOLD | Yes | 10.0 |
| [waves_25_f2m_2000](waves_25_f2m_2000/full_docking_summary.json) | GOAL_HOLD | Not demonstrated | 0.0 |
| [waves_25_f2m_5000_goal7m](waves_25_f2m_5000_goal7m/full_docking_summary.json) | GOAL_HOLD | Not demonstrated | 0.0 |
| [waves_50_f2m_2000_goal7m](waves_50_f2m_2000_goal7m/full_docking_summary.json) | INTERNAL_DOCKING | Not demonstrated | 0.0 |
| [waves_50_f2m_5000_goal7m](waves_50_f2m_5000_goal7m/full_docking_summary.json) | INTERNAL_DOCKING | Not demonstrated | 0.0 |
| [waves_75_f2m_2000_goal7m](waves_75_f2m_2000_goal7m/full_docking_summary.json) | ENTRY_MAPPING | Not demonstrated | 0.0 |

The calm-water run recorded final controller goal errors of **4.67 cm position**
and **0.176° heading**, speed **0.0063 m/s**, and **10 seconds HOLD**. Its separate
evaluator recorded 16.76 m travelled and zero MainPier contact messages. These
goal errors are relative to the estimated map goal; they are not a measured
SLAM-versus-truth accuracy result. Other-body contact was not established.

The wave runs are incomplete/failed results. Some were manually interrupted and
have partial summaries. In particular, the last 75% controller summary and later
map-generation phase labels are not necessarily simultaneous. Do not infer a
successful entry or localisation accuracy from map appearance alone.

An absent metric is unavailable, not zero. A PNG restored from saved numeric
map data is a visualisation of that data, not a new run. Unknown remains grey,
free white, occupied black. Wave labels are simulator settings, not metre heights.

Two truncated 75% final JSON sidecars are retained as `.partial.txt`; their NPZ grids and later saved-generation figures remain available.
