# Next steps (after the meeting with Pablo, 3 Dec 2026)

WP1, WP2 and the baseline work on `peanuts_light` and `peanuts_dark`; WP3 is about 80% done.
This file lists what comes next. Roles and file formats stay as in `README_roles.md`.

Compute available: Person 1 > Person 2 > Person 4 > Person 3.

## What Pablo asked

- **Map:** the error in the fast final part of `peanuts_light` is acceptable. If we want to improve it: try vanilla COLMAP (SIFT), COLMAP's sequential matching for videos, tune the registration thresholds (balance between precision and number of registered frames), or drop the last frames. Keep the best option and mention the others in the report.
- **Map from events:** build a map with the WP1 pipeline from E2VID images, and add it to the notebook and the report.
- **More sequences:** run the pipeline on more EDS sequences, especially harder ones (faster, darker), so the conclusions do not rest on one scene.
- **WP4:** find a failure case and show an improvement over the baseline, in accuracy or on another axis (e.g. speed). It may fail; that is fine.
- **Report:** written like a paper (introduction, related work, method, experiments). The page split is up to us. Submitting the notebook is fine.

## Next steps per person

### Person 1 — Federico (maps)
- Compare vanilla COLMAP (SIFT) with SuperPoint + LightGlue; keep the best.
- Fix or trim the fast final part of `peanuts_light` (sequential matching, thresholds, or dropping frames).
- Build the maps of the new sequences.

### Person 2 — Giorgio (data, alignment, baseline)
- Choose and download the new EDS sequences; check units, GT camera, calibration and events for each.
- Alignment and real-frame baseline on every new map.
- Map from E2VID images: SfM on Person 3's images, aligned to the GT and compared with the RGB map.

### Person 3 — Alessandro (E2VID)
- E2VID queries for every new sequence, and E2VID images of whole sequences for the event map.
- WP4 parameter study (window length, number of events, ...): configs and analysis; the localization runs are done by Person 4.
- Low-compute WP4 idea: use the previous pose to restrict retrieval to nearby map frames.

### Person 4 — Panos (WP3, evaluation)
- Finish WP3 (EI-Nexus) and run it on all sequences, with the time-window sweep (5 / 20 / 50 ms).
- Localization runs for Person 3's parameter study.
- One evaluation for everything: table and plots of baseline / WP2 / WP3 for every sequence.

## Together
- Choose the WP4 idea once the new sequences show where the pipeline fails.
- Split the report sections.
- Next meeting with Pablo when WP3 is ready, the new sequences are done and the event map exists.
