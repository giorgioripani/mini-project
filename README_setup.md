# Setup

`main_notebook.ipynb` is a general notebook that can be used to have an overview of the all project and to set up the environment. If more detailed information on the code are needed, it is possible to refer to the notebooks in the workpackages folders.

## Installation

1. Install [Python 3.10](https://www.python.org/downloads/) and [git](https://git-scm.com/downloads).

2. Open a terminal in the `mini-project` folder.

3. Recommended: create and activate a virtual environment.

   Windows:
   ```
   py -3.10 -m venv .venv
   .venv\Scripts\activate
   ```

   Linux/macOS:
   ```
   python3.10 -m venv .venv
   source .venv/bin/activate
   ```
4. Install libraries and neural networks weights:<br>
   It can be run again safely, because it skips what is already installed.<br>
   It can also be run from the first cell of `main_notebook.ipynb` instead that with this command line.
   the E2VID weights probably need a vpn to be downloaded, so please turn it on before running the installation.
   ```
   python files_for_main_notebook/install.py
   ```
   After the installation restart the kernel, so it can see the new libraries

## Data

1. From the same terminal, with the environment active, open the notebook:
   ```
   jupyter notebook main_notebook.ipynb
   ```
2. In section 2, write `yes` next to one sequence to download it( the default will be peanuts light and dark from the eds dataset).
Also in this case the vpn is needed to download the sequences.
3. Run the cell.

| Sequence | Download size |
|---|---|
| 00_peanuts_dark | 975 MB |
| 01_peanuts_light | 1.7 GB |
| 06_ziggy_and_fuzz | 2.6 GB |
| 07_ziggy_and_fuzz_hdr | 3.9 GB |
| 08_peanuts_running | 4.8 GB |

The files go to `data/EDS/`, and the cell can be run again safely.

## Default example

Without changing anything, "Run All" runs the notebook from top to bottom: the map is built from `01_peanuts_light`, and the whole `00_peanuts_dark` is localized in it. It can be run again: what already exists is reused. The sections below explain how to change the settings.

## Work package 1

1. Choose the sequence and the settings in `src/vamr/wp1/wp1_configs.yaml`.
2. Run the cell in section 3 of `main_notebook.ipynb`.

The 3D map appears, and the files are saved in `outputs/wp1/<map name>/`.

If the map already exists, it is only shown. To build it again, set `map.overwrite: true`.

## Work package 2

The map must already exist (section 3 of `main_notebook.ipynb`).

1. Choose the sequence, the map and the settings in `src/vamr/wp2/wp2_configs.yaml`.
2. Run the cell in section 4 of `main_notebook.ipynb`.

An E2VID image appears next to the real frame, and the files are saved in `outputs/wp2/runs/<run name>/`.

If the run already exists, only the figure is shown. To run it again, set `run.overwrite: true`: this is needed after building the map again.

## Work package 3

The WP2 run must already exist (section 4 of `main_notebook.ipynb`).

1. In `src/vamr/wp3/wp3_configs.yaml`, write the name of the WP2 run in `compare.wp2_run` and its map in `paths.map`, and choose the other settings.
2. Run the cell in section 5 of `main_notebook.ipynb`.

The keypoints of some events and map frames appear, and the files are saved in `outputs/wp3/<map name>/same_queries_as/<run name>/`. Results made with another map, WP2 run or settings are moved to its subfolder `old/`, and the window is run again.

## RGB relocalization

The map must already exist (section 3 of `main_notebook.ipynb`) and must be made from RGB frames.

1. In section 6 of `main_notebook.ipynb`, choose the sequence, the map, the seconds and the stride in `RGB_FRAMES`. Use the same sequence and map as the WP2 run.
2. Run the cell.

The number of localized frames appears, and the files are saved in `outputs/rgb/<map name>/<sequence>/`.

## Comparison

Sections 4, 5 and 6 of `main_notebook.ipynb` must already be done, with the same sequence and map.

1. Choose the WP2 run and the WP3 windows in `src/vamr/wp3/wp3_configs.yaml` (`compare.wp2_run` and `compare.wp3_windows_ms`).
2. Run the cell in section 7 of `main_notebook.ipynb`.

The graph with the errors of the three methods appears, and the files are saved in `outputs/comparison/<map name>/<run name>/`.

## Extra: map built from events

This section is skipped if `e2vid_map.enabled` is `no`, as it is by default.

Sections 4 and 5 of `main_notebook.ipynb` must already be done.

1. In `src/vamr/wp1/wp1_configs.yaml`, write `e2vid_map.enabled: yes` and the folder of the E2VID images in `e2vid_map.frames_dir`, for example `data/E2VID/01_peanuts_light_N107520` (`<sequence>_N<events per image>`). If the images are missing, they are made.
2. Run the cell in section 8 of `main_notebook.ipynb`.
3. Write `e2vid_map.enabled: no` again before building an RGB map.

The 3D map built from events appears, with a table that compares it with the RGB map. The map is saved in `outputs/wp1/<event map name>/`, and the results in `outputs/event_map/<event map name>/<run name>/`.

## Numbers and figures of the report

The numbers and figures of the report come from three scripts, not from the notebook. They need the data and the maps `01_peanuts_light`, `08_peanuts_running`, `06_ziggy_and_fuzz` and `01_peanuts_light_N107520` in `outputs/wp1/`.

```
python scripts/run_all_tests.py --plan     # only shows what would run
python scripts/run_all_tests.py --quick    # every step on a few queries
python scripts/run_all_tests.py            # the full run
python scripts/plot_results.py
python scripts/plot_failures.py
```

The full run is long. If it stops, start it again and it continues. The results are saved in `outputs/final_run/`, and the figures in `outputs/final_run/report/`.
