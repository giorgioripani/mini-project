# Relocalizing an Event Camera in a Map Built from Ordinary Images

Mini-project of the course Vision Algorithms for Mobile Robotics (ETH Zurich / University of Zurich), autumn 2026.

Federico Alessandrini, Panagiotis Michailidis, Giorgio Ripani, Alessandro Turchetta. Supervisor: Pablo Speciale.

We build a 3D map from the images of a standard camera, and then find the position and orientation of an event camera in it. We compare two methods with a standard RGB pipeline: E2VID, which reconstructs images from the events, and EI-Nexus, which extracts features directly from the events. The full description and the results are in the [report](report.pdf).


## Setup

`main_notebook.ipynb` is a general notebook that can be used to have an overview of the whole project and to set up the environment. If more detailed information on the code is needed, it is possible to refer to the readmes and notebooks in the work package folders. The complete run of the main_notebook with a GPU takes more or less 50 minutes. The notebook looks by default for a GPU and uses CUDA if it finds one.

## Installation

1. Install [Python 3.10](https://www.python.org/downloads/) and [git](https://git-scm.com/downloads).

2. Download the project with `git clone`, or unzip it, and open a terminal in the `mini-project` folder. All the commands of the readmes must be run from this folder.

3. Recommended: create and activate a virtual environment.

   Windows:
   ```
   py -3.10 -m venv .venv
   .venv\Scripts\activate
   ```
   If PowerShell blocks the activation, run `Set-ExecutionPolicy -Scope Process RemoteSigned` and activate it again.

   Linux/macOS:
   ```
   python3.10 -m venv .venv
   source .venv/bin/activate
   ```

4. Install libraries and neural network weights:<br>
   It can be run again safely, because it skips what is already installed.<br>
   It can also be run from the first cell of `main_notebook.ipynb` instead of with this command line.<br>
   The E2VID weights probably need a VPN to be downloaded, so please turn it on before running the installation.
   ```
   python files_for_main_notebook/install.py
   ```
   If you ran it from the notebook, restart the kernel after the installation, so it can see the new libraries.

## Data

1. From the same terminal, with the environment active, open the notebook:
   ```
   jupyter notebook main_notebook.ipynb
   ```
2. In section 2, write `yes` next to one sequence to download it (the default is peanuts light and dark from the EDS dataset).
Also in this case the VPN is needed to download the sequences.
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

If the map already exists, it is only shown. To build it again, set `map.overwrite: true` in `src/vamr/wp1/wp1_configs.yaml`.

## Optional: map built from events

Section 3b of `main_notebook.ipynb` builds a map from the E2VID images of a sequence instead of its RGB frames. It is skipped by default.

1. In section 3b, write the sequence in `EVENT_MAP`, for example `01_peanuts_light`, and the events per image in `window_size`.
2. Run the cell. It can take long.

The 3D map appears, with its name: `<sequence>_N<window_size>`. The images are saved in `data/E2VID/<map name>/`, and the map in `outputs/wp1/<map name>/`. If the map already exists, it is only shown. To build it again, write `overwrite: yes`.

To use this map in sections 4 to 7:

1. In `src/vamr/wp2/wp2_configs.yaml`, write the name of the map in `paths.map` and a new `run.name`.
2. In `src/vamr/wp3/wp3_configs.yaml`, write the name of the map in `paths.map` and the new `run.name` in `compare.wp2_run`.
3. In section 6, write the name of the map in `map` of `RGB_FRAMES`.
4. Run the cells of sections 4 to 7.

## Work package 2

For this step one map must already exist (section 3 of `main_notebook.ipynb`), otherwise there would be nothing to relocalize into.

1. Choose the sequence, the map and the settings in `src/vamr/wp2/wp2_configs.yaml`.
2. Run the cell in section 4 of `main_notebook.ipynb`.

An E2VID image appears next to the real frame, and the files are saved in `outputs/wp2/runs/<run name>/`.


## Work package 3

The WP2 run must already exist (section 4 of `main_notebook.ipynb`), since WP3 uses the times of the queries of WP2 to make its queries at the same exact time in order to have a fair comparison between the two.

1. In `src/vamr/wp3/wp3_configs.yaml`, write the name of the WP2 run in `compare.wp2_run` and the same map used by WP2 in `paths.map`, and choose the other settings.
2. Run the cell in section 5 of `main_notebook.ipynb`.

The keypoints of some events and map frames appear, and the files are saved in `outputs/wp3/<map name>/same_queries_as/<run name>/`.

## RGB relocalization

The map must already exist (section 3 or 3b of `main_notebook.ipynb`) to have something to relocalize into.

1. In section 6 of `main_notebook.ipynb`, choose the sequence, the map, the seconds and the stride in `RGB_FRAMES`. Use the same sequence and map as in WP2 and WP3.
2. Run the cell.

The number of localized frames appears, and the files are saved in `outputs/rgb/<map name>/<sequence>/`.

## Comparison

Sections 4, 5 and 6 of `main_notebook.ipynb` must already be done, with the same sequence and map.

1. If you have just run sections 4, 5 and 6, there is nothing to change. To compare another run, write its name in `compare.wp2_run`, its event windows in `compare.wp3_windows_ms` (in milliseconds, for example `[50]`) and its map in `paths.map` of `src/vamr/wp3/wp3_configs.yaml`, and run section 6 with the same sequence and map.
2. Run the cell in section 7 of `main_notebook.ipynb`.

The graph with the errors of the three methods appears, and the files are saved in `outputs/comparison/<map name>/<run name>/`.

## Numbers and figures of the report

The numbers and figures of the report come from three scripts, not from the notebook. They need the data and the maps `01_peanuts_light`, `08_peanuts_running`, `06_ziggy_and_fuzz` and `01_peanuts_light_N107520` in `outputs/wp1/`.

To build the maps, run section 3 of `main_notebook.ipynb` three times, with `map.sequence` set to `01_peanuts_light`, `08_peanuts_running` and `06_ziggy_and_fuzz` in `src/vamr/wp1/wp1_configs.yaml`. Then run section 3b with `sequence: 01_peanuts_light` and `window_size: 107520`.

The numbers and figures can then be obtained again with the following commands, in this order:

```
python scripts/run_all_tests.py --plan     # only shows what would run
python scripts/run_all_tests.py --quick    # every step on a few queries
python scripts/run_all_tests.py            # the full run
python scripts/plot_results.py             # tables and figures, needs the full run
python scripts/plot_failures.py            # failure examples, after plot_results.py
```

All five sequences of the section "Data" are needed. The full run is long: if it stops, start it again and it continues. It uses about 6-8 GB of disk space in `outputs/final_run/`.

The figures are saved in `outputs/final_run/report/`.
