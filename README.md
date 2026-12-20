# MuJoCo finger scraping

A three-link finger with a fixed base and three hinge joints. Compare independent joint position control with a single flexor tendon and passive joint springs. The two experiments separate free-air bending from sliding contact with a flat surface.

[한국어 실험 안내](docs/experiments-ko.md) · [Air settings](finger_air/config.json) · [Contact settings](finger_scrape/config.json) · [Reproduction script](verify.py)

![Single-tendon finger touching the floor in MuJoCo](docs/figures/profile.png)

*MuJoCo render of the reference tendon run at 2.8 s. Cyan, blue and purple mark the three joints from base to tip. The orange line connects the tendon guides.*

## Reproduce the experiments

Tested with Python 3.13 and MuJoCo 4.2.0. The STL assets and four MJCF models are included. The headless numerical runs do not need a display, CAD software or FFmpeg.

```sh
git clone https://github.com/leo11dk/mujoco-finger-scraping.git
cd mujoco-finger-scraping
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python verify.py
```

The last command runs both default batches followed by 14 tests. It regenerates the XML models and local output files. Run it before the contact tests or visualizations, which read the generated data. Keep custom measurements in a separate directory.

| Experiment | Independent inputs | Single tendon | Summary after running |
|---|---|---|---|
| [Free-air bending](finger_air) | Three 35° targets | Reference and one softer joint at a time | `finger_air/output/hold.csv` |
| [Floor scraping](finger_scrape) | Joint targets computed from a path along the floor | Reference and six single-joint stiffness changes | `finger_scrape/output/summary.csv` |

## Use the native viewer

On macOS and Linux, use the launch scripts from the project root. On macOS they select MuJoCo's `mjpython` runner. For other platforms, run `python finger_scrape/run.py --mode tendon` from an activated environment with a display.

```sh
./finger_air/launch.sh --mode tendon
./finger_scrape/launch.sh --mode rigid
./finger_scrape/launch.sh --mode tendon --k 0.18 0.09 0.18 --height 70 --mu 0.30
```

Press **Enter** to hold the input or restart the cycle. Press **K** to cycle spring presets on the tendon model. Expand **Control** to edit the drive and individual joint stiffnesses. The three live stiffness sliders exert zero torque. The exported tendon model has exactly one actuator.

## Run one condition or regenerate figures

```sh
python finger_scrape/run.py --batch --k 0.18 0.09 0.18 --peak 24 --mu 0.30 --height 70
python finger_scrape/checks.py
python finger_scrape/run.py --charts
python finger_scrape/run.py --video
python finger_air/run.py --video
python snapshot.py
```

Custom cases go to `finger_scrape/output/custom/`. The default sweep writes 200 Hz CSV samples and full-rate NPZ trajectories for contact. `checks.py` evaluates the base height and integration step independently. Video export requires FFmpeg with libx264 and working OpenGL. Plots and movies use Korean captions. On systems without Apple SD Gothic Neo, set `FINGER_FONT` to a Korean font file. The figure layouts and regression checks assume the shipped defaults.

## What to measure

The hand has 45, 30 and 25 mm links. Set the nominal joint springs to 0.18 N·m/rad each and change one to 0.09 or 0.36 while keeping the 24 mm pull command. During the forward stroke the analysis counts samples with normal force at least 0.02 N. The displacement of a marker on the distal link and the accumulated sliding of the loaded pad are separate quantities. The [measurement notes](docs/experiments-ko.md) explain the distinction.

The independent controller follows a prescribed path, whereas the tendon receives a displacement command. Compare stiffness effects within the tendon sweep. This is a simulation study with assumed masses, friction and spring constants. Hardware parameters and motor efficiency have not been identified.

## Project layout

- `assets/` contains shared binary STL meshes, in millimetres, expressed in the corresponding link frames.
- Each experiment has a configuration, an MJCF builder, a native viewer, batch code and tests.
- `finger_scrape/motion.py` constructs the prescribed path. `finger_scrape/experiment.py` extracts the contact reaction and slip.
- Generated logs, media and virtual environments stay local. The included profile figure is reproducible with `snapshot.py` after a default contact run.
