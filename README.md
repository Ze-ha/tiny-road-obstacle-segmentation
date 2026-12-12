# Tiny Road Obstacle Segmentation Under Synthetic Weather

**Zeyu Zhang · Computer Vision Final Project**

[How I count obstacles](#how-do-i-tell-which-pixels-belong-together) · [Project structure](#project-structure) · [Experiment guide](EXPERIMENTS.md) · [Run locally](#run-locally) · [Weights](#files-and-weights)

A small obstacle can almost disappear when I shrink a dashcam image. Will the model still find it in fog or rain? I tested three ways to help it find more obstacles. I simulated weather during training, rotated the camera view and tried larger input images.

The task is **segmentation**. For each pixel, the model has to decide whether it belongs to an obstacle. I also wanted to know how many separate obstacles it found and how often it marked the background by mistake. To count obstacles, I first had to group the labeled pixels in each frame.

## How I set up the comparison

### How I split the data

I used 2,919 labeled video frames from the Small Obstacle Dataset (SOD). I [kept each video sequence in one split](data/prepare.py#L44) so neighboring frames from the same drive stayed together.

| Split | Sequences | Frames | What I used them for |
|---|---:|---:|---|
| Train | 9 | 1,932 | Fit the models |
| Validation | 4 | 496 | Compare training settings and decide how high a score needs to be to mark a pixel |
| Test | 2 | 491 | Evaluate on two unseen routes, `stadium_3` (209 frames) and `vindhya_2` (282 frames) |

### How do I tell which pixels belong together?

The **ground truth (GT)** gives the reference class for each pixel. A **mask** stores those answers in a grid aligned with the image. I [combine SOD labels 2–10](data/dataset.py#L20) into one obstacle class (`2`) and keep off-road (`0`) and road (`1`) separate. I skip pixels marked `255`. For obstacle evaluation, road and off-road both count as background.

Suppose seven pixels are labeled `2`. I know which pixels are obstacles, but I still need to decide whether I have one seven-pixel obstacle or several smaller ones. I use the following rule on the **original GT mask**, before looking at the model’s prediction.

1. Pick an ungrouped obstacle pixel. Check the four pixels that share an edge with it and the four that touch a corner.
2. Add any neighboring obstacle pixels to the same group. Repeat from each new pixel until the group stops growing.
3. That whole group is one **region**. Start again at the next ungrouped obstacle pixel.

![Seven labeled pixels form two regions. The prediction covers two of four pixels in A and one of three in B.](results/figures/regions.svg)

The bottom pixel of A touches the rest only at a corner. The eight in **8-connectivity** refers to the directions I check, not a minimum size. I keep it in A so that a thin diagonal shape stays together. No chain of obstacle pixels reaches B. The [grouping code](evaluation/metrics.py#L14) uses [SciPy’s label function](https://docs.scipy.org/doc/scipy/reference/generated/scipy.ndimage.label.html) with a 3 × 3 grid of ones. The center is the pixel being checked, leaving eight neighbors.

**A real example.** On frame `0000000359` of `stadium_3`, counting only edge contacts would give a 414-pixel region and a single pixel. Including corner contacts gives one 415-pixel region. That pixel would otherwise count as an extra tiny region. Across all 491 test frames, the two rules gave different counts in just three frames. I checked this separately to explain the counting rule.

### How small were the obstacles?

I count the pixels in each region on the original 1280 × 720 mask. This measures image area, so an object farther away can look tiny even if it is physically large. Touching objects can merge, and a gap can split one object into two regions. Each frame is counted separately, even if the same object appears again.

| Size group | Area in the original mask | Validation regions | Test regions |
|---|---:|---:|---:|
| Tiny | 1–31 pixels | 313 | 206 |
| Tiny | 32–63 pixels | 269 | 279 |
| Tiny | 64–255 pixels | 397 | 457 |
| Medium | 256–1,023 pixels | 217 | 190 |
| Large | 1,024+ pixels | 115 | 76 |
| **All sizes** | | **1,311** | **1,208** |

The first three rows make up **979 tiny regions on validation** and **942 on test**. That explains the different denominators in the two tables on slide 10. The other 266 test regions were medium or large. Tiny obstacles accounted for **78.0%** of the test regions. I kept the [size groups](evaluation/metrics.py#L35) fixed when I changed the input width or weather.

[Count the test regions](experiments/01_dataset.py) · [View the test counts](results/tables/dataset.csv)

### How I changed visibility

I borrowed the idea of comparing the same scene under different conditions from the ACDC driving dataset. I used **Albumentations**, a Python library for changing training images, to [simulate rain, fog, snow and low light](data/weather.py#L39) on SOD. An augmentation is a change I make to the image. Each version is a **view** of the same frame. For the severity study I used four conditions at three strengths (light, medium and strong). Including the original gave me 13 views per frame. Slide 11 calls low light “reduced contrast” because I darkened the image and reduced its contrast together.

Weather changes visibility while keeping the labels in place. A [camera roll](results/figures/rotation.png) moves the pixels, so I [rotate the image and its mask together](data/transforms.py#L63).

![One SOD frame under four medium weather conditions and a separate depth-based fog simulation](results/figures/weather.png)

I also tried [depth-based fog](experiments/09_depth_fog.py). The LiDAR sensor provides distance readings aligned with image pixels. I used them to make distant parts of the scene fade more strongly. This extra view is separate from the 13 above.

### Which models I compared

**SegFormer-B0** is my main model. Its encoder looks for patterns at four levels of detail. Its decoder combines them to predict a class for each pixel. I started with a model already trained on Cityscapes and continued training it on SOD. That is **fine-tuning (FT)**. The model learns numerical parameters called **weights**. I save them in a **checkpoint** so I can test the model later or continue training.

I needed a way to tell the model which mistakes mattered during training. The **loss** measures those errors. [Weighted cross-entropy](training/losses.py#L9) makes errors on rare obstacle pixels cost more. The Dice score measures how well the predicted and labeled obstacle masks overlap. I added half of the Dice loss (one minus that score) to the weighted cross-entropy.

I used two other approaches as **baselines**, or points of comparison.

- **Random Forest (RF)** uses color, edges, texture and pixel position. Each of 32 decision trees votes on whether a pixel belongs to an obstacle.
- **[RbA](https://github.com/NazirNayal8/RbA) (Rejected by All)** asks which pixels the model’s familiar classes fail to explain. The weaker their support, the higher the pixel’s **anomaly score**. A high score flags a possible obstacle.

### What does DetSeg-R + RbA mean?

I wanted to know whether location information could help RbA. I compared the same pretrained RbA model on its own (`rba`) and with [DetSeg-R](https://github.com/huachao0124/DetSeg-official) refinement (`detseg_rba`). The slides call the combined method **DetSeg-R + RbA**.

Both parts see the same image. RbA produces a grid of pixel scores. DetSeg-R finds rectangles, or **bounding boxes**, around possible objects. I [add one point](models/detseg.py#L31) to each pixel inside a box. Overlapping boxes give the pixel the same single boost. A pixel still has to pass the final score cutoff to enter the predicted mask. The boxes never define the GT regions.

The [six RbA fine-tuning runs](experiments/07_rba.py#L10) are a separate comparison. They change how RbA learns from SOD and use no DetSeg-R boxes.

### Model sources and changes for SOD

| Model | What I used | What I changed or tested |
|---|---|---|
| [Random Forest](models/random_forest.py#L12) | OpenCV RTrees and the pixel features from the original project file `baselines.py` | I sampled SOD pixels, trained two forests and compared majority voting with a calibrated cutoff. |
| [SegFormer-B0](models/segformer.py#L14) | Hugging Face Transformers and [NVIDIA's Cityscapes checkpoint](https://huggingface.co/nvidia/segformer-b0-finetuned-cityscapes-1024-1024) | I replaced the classifier with three SOD classes and compared training and test resolutions. |
| [RbA](models/rba.py#L86) | The [authors' released weights](https://github.com/NazirNayal8/RbA/releases/tag/model-weights) converted by the original project's `rba_port.py` | I adapted the Mask2Former network to load those weights. In six SOD runs I updated only the output layers that predict classes and masks. |
| [DetSeg-R + RbA](models/detseg.py#L31) | The [official detector](https://github.com/huachao0124/DetSeg-official) and its pretrained weights, called through `detseg_boxes.py` in the parent project | I reused the saved boxes and compared RbA scores with and without the box adjustment. I did not train the detector. |

The official DetSeg code stays in `models/DetSeg-official/` in the parent project. The RbA weight conversion record is in `checkpoints/rba/pretrained/provenance.json`. The training and evaluation scripts in this folder adapt the earlier SOD experiments.

## What counted as a hit?

### First decide which pixels to mark

The **predicted mask** records the model’s decisions. For SegFormer, the simplest rule is **argmax**, which picks the class with the highest score. I [subtract the stronger background score from the obstacle score](evaluation/predict.py#L54). A positive difference marks an obstacle. For RF, majority voting means more than half of the trees vote for an obstacle.

I also tested stricter or looser score cutoffs. A **false positive** is a background pixel marked as an obstacle. **FP/M** counts these errors per million valid pixels, excluding ignored labels. To compare models at a similar error budget, I [choose a cutoff on validation data](evaluation/threshold.py#L9). This is **calibration**. Only scores strictly above that cutoff count as predicted obstacle pixels. Each model and test width gets its own cutoff. I then keep the weights and cutoff fixed across test conditions.

| Rule in the tables | Validation target | Where I used it |
|---|---|---|
| `clear50` | At most 50 FP/M on clear frames | Main comparisons |
| `rain100` | At most 100 FP/M in medium rain | Weather and rotation comparison on slide 10 (right) and its depth-fog follow-up |

### Then check each labeled region

For each GT region I divide the number of correctly marked pixels by its area. This fraction is **coverage**. I count a **hit** at 50% coverage or higher. The 50 in `clear50` limits false positives on validation images. The 50% here measures how much of one region the prediction covers.

In the [seven-pixel example](results/figures/regions.svg), A is a hit (2/4) and B is a miss (1/3). Both are tiny, so **tiny recall** is 1 hit out of 2 regions, or 50%. Counting 3 correct pixels out of 7 would answer a different question. [Check the example in code](tests/test_metrics.py#L28).

A model could cover every obstacle simply by marking the whole road. I therefore also report FP/M and **intersection over union (IoU)**. The intersection counts pixels shared by the prediction and GT. The union counts pixels in either mask, counting shared pixels once. In the [slide 9 example](tests/test_metrics.py#L14), 10 of 20 obstacle pixels are covered and 5 background pixels are marked by mistake. That is a hit, but IoU is only 10 / (20 + 5) = **40%**.

| Measurement | What I count | Code in [evaluation/metrics.py](evaluation/metrics.py) |
|---|---|---|
| Area | Pixels in one labeled region | [`regions()`](evaluation/metrics.py#L14) |
| Hit | At least half of that region covered | [`2 * overlap >= areas`](evaluation/metrics.py#L31) |
| Tiny recall | Tiny hits divided by all tiny regions | [`summary()`](evaluation/metrics.py#L54) |
| FP/M | False positive pixels per million valid pixels | [`summary()`](evaluation/metrics.py#L55) |
| Obstacle IoU | Total intersection divided by total union across all sizes | [`summary()`](evaluation/metrics.py#L52) |

## What I found

### Did rotation and weather augmentation help?

One **epoch** is a pass through the training frames. A **batch** is the group of frames used for one model update. I ran two four-epoch comparisons at 640 × 360. In the [batch-8 validation pilot](results/tables/pilot_val.csv), rotation alone found the most tiny regions (250/979). Weather alone found the fewest (143/979) but also produced the fewest false positives (75.6 FP/M). All four models used argmax.

In the [batch-4 test pilot](experiments/03_augmentation.py#L19), both models trained with weather. Only one also used rotation, giving each frame a 50% chance of a roll up to 7° in either direction. Adding rotation to weather training increased tiny hits and reduced false positives in all five test conditions. In [medium rain](results/tables/pilot_test.csv), hits rose from **37 to 84** while FP/M fell from **404.1 to 172.9**.

I [kept rotation](experiments/04_weather.py#L9) in both [32-epoch runs](results/tables/weather.csv) to isolate the effect of weather training. With [mixed training](data/weather.py#L91), each frame appears once in each of four conditions over four epochs (clear, rain, fog and low light). Snow appeared only at test time in this comparison. To keep small details visible, I averaged scores from the whole frame and four overlapping close-ups (crops). Training on clear images worked better on clear test frames (106 vs. 73 hits). Weather training helped in strong rain (29 vs. 8) and medium snow (7 vs. 1). Both models found 55 in medium rain. In strong low light, weather training raised hits from 64 to 97.

[Medium fog](results/tables/fog.csv) showed why obstacle size mattered. Weather training raised hits from 0 to 1 for tiny regions, 0 to 22 for medium regions and 7 to 36 for large regions. Only **one of the 52 extra hits** was tiny.

### Did resolution matter more during training or testing?

Training width controls how much detail the model learns from. Test width controls how much it sees when making a prediction (inference). I [trained one model for 20 epochs](experiments/05_resolution.py#L9) at width 640 with weather and rotation. From that checkpoint, I trained three copies for eight more epochs on clear images without rotation. Each copy used a different width in the [same training loop](training/train.py#L74). In the plot, `ft640` means those eight extra epochs used 640-pixel-wide images. The horizontal axis shows the [width used at test time](experiments/05_resolution.py#L28).

![Tiny hits at three test widths for the base model and three fine-tuned models](results/figures/resolution.png)

All four models found the most tiny obstacles at test width 1280. For the base model, increasing test width from 640 to 1280 raised recall from 34/942 (3.6%) to 177/942 (18.8%). At test width 1280, the model fine-tuned at 640 found **280 of 942** tiny regions (29.7%). Fine-tuning at 1280 gave the highest IoU (43.7%) and lowest FP/M (142.4) among the B0 rows on slide 15. [See all 12 combinations](results/tables/resolution.csv).

### What did a stricter mask rule cost?

I [compared both rules on the same scores](experiments/06_depth.py#L15) using `ft960` at test width 1280. To define near, middle and far, I ranked each region’s median LiDAR reading against all valid readings in that frame and split the ranks into thirds. The calibrated rule cut false positives by about **42%**, but it missed 13 more near-range regions. The [depth groups](evaluation/depth.py#L6) include all sizes, with 821 regions excluded from this comparison because they had no depth reading.

| Mask rule | Near / 101 | Middle / 132 | Far / 154 | Test FP/M |
|---|---:|---:|---:|---:|
| Argmax | 83 (82.2%) | 64 (48.5%) | 47 (30.5%) | 390.8 |
| Calibrated | 70 (69.3%) | 53 (40.2%) | 38 (24.7%) | 225.4 |

The [recorded scores](results/tables/depth.csv) also show why a validation target of 50 FP/M does not guarantee that rate on unseen routes.

### How did the other models compare?

On [clear frames](results/tables/clear.csv), the forest trained on originals found 286 tiny regions with majority voting, but produced 7,932.7 FP/M. At `clear50`, neither forest found a tiny region. Adding DetSeg-R boxes to pretrained RbA raised large-region hits from 0 to 11. Both methods found zero tiny regions, and FP/M rose from 14.0 to 255.8. Of the six tuned RbA models, training on clear images with random scaling worked best for tiny hits (168/942).

In the [medium-weather comparison](results/tables/medium.csv), the B0 model fine-tuned at 640 found 238 tiny regions in rain and 290 in low light. In medium fog, the best SegFormer and RbA runs each found only 6 of 942 tiny regions. Each cell reports **tiny hits / test FP/M**. The table includes different input widths and calibration targets, so the hit counts alone do not give a fair ranking.

## Limitations and next steps

I simulated weather on two held-out routes, so I still need to check whether these findings carry over to real fog and snow. I would compare models on those recordings at similar false-positive rates.

The distance analysis also has limited coverage. Only 387 of 1,208 regions had a valid LiDAR return. The near, middle and far groups describe relative depth within a frame, and the remaining 821 regions have unknown depth.

## Explore the project

The [experiment guide](EXPERIMENTS.md) connects each slide to its script, training settings and results. The [table builder](visualization/tables.py#L119) checks the later B0 weather runs against the final comparison. The [clear](results/tables/clear.csv) and [medium-weather](results/tables/medium.csv) tables include the original server results and can be read without model weights.

![Project workflow from sequence split to evaluation](workflow.png)

## Project structure

Start in [experiments/](experiments/) to see what I changed in each comparison. Follow the imports into the other folders to see how I trained the models and measured the results. The [experiment guide](EXPERIMENTS.md) lists the settings for each slide.

```text
final_project/
├── README.md                Research questions, findings and setup
├── EXPERIMENTS.md           Slide numbers, model names and run commands
├── workflow.png             Overview of the study
├── workflow.svg             Editable vector version of the diagram
├── requirements.txt         Python dependencies
├── config.py                Paths, seed, weather conditions and saved model names
├── .gitignore               Files excluded from Git, including large weights
│
├── experiments/             Choose the comparison to run
│   ├── 01_dataset.py        Count frames and obstacles by size and depth
│   ├── 02_baselines.py      Compare forest votes and RbA with or without boxes
│   ├── 03_augmentation.py   Run both four-epoch pilots and the loss controls
│   ├── 04_weather.py        Compare two 32-epoch models across 13 views
│   ├── 05_resolution.py     Test four B0 checkpoints at three input widths
│   ├── 06_depth.py          Compare two mask rules using the same depth groups
│   ├── 07_rba.py            Select one of six RbA fine-tuning settings
│   ├── 08_benchmark.py      Collect test scores or rerun the 1280-wide B0 cases
│   └── 09_depth_fog.py      Test both pilot models in depth-dependent fog
│
├── data/                    Prepare matching images, labels and LiDAR readings
│   ├── prepare.py           Index the SOD zip and check for split overlap
│   ├── dataset.py           Load frames and merge obstacle labels into one class
│   ├── weather.py           Simulate weather and schedule training views
│   └── transforms.py        Resize, rotate or scale RGB and masks together
│
├── models/                  Load or fit each model
│   ├── random_forest.py     Extract ten features, fit trees and count votes
│   ├── segformer.py         Load B0 and set up the three-class prediction head
│   ├── rba.py               Score unfamiliar pixels and fine-tune two heads
│   └── detseg.py            Read or generate boxes and adjust RbA scores
│
├── training/                Train SegFormer and define the neural network losses
│   ├── train.py             Build batches, update B0 weights and save each run
│   └── losses.py            Compute B0 cross-entropy and Dice or RbA hinge loss
│
├── evaluation/              Turn model scores into comparable measurements
│   ├── predict.py           Run full images or crops and restore native scores
│   ├── threshold.py         Pick a cutoff from validation background scores
│   ├── metrics.py           Count region hits and calculate recall, FP/M and IoU
│   └── depth.py             Group regions by relative LiDAR depth within a frame
│
├── visualization/           Make examples, plots and presentation tables
│   ├── examples.py          Show weather, rotated masks and a prediction overlay
│   ├── plots.py             Plot tiny hits by test width and loss by epoch
│   └── tables.py            Rebuild the slide CSVs from archived experiment logs
│
├── tests/                   Check the data pipeline and scoring rules
│   ├── test_data.py         Check splits, label alignment and weather sampling
│   └── test_metrics.py      Check hit boundaries, ignored pixels and table sizes
│
├── checkpoints/             Pretrained and fine-tuned weights, grouped below
└── results/                 Inspect the output without rerunning training
    ├── manifest.csv         One row per labeled frame with its split and paths
    ├── runs/                Scores and cutoffs from individual local evaluations
    ├── tables/              Reported CSVs and a separate summary of new tests
    ├── figures/             Region diagram, comparison images, overlays and curves
    └── predictions/         Raw predicted masks and any regenerated DetSeg boxes
```

### Where did the figures and tables come from?

For slide 13, [05_resolution.py](experiments/05_resolution.py) defines which models and widths to test. [tables.py](visualization/tables.py) reads the original evaluation logs, selects the rows already scored with each model and width’s own validation cutoff, and writes the [12 recorded rows](results/tables/resolution.csv). [plots.py](visualization/plots.py) reads those rows to draw the [resolution chart](results/figures/resolution.png).

| I want to see… | Open this file | Example output |
|---|---|---|
| How the mask follows a camera roll | [examples.py](visualization/examples.py) | [RGB and ground truth before and after rotation](results/figures/rotation.png) |
| How training loss changed over 32 epochs | [plots.py](visualization/plots.py) | [Loss curves](results/figures/loss.png) |
| The numbers reported on slides 15 and 16 | [tables.py](visualization/tables.py) | [Clear](results/tables/clear.csv) and [medium weather](results/tables/medium.csv) |
| Scores from my latest local tests | [08_benchmark.py](experiments/08_benchmark.py) | [New test summary](results/tables/new_runs.csv) |

Rebuilding the slide tables reads saved records and runs no models. To collect fresh clear and medium-weather scores, run an experiment with `--evaluate`, then run `python -m experiments.08_benchmark`. This keeps new measurements separate from the numbers in the presentation.

## Run locally

Use Python 3.11 and run commands from this folder. Start by printing a plan. Training only starts with `--train`.

```bash
python -m experiments.03_augmentation
python -m experiments.05_resolution
python -m experiments.08_benchmark
```

For a new environment, install a matching PyTorch and torchvision pair for your hardware, then run `python -m pip install -r requirements.txt`. The original GPU runs used PyTorch 2.5.1. RbA training needs CUDA with BF16. The optional DetSeg box generator uses its own environment.

On this Windows machine I can reuse the existing two environments in one PowerShell session. The CPU environment supplies OpenCV and Albumentations. Run this from `final_project`.

```powershell
$env:PYTHONPATH = (Resolve-Path '..\.venv\Lib\site-packages').Path
$python = '..\.venv-gpu\Scripts\python.exe'
& $python -m unittest discover -s tests
& $python -m experiments.01_dataset
& $python -m experiments.03_augmentation --model clean_b8 --evaluate
```

With a single environment the commands are the same with `python` in place of `& $python`.

| Task | Command |
|---|---|
| Check 2,919 image, mask and depth pairs | `python -m experiments.01_dataset` |
| Preview weather and paired rotation | `python -m visualization.examples` |
| Train only the four-epoch weather pilot | `python -m experiments.03_augmentation --model weather_b4 --train` |
| Compare the two mask rules | `python -m experiments.06_depth --evaluate` |
| Draw resolution and archived loss curves | `python -m visualization.plots` |
| Save a sample prediction from the archived slide 14 model | `python -m visualization.examples --predict` |
| Collect new test scores in a separate table | `python -m experiments.08_benchmark` |
| Rebuild the reported tables from the original logs | `python -m experiments.08_benchmark --rebuild` |

## Files and weights

The [checkpoints folder](checkpoints/) holds weights on the training machine. This GitHub repository includes only the checksum list. The SOD dataset and model weights must be supplied separately. The six fine-tuned RbA runs are listed separately below. Keep this folder when copying the project. Git ignores the large model files. [SHA256SUMS](checkpoints/SHA256SUMS) lists the 62 files copied from the original experiments.

| Folder under `checkpoints/` | Contents |
|---|---|
| `cityscapes/` | Starting weights for SegFormer-B0 |
| `pilot/` | Six four-epoch models and two loss controls |
| `weather/` | Both 32-epoch models |
| `resolution/` | The 20-epoch base and three fine-tuned models |
| `random_forest/` | Both trained forests |
| `rba/pretrained/` | Converted RbA weights, model configuration and source record |
| `detseg/` | Detector, BERT and saved validation and test boxes |

New B0 and forest runs go to `checkpoints/new/` and take priority during evaluation. Scores go to `results/runs/`. A dash in a recorded table means the value was unavailable.

The SOD zip stays at `data/small_obs_dataset.zip` in the parent project. If you move this folder, set `SOD_PROJECT` to the original project root. Rebuilding archived tables requires its logs and output files. Regenerating DetSeg boxes also requires its official code, helper and cached views.

The six RbA head files are on the training server. For example, put run 15 in `checkpoints/rba/rba15/heads.safetensors`. Repeat for runs 13–18 as needed. The recorded comparisons work without these files.
