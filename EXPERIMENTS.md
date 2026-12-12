# From slides to runs

Slides 1–6 ask how visibility affects small obstacles and motivate the baselines. Slides 7–9 define the models, split and metrics. Slides 10–16 contain the comparisons below. Slide 17 summarizes them.

The E numbers below label questions, so two entries can use the same trained model. An **epoch** is one pass over the training frames. A **batch** is the group used for one update. A **checkpoint** stores the weights from a run. A **view** is one version of a frame, such as medium rain. For the counting rule, see the [illustrated example](README.md#how-do-i-tell-which-pixels-belong-together).

In the tables, **RF** means Random Forest, **B0** means SegFormer-B0 and **FT** means fine-tuning, or continuing to train an existing model. E04 and E17 are supporting experiments. The talk mentions them without a separate results table.

| ID | Slides | Script | What changes | Recorded results |
|---|---|---|---|---|
| E01 | 8 | [01_dataset](experiments/01_dataset.py) | Count regions at the original image size and check depth coverage | [Counts](results/tables/dataset.csv) |
| E02 | 7, 15 | [02_baselines](experiments/02_baselines.py) | Two forests, each with majority and calibrated voting | [Clear](results/tables/clear.csv) |
| E03 | 6–7, 15–16 | [02_baselines](experiments/02_baselines.py) | RbA vs. DetSeg-R + RbA | [Medium](results/tables/medium.csv) |
| E04 | 4, 7 | [03_augmentation](experiments/03_augmentation.py) | Cross-entropy (CE), weighted CE and added Dice loss | [Loss controls](results/tables/loss.csv) |
| E05 | 10 left | [03_augmentation](experiments/03_augmentation.py) | Four training settings, batch 8 | [Validation](results/tables/pilot_val.csv) |
| E06 | 10 right | [03_augmentation](experiments/03_augmentation.py) | Rotation on or off, batch 4 | [Test](results/tables/pilot_test.csv) |
| E07–08 | 11 | [04_weather](experiments/04_weather.py) | Two 32-epoch runs × 13 views | [Severity](results/tables/weather.csv) |
| E09 | 12 | [04_weather](experiments/04_weather.py) | Break down the same medium-fog hits by size | [Fog](results/tables/fog.csv) |
| E10–11 | 13 | [05_resolution](experiments/05_resolution.py) | Four checkpoints × three test widths | [Resolution](results/tables/resolution.csv) |
| E12–13 | 14 | [06_depth](experiments/06_depth.py) | Two rules on one score map, grouped by relative depth | [Depth](results/tables/depth.csv) |
| E14 | 15–16 | [07_rba](experiments/07_rba.py) | Six 25-epoch RbA runs | [Clear](results/tables/clear.csv) |
| E15–16 | 15–16 | [08_benchmark](experiments/08_benchmark.py) | 20 clear rows and 16 rows × five conditions | [Clear](results/tables/clear.csv) · [Medium](results/tables/medium.csv) |
| E17 | 8 | [09_depth_fog](experiments/09_depth_fog.py) | Same batch-4 pair on depth-dependent haze | [Depth fog](results/tables/depth_fog.csv) |

## 01 · Keep the split fixed

I keep all frames from the same drive in one split of the Small Obstacle Dataset (SOD). Nine training sequences provide 1,932 frames. Four validation sequences provide 496. The test routes are `stadium_3` (209) and `vindhya_2` (282). I merge SOD IDs 2–10 into obstacle (2), retain off-road (0) and road (1), and ignore 255.

To measure each obstacle separately, I start with the original ground-truth (GT) mask. Each pixel labeled 2 belongs to the same **region** as any other 2 it can reach by stepping through obstacle pixels, including diagonal steps. I count the pixels in each group before resizing. Changing the model input never changes these labels or groups.

In the [README example](results/figures/regions.svg), pixel groups A and B have areas of 4 and 3. Only A meets the half-coverage rule. The [test](tests/test_metrics.py#L28) also shows how adding a single connecting pixel joins them.

## 02 · Establish baselines

I used a simple voting model to see what basic image features could do. I then tested whether adding location cues helped RbA (Rejected by All) find unfamiliar objects.

`rf_clean` and `rf_weather` fit 32 trees on sampled pixels at 640 × 360. Each tree votes using ten measurements. Lab separates brightness from two color channels (3). I also compare those channels to the local average (3), measure edge strength horizontally and vertically with Sobel filters (2), and use local brightness variation and vertical position (2). More than 16 of the 32 votes are required for a majority. For the mixed forest I replace three quarters of the sampled features with their weather equivalents.

The comparison on slides 6, 7, 15 and 16 uses the same pretrained RbA model in two ways.

| Result label | Command option | What happens before the mask cutoff |
|---|---|---|
| RbA | `--model rba` | [Score each pixel](models/rba.py#L86) by how little support it gets from familiar classes. |
| DetSeg-R + RbA | `--model detseg_rba` | [Add one point](models/detseg.py#L31) inside the detector’s selected boxes. A pixel in two boxes still gets one point. |

RbA uses width 640. The [DetSeg-R detector](https://github.com/huachao0124/DetSeg-official) processes the same scene at width 1333 before padding. Its box score must exceed 0.2. That cutoff selects **boxes**. A separate validation cutoff selects **pixels** from each method’s score map. The boxes never change the GT mask.

I reuse saved boxes. Regenerating them with `python -m models.detseg` requires the original DetSeg environment, `detseg_boxes.py`, the official code, the local detector weights and the original 960-wide views.

## 03 · Separate the two four-epoch pilots

I start with B0 weights trained on Cityscapes unless a previous checkpoint is listed. The optimizer (AdamW) updates weights with a learning rate of 0.0001 and weight decay of 0.01. The random seed is 302.

I compared three [training losses](training/losses.py#L9). `clean_ce` uses cross-entropy, which penalizes assigning too little probability to the correct class. `clean_wce` weights mistakes on obstacle pixels more heavily, using [1, 1, 14.5625782] for off-road, road and obstacle. The standard B0 run adds 0.5 times the obstacle Dice loss to encourage overlap with the GT.

The two slide 10 tables use different batches and numerical precision. BF16 uses 16-bit values for parts of the model calculation. FP32 uses 32-bit values. Argmax picks the highest-scoring class. The rain100 rule sets a pixel cutoff using a budget of 100 false positive pixels per million valid pixels (FP/M) on medium-rain validation frames.

| Slide 10 | Model names | Training | Evaluation |
|---|---|---|---|
| Left | `clean_b8`, `weather_b8`, `rotate_b8`, `weather_rotate_b8` | 640 × 360, batch 8, BF16 forward | 496 clear validation frames, argmax, 979 tiny regions |
| Right | `weather_b4`, `weather_rotate_b4` | 640 × 360, batch 4, FP32 | 491 test frames, rain100, 942 tiny regions per view |

The two left-table rotation checkpoints came from epoch 4 of the longer runs. The right table uses separate weights. Adding rotation improved tiny hits and reduced FP/M in all five right-table conditions.

Mixed training cycles through clean, rain, fog and low light once per frame every four epochs. Weather intensity is assigned per frame and weather type. Snow appears at test time. Low light combines gamma darkening and contrast reduction. A camera roll occurs with probability 0.5 and an angle sampled uniformly from −7° to +7°. I use the same transform for RGB and labels, blending neighboring colors for RGB (bilinear interpolation) and copying the nearest class ID for labels. I set newly exposed mask borders to 255 so training ignores them.

## 04 · Change the weather

`clean32` and `weather32` both use rotation, 640 × 360 inputs and batch 8. At prediction time (inference), I want both scene context and small details. I process the whole frame at width 640, then four overlapping 640 × 360 windows from a 960-wide view. For each pixel I average the raw class scores (logits) from all windows covering it and the whole frame, then apply the cutoff. The 13 views are clear plus rain, fog, snow and low light at three levels. In medium fog, 51 of the 52 extra hits came from medium and large regions.

## 05–06 · Change one variable at a time

I train `base20` at 640 for 20 epochs with mixed weather and rotation. Each of `ft640`, `ft960` and `ft1280` starts from that same checkpoint for eight more epochs on clean images without rotation. To fit eight training images in memory, I process two at a time and accumulate their gradients over four pairs before updating the model. At test time I resize the original color frame directly to each width (640, 960 and 1280). I choose a separate validation cutoff for every model and width.

For slide 14 I use only `ft960` at width 1280. LiDAR gives a depth reading for some image pixels. I take each region's median positive LiDAR return and rank it against all positive returns in that frame. The lower, middle and upper thirds give 101 near, 132 middle and 154 far regions. Another 821 have no return. These groups span all sizes and describe relative distance.

## 07 · Fine-tune RbA

These six runs use RbA alone. I freeze the feature extractor and train only the output layers (heads) that predict classes and masks. Each run lasts 25 epochs at 1280 × 720, with eight images per update. The [squared hinge loss](training/losses.py) penalizes obstacle scores below −0.1 and background scores above −1.0. These are training targets. The final pixel cutoff still comes from validation. Scaling samples a factor from 0.5 to 2, then crops or pads the pair back to the original size.

| Inputs | No geometry | Rotation | Scaling |
|---|---|---|---|
| Clean | rba13 | rba14 | rba15 |
| Mixed | rba16 | rba17 | rba18 |

## 08–09 · Compare the runs

The clean table includes RF. In its column headings, W means input width in pixels, Med means medium area and Unk means missing depth. The number after the slash in a hit-count heading is the number of labeled regions in that group.

The medium table excludes RF and reports **tiny hits / FP per million** in each cell. For example, `238 / 207.1` means 238 of 942 tiny regions were found at 207.1 false positives per million valid pixels. I generated the weather views at width 1280 for the base, three fine-tunes and six tuned RbA runs. Other rows use 960-wide source views. The table keeps the original inference modes and budgets, so compare like-for-like settings first.

Depth fog is separate. I fill missing cells on a coarse depth grid and attenuate visibility with relative depth. I leave missing measurements untouched when grouping obstacles for slide 14.

### How I score a frame

- **Argmax** selects the highest logit. For B0, the equivalent obstacle rule is obstacle logit minus the stronger background logit > 0.
- **clear50** targets at most 50 false pixels per million valid pixels on clear validation images. **rain100** targets 100 on medium rain. I freeze the threshold for the test routes. Test FP/M can be higher.
- I count a hit when predicted obstacle pixels cover at least 50% of a GT region. Tiny recall is the number of tiny hits divided by 942 on test or 979 on validation. Tiny regions cover 1–255 pixels in the original 1280 × 720 mask. Medium spans 256–1,023 (190), large starts at 1,024 (76).
- FP/M divides falsely marked background pixels by all valid pixels and multiplies by one million. Intersection over union (IoU) divides the overlap of predicted and GT obstacle pixels by the number in either mask, across all sizes.

### Run one comparison

```bash
python -m experiments.02_baselines --model rf_clean --evaluate
python -m experiments.02_baselines --model rba --evaluate
python -m experiments.02_baselines --model detseg_rba --evaluate
python -m experiments.03_augmentation --model weather_rotate_b4 --train --evaluate
python -m experiments.04_weather --model clean32 --evaluate
python -m experiments.05_resolution --model ft640 --evaluate
python -m experiments.06_depth --evaluate
python -m experiments.07_rba --model rba15 --evaluate
python -m experiments.08_benchmark --model ft640 --evaluate
python -m experiments.09_depth_fog --evaluate
```

For scripts 03–05, omitting `--model` selects all settings in that file. Script 08 reuses the earlier comparisons and can evaluate the four full-width B0 rows on all five views. The other rows come from 02, 03, 04 and 07. To retrain RbA instead of loading a saved head, run 07 with `--train`.

### Sources for the reported numbers

[config.py](config.py) maps the short B0 names to their saved checkpoints. [tables.py](visualization/tables.py) reads the pilot score summaries, long-training validation records, weather severity runs, resolution sweep and relative-depth comparison. Slides 15 and 16 use `output/heldout_clear_updated.csv` and `output/sod_weather_comparison.csv`. The latter includes 16 additional B0 results checked against `output/base_weather_cells/`. Missing RbA size and depth breakdowns remain blank or marked with a dash.
