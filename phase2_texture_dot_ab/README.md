# phase2_texture_dot_ab — dot vs markerless gel A/B study

Sub-project: **multi-class surface/texture classification** (flat / curved /
edge / …) on the Speck2f + GelSight rig, run as a controlled A/B comparison:

- **Condition A (`dot`)** — GelSight gel **with** printed marker dots
- **Condition B (`nodot`)** — markerless gel (the current dataset gel)

Question: how much do marker dots contribute to event-based classification
accuracy? Dots add dense micro-motion events under shear/contact — the
hypothesis is `dot` outperforms `nodot`, with the gain concentrated in the
geometric classes (curved, edge).

## Controlled-experiment rules

Only the gel membrane may differ between the two conditions — and only in
the printed marker dots. Both membranes are the **same gel type**
(same geometry and elastomer hardness, used throughout the thesis);
condition B is simply an identical gel without dots printed on it.
Everything else is held constant — same sensor, same illumination, same
surface set, same press protocol, same clip duration, same rasterization
(evT166 count-bins), same network, same seeds/splits. Report results as a
paired delta.

Confounds to control at collection time:

- Both membranes are the same gel type — residual confound is limited to
  unit-to-unit manufacturing variation; note the gel serial/batch of each
  membrane in `RESULTS.md`.
- **The dots are hand-drawn with a marker** — they smudge, fade, and are
  redrawn between collection sessions, so the dot *pattern* is not fixed.
  The `dot` condition therefore tests **generalization to marker-type
  patterns**, not one specific layout. Redraw/refresh the dots between
  sessions (or clip batches) so the model learns "dots present" rather
  than memorizing a single pattern, and log each redraw in `RESULTS.md`.
- Match **illumination** between sessions; log any LED/lighting change.
- Use the **same set of stimulus surfaces**, ideally in the same numbered
  order under both gels — clip *i* in `dot/` then pairs with clip *i* in
  `nodot/`, enabling a paired test in `eval_compare.py`.

## Classes

Default classes: `flat`, `curved`, `edge`, `soft`, `grid`. Extend at
collection time with `--classes flat,curved,edge,soft,grid,ridge,...` — the
collector creates the folder layout and the trainer/eval read the label map
from `labels.json`. Keep the class list identical across both conditions.

## Data layout

```
data/phase2_texture_dot_ab/dataset_tex_raw/{dot,nodot}/<class>/<date>_<class>_<nn>.h5   raw clips
data/phase2_texture_dot_ab/texture/evT<B>/{dot,nodot}/<class>/*.npz   TRACK 1 — surface
                                                            classification rasters (slice=touch)
data/phase2_texture_dot_ab/phase/evT166/{dot,nodot}/<class>/*.npz     TRACK 2 — phase
                                                            recognition (per-bin phase labels,
                                                            touch capped 3 s)
runs/<cond>_<tag>/                                            trainer output
```

See `../data/phase2_texture_dot_ab/README.md` for the full dataset map.
Phase recognition (track 2): `prep_phase_bins.py` slices approach /
touch(3 s cap) / retreat segments BEFORE count-binning, so bins are
never wasted on dead zones; per-bin labels 0/1/2, mask -1 join bins.
Allocation ~32/46/21% — roughly balanced by construction.

## Active track — slide/shear-state detection

Goal: during the steady-contact epoch, teach Speck2f to distinguish

1. **near-static contact / hold** — the gel remains in contact with only
   small-amplitude wiggle or incidental micro-motion, and
2. **slide / drag** — the contact patch is deliberately dragged in a
   tangential direction, mimicking slip or sliding touch.

This is deliberately **not** approach/touch/retreat recognition. The
approach and retreat transitions should be excluded or masked; the
classifier operates after contact is established and answers "is the
contact essentially stationary, or is it sliding?" A binary `hold` vs
`slide` detector is the first target. Directional slide classes
(left/right/up/down or continuous direction regression) are a possible
extension, not the initial requirement.

The current 211-clip dataset does **not** contain deliberately labeled
directional drags, so it cannot train or validate this objective. A new
collection protocol is needed. Unlike the texture A/B study, the intended
deployment condition here is **markerless (`nodot`) gel only**: repeated
tangential dragging would continually erase hand-drawn marker dots, so a
dot-dependent slide detector is not a practical deployment target. A
small dotted-gel control may still be useful later for measuring how much
shear information markers add, but it is not required for the main track.

Required collection properties:

- record sustained-contact sequences after approach has completed;
- use the markerless gel as the primary/default condition;
- label each whole 10 s clip as either `hold_wiggle` or `slide` in the
  first dataset — no mixed-interval labeling;
- require a drag-direction label before every `slide` clip;
- log surface, gel serial/batch, and operator; drag speed is not a
  required label in the first dataset;
- perform each drag continuously for the full clip — abort and repeat if
  the motion is accidentally interrupted;
- balance drag directions and include natural speed variation so the
  model learns shear/sliding rather than one operator's motion habit;
- interleave hold and slide directions within each session rather than
  recording all holds first and then direction blocks; otherwise offline
  accuracy can exploit lighting/session/gel drift instead of sliding;
- keep raw event streams, not only count-binned rasters, because the
  cue is inherently spatiotemporal.

Implemented recorder: `record_slide.py`. Select behavior and direction;
when only one surface is configured it is selected automatically. Press
SPACE once to start. The clip
hard-stops automatically at 10 s, SPACE is ignored during recording, and
ESC aborts without saving. Output layout:

```text
data/dataset_slide/nodot/{hold_wiggle,slide}/
    <date>_<behavior>_<surface>_<direction>_<nn>.h5
```

Run from this directory:

```bash
python record_slide.py                 # hardware, nodot default
python record_slide.py --operator ronald --gel_batch nodot01
python record_slide.py --mock          # GUI/save-path test without devkit
python record_slide.py --no_viz        # hardware without samnagui
```

Primary hypothesis: the markerless gel still carries enough shear,
micro-slip, and surface-motion structure for reliable slide detection,
even without marker-dot amplification. Deployment validation must follow
the same rule as the rest of phase 2: binned torch accuracy is diagnostic
only; claims require continuous-stream Specksim and physical-chip replay.

## Runbook

```bash
# 1. Collect — guided recorder: pick gel + class, then 4 spacebar presses
#    per clip: SPACE=start/approach → SPACE=touch (10.00 s precise timer)
#    → SPACE=retreat → SPACE=stop+save. Repeat each class in order, once
#    per condition (keep surface set + order identical across gels).
python record_touch.py --root ../data/phase2_texture_dot_ab/dataset_tex_raw --classes flat,curved,edge,soft,grid
# batch alternative: python collect_tex.py --condition dot   --classes flat,curved,edge,soft,grid
#                    python collect_tex.py --condition nodot --classes flat,curved,edge,soft,grid

# 2. Rasterize to evT166 count-binned npz (per condition)
python prep_count_bins.py --src ../data/phase2_texture_dot_ab/dataset_tex_raw/dot \
    --dst ../data/phase2_texture_dot_ab/texture/evT166/dot --bins 166
python prep_count_bins.py --src ../data/phase2_texture_dot_ab/dataset_tex_raw/nodot \
    --dst ../data/phase2_texture_dot_ab/texture/evT166/nodot --bins 166

# 3. Train the identical model on each condition (same seed)
python train_tex.py --data ../data/phase2_texture_dot_ab/texture/evT166/dot   --out runs/dot_evT166
python train_tex.py --data ../data/phase2_texture_dot_ab/texture/evT166/nodot --out runs/nodot_evT166
# HPC: parameterized slurm launcher — one variant table, both conditions
# bash sweep.sh          # submits every VARIANTS[] line for dot AND nodot
# single run: sbatch --export=ALL,COND=dot,TAG=evT166_s2 job_tex.slurm
# overrides:  EPOCHS BS LR WD SEED TSTRIDE PRETRAINED DATA PARTITION

# 4. Compare — per-class accuracy, deltas, confusion matrices, McNemar if paired
python eval_compare.py --dot_run runs/dot_evT166 --nodot_run runs/nodot_evT166
```

### Slide/shear-state track on HPC

The raw markerless slide dataset lives on the cluster at:

```text
/cfs/earth/scratch/matheron/tactile-sensing/data/phase2_texture_dot_ab/dataset_slide_raw/nodot/
```

`job_slide.slurm` performs both steps in one GPU job: whole-clip evT
count-binning (`--slice all`, correct because each H5 is already hard-stop
trimmed) followed by binary `hold_wiggle` vs `slide` training:

```bash
cd /cfs/earth/scratch/matheron/tactile-sensing/phase2_texture_dot_ab
sbatch job_slide.slurm
# output: data/phase2_texture_dot_ab/slide/evT166/nodot/
#         phase2_texture_dot_ab/runs/nodot_slide_evT166_s2/
```

Useful overrides:

```bash
# rate-preserving fixed-time bins (the key ablation)
sbatch --export=ALL,PREP_MODE=time,TAG=slide_timeT166_s2_dirsplit job_slide.slurm
# resolution/compute variants
sbatch --export=ALL,BINS=332,TSTRIDE=4,TAG=slide_evT332_s4 job_slide.slurm
sbatch --export=ALL,EPOCHS=150,SEED=43,TAG=slide_seed43 job_slide.slurm
```

By default the trainer now stratifies the split by drag direction, so each
test set contains four clips from each slide direction plus 15 hold clips.
Set `GROUP_REGEX=` to disable that behavior. After training,
`eval_slide_predictions.py` reports direction-specific recall; this matters
because left drags have much lower event rates than the other directions.

The count-bin baseline is deployment-compatible with the existing trainer,
but fixed-time-window rasterization must also be evaluated because slide
detection may depend on absolute event rate. Offline results are not yet
conclusive evidence of physical slide detection: the first session was
recorded with all holds before direction-blocked slides, so interleaved
collection and leave-one-direction-out controls remain necessary.

## Metrics

Primary: overall test accuracy per condition + paired delta (`dot − nodot`).
Secondary: per-class accuracy delta, confusion matrices, McNemar's test on
paired clips when the collection order was matched. Binned accuracy is a
training diagnostic — confirm any claimed difference with event-level
specksim (`phase1_curvature/demo/eval_specksim_events.py`) and chip replay
(`phase1_curvature/demo/replay_chip.py`) per the repo's deployment-selection rule.
