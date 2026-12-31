# Changelog

Version history of the single-file pipeline `tanuki2026IPSC_phasecorr_reg_v7.py` and its predecessors,
as written in the script's header. Version 7 is the code in `src/tanuki`.

## Unreleased

- The pipeline is now called **Tanuki-MSI**; the installed package is `tanuki-msi`. The import name (`tanuki`),
  the `tanuki` command and `TANUKI_CONFIG_JSON` are unchanged, so scripts keep working.
- An existing install has to be removed first: `pip uninstall tanuki`, then `pip install -e .` again.

## 7.0.0 - v7 in the package (2026-12-07)

- The changes of the script versions v5.1, v6, v6.1 and v7 (below), ported function by function; every
  function in `src/tanuki` again matches the script's code.
  - stage 2: the MSI rescue refuses blobs too large to be one cell (`MSI_RESCUE_MAX_AREA_PX`) and runs a
    second Cellpose pass there (`RESCUE_SECOND_PASS_*`); `<run>_rescue_refused_per_well.csv`.
  - stage 3: objects over `MAX_CELL_FRACTION_OF_FIELD` of the image are not written out.
  - stage 5: astro/micro minimum area 500 px, `ANALYSIS_AREA_MAX_BY_SOURCE`, StandardScaler instead of
    RobustScaler for the embeddings, biggest group drawn first, `densmap_by_cell_size_<tag>.html`.
- `COMBAT_ENABLED` stays `False` by default (the v7 script ran with `True`).
- The stage 2 rule string changed: the first run re-merges every well from its stored Cellpose masks and
  runs the second pass where a rescue region is refused; stages 3-5 must run again.
- Tests for the stage 3 field-fraction cap, the rescue refusal and the new settings.
- **Corrected after the release (2026-12-29), stage 3:** `branch_points`, `number_trunks` and
  `number_non_trunk_branches` counted skeleton pixels, so one junction counted several times (on the 48 wells of
  the GBA run a neuron had 11.2 "branch points" on average, now 2.4). They now count junctions.
  `total_object_skeleton_length` was the number of skeleton pixels and is now the length along the skeleton (a
  diagonal step counts sqrt(2)), still in segmentation pixels but no longer a whole number. No other column
  changes. These four columns therefore differ from the v7 script's. Tables written before this need
  stage 3 again (`--from-stage 3`), because the DensMAPs with morphology use these columns.

## 5.0.0 - package (2026-10-29)

- `tanuki2026IPSC_phasecorr_reg_v5.py` split into the `src/tanuki` package with the same functions.
- Paths come from the command line / settings files (`--input_dir`, `--csv_path`, `--config`, `--set`);
  `--from-stage`, `--no-viewer`, `--show-config`.
- Volcano plots (donor level: paired by donor line, moderated t) and the raw per-cell export run at the end
  of stage 5 (`tanuki.volcano`, `tanuki.export`).
- Replaces the March 2026 `MSI_Project` modules (SimpleITK MMI / B-spline registration, npz tables, AlignedUMAP).

## Script history (newest first)

```text
tanuki2026IPSC_phasecorr_reg_v7.py  (2026-11-12)

= v6.1 + three changes to what stage 2 and stage 3 let through as a cell. Stage 1, the
Cellpose settings of the first pass, the merge and the analysis are unchanged.
  1. The MSI rescue refuses large blobs (MSI_RESCUE_MAX_AREA_PX = 2000, never more than
     MAX_CELL_FRACTION_OF_FIELD of the image). At 5 um MSI pixels the ion image cannot
     separate touching cells, so a large uncovered blob was written as ONE mask (303,105
     and 262,686 px in A5 / B2_Neurons_11302) that stage 5 then dropped without a trace.
     A refused blob is not a mask: it is stored in PREMSI_seg.npy ('rescue_refused',
     'rescue_info'), printed in the log and listed per well in
     <name>_rescue_refused_per_well.csv, so a well with signal that no mask covers is flagged.
  2. Second Cellpose pass on the optical image, only for wells with a refused region
     (RESCUE_SECOND_PASS_*): the first-pass settings with the cell probability threshold
     lowered by 2 (brightfield-only neuron wells: -2 -> -4, the setting of the
     reseg_11302_neurons re-segmentation). Only its masks that lie mostly inside a refused
     region are added (mask_source 'cellpose_pass2', or 'cellpose_merged' when the neuron
     merge joined them). What it does not find stays unsegmented and is reported. The raw
     second-pass masks are stored ('masks_pass2_raw'), so a later re-merge needs no Cellpose.
  3. MAX_CELL_FRACTION_OF_FIELD = 0.20 at the stage 3 gate, beside the minimum area: an
     object larger than 20% of the well's image is never written out, whatever its cell
     type or mask source.
The stage 2 rule string changed, so the first v7 run re-merges every folder from its stored
Cellpose masks (seconds each) and runs the second pass where a region was refused; stage 3
and everything after it must run again.
TANUKI_MASTER_DIR (environment variable) points the run at another copy of the data folder.

tanuki2026IPSC_phasecorr_reg_v6.py  (2026-11-03)

v6.1 (2026-11-03): the embeddings z-score each m/z (StandardScaler) instead of RobustScaler.
  RobustScaler divides by the interquartile range, which is ~1e-10 for an m/z detected in
  ~25% of cells; that m/z then owned every cell that had it (half the GBA cells were >90%
  one m/z), drawing thin strings and knots in DensMAP/UMAP/t-SNE and steering PCA/Leiden.
  NMF, Bonsai, volcano, mean spectra and the export are unchanged. The scatter PNG/HTML
  draw the biggest group first, so neurons no longer hide the astrocytes.

= v5.1 + tighter cell-size limits in the stage 5 area filter. Stages 1-4 and the masks on
disk are unchanged (no re-segmentation); only which measured cells reach the analysis.
  1. Astrocyte and microglia minimum 100 -> 500 px (ANALYSIS_AREA_BOUNDS_BY_TYPE): below
     500 px, 95-99% of their masks hold no cell.
  2. ANALYSIS_AREA_MAX_BY_SOURCE: merged neuron objects (cellpose_merged) over 1500 px and
     MSI-rescue masks over 2000 px are dropped.
  On the 21 Oct GBA matrix: 8,144 -> 6,393 cells (astro 1,299 -> 945, micro 2,470 -> 1,732,
  neuro 4,375 -> 3,716). The evidence is in the comments at the settings.
Not fixed here: v5 runs Cellpose at cellprob -6 / flow 0 (default 0 / 0.4), so each micro
mask carries a ring of background (~40-50% of its area) and stained 11450 neuron masks
tile the gaps between cells. That needs a re-segmentation.

tanuki2026IPSC_phasecorr_reg_v5.py  (v5.1, 2026-11-02)

densmap_by_cell_size_<tag>.html/.png - the DensMAPs coloured by pixels per cell
(write_cell_size_densmap). Nothing else changed.

tanuki2026IPSC_phasecorr_reg_v5.py  (2026-10-19)

= v4 + the fixes from the 2026-10-12 code audit.
  Results that were wrong
  1. ComBat: log1p is linear at TIC-fraction scale and ComBat moved every zero, so the
     "corrected" matrix had 0% zeros and 33% negatives and separated cells MORE by slide.
     Now log(x + half the smallest non-zero value), zeros stay zero, negatives clipped, a
     design table first, per-row ComBatApplied - and COMBAT_ENABLED (off by default here:
     on this set each line sits on one slide, so a slide correction removes line effects).
  2. Optical layers kept at 16 bit (STAGE1_FORMAT_VERSION 2): one shared 8-bit scale left
     dim fluorescence with ~8 grey levels. Older h5 files are redone by stage 1.
  3. Brightfield-only wells: Cellpose got the plane twice in opposite polarities.
  4. Per-cell SEM over the effective number of MSI pixels (SEM_EFFECTIVE_N), not the ~240x
     upsampled ones; zeros get a detection-limit uncertainty in the Bonsai export.
  5. One fixed colour per group in every panel and plot (batches used to swap colours
     between the uncorrected and corrected panel); >10 groups get distinct colours.
  Robustness
  6. Stage 2 re-segments when stage 1 re-ran (stage1_run_id); a failed alignment skips the
     folder instead of saving masks in the wrong frame; stage 3 clears its old parquets
     first; a stale Bonsai tree is no longer drawn.
  7. Bonsai runs after the CSV, QC table and plots; PNG export failures are not fatal.
  Speed
  8. Stage 1 writes the cube channel by channel (lzf), no 6 GB array per worker; stage 3
     reads it in slabs with a sparse matrix (identical means/sums) and keeps its workers;
     no 1-2 GB pixel CSV unless WRITE_PIXEL_LONG_TABLE; SAFE MODE skips folders that fail
     deterministically; the Dash viewer ignores hovers when locked to clicks and caches masks.
  Small: ImageJ micron unit, cell-line regex, legend show/hide per colouring, ratio
  numerator not a denominator, ClusterBonsai seeded, emoji-safe console.

tanuki2026IPSC_phasecorr_reg_v4.py  (2026-10-12)

= v3.4 + three STAGE 2 changes. Stages 1 and 3 and the analysis are unchanged.
  1. Directional neuron merge (MERGE_RULE = 'linear', MERGE_LINEAR_*). The contact rule
     favoured side-by-side contact and refused end-to-end joins of pieces longer than
     wide, so neuron wells grew wide clouds (one mask was 86% of A3_Neurons_11302).
     A merge must now extend an object without widening it.
  2. PREMSI_seg.npy also stores the unmerged Cellpose masks ('masks_raw'); the merge now
     runs after the stage 2 alignment so both share one frame. A changed merge rule is
     re-applied from them without Cellpose (STAGE2_REMERGE_FROM_RAW).
  3. Cellpose gets every CPU core: OMP_NUM_THREADS=1 (meant for the worker pools) also
     held torch to one thread, and the .venv torch is a CPU build.
BONSAI_AUTO_RUN is on. MASTER_DIR is still the "GBA FOR TANUKI - Copy" test folder.

tanuki2026IPSC_phasecorr_reg_v3.py  (2026-10-07; v3.1 2026-10-08)

v3.4: MERGE_MAX_MERGED_AREA_PX caps the size of a merged object; without it a chain of
touching fragments on a confluent well merged into one field-sized mask.
v3.3: merge_touching_masks runs on NEURON folders only (it was astro + micro, neurons
skipped). Seg files record their merge rule and folders made with a different rule are
re-segmented automatically, so the first v3.3 run redoes Cellpose on every folder once.
v3.2: that panel shows brightfield UN-inverted (STAGE2_AUDIT_BRIGHTFIELD_UNINVERTED);
Cellpose still gets it inverted, as before.
v3.1: the top panel of PREMSI_stage2_audit_segmentation.png shows channel 0 in grey,
channel 1 in green and channel 2 in blue (it was plain RGB, so brightfield came out
red). STAGE2_REDRAW_AUDIT redraws that image for already-segmented folders from disk.

= v2 + three POST-CONCAT ANALYSIS changes and one default. Stages 1-3 are unchanged.
  1. Area filter per cell type (ANALYSIS_AREA_BOUNDS_BY_TYPE). The single 100-2000 px
     window dropped 60% of the astrocytes on the GBA set (1228 past stage 3 -> 493 in
     the matrix): 2000 px at ~1.3 um/px is only ~3,400 um^2, and merge_touching_masks
     builds astro objects from fragments of up to 1500 px each. The filter now prints
     the area distribution and the loss per cell type, so the bounds can be set from data.
  2. Zero-rate feature filter per cell type (ZERO_RATE_PER_CELL_TYPE). Pooled over a
     matrix that is ~80% neurons, a peak present in every astrocyte but absent from
     neurons was dropped as "mostly zero". A feature is now kept if ANY cell type passes.
  3. ComBat batch = slide (COMBAT_BATCH_COL = 'Slide', the S#B# token in the folder
     name). The old batch (cell type + cell line) with the covariate (group + cell type)
     was confounded whenever every line shared a group (all CONTROL here), so ComBat
     refused and every "corrected" panel was raw data. The cell line is deliberately NOT
     the batch: once GBA lines are in a run the disease group is fixed per line, and
     ComBat would remove exactly the effect being studied.
  4. STAGE2_FORCE_RESEGMENT defaults to False again (the v2 masks are on disk).
Also: 'Slide' and 'CellType' columns on the matrix, in the Dash colour dropdown, the
per-well QC table, the Bonsai annotation and the mean-spectrum groupings.

tanuki2026IPSC_phasecorr_reg_v2.py  (2026-09-17)

= tanuki2026IPSC_phasecorr_reg.py + four STAGE 2 (segmentation) changes, each behind
a setting in the "stage 2 segmentation" block below:
  1. Cellpose sees all three optical channels (brightfield inverted + CellBrite +
     Hoechst), each stretched on its own percentiles, with a larger top-hat kernel so
     big flat astrocytes survive the stitching-grid removal (CELLPOSE_*).
  2. MSI-guided rescue: bright 760 ion-image blobs that no Cellpose mask covers become
     masks tagged mask_source = 'msi_rescue' (MSI_RESCUE_*). Drawn with a white outline
     in PREMSI_stage2_audit_segmentation.png; the tag rides on every row downstream.
  3. Optional second Cellpose pass with the ion image as the third channel, after the
     optical layers have been aligned to the MSI grid (CELLPOSE_MSI_CHANNEL, off).
  4. Touching-mask merge now also requires the shared border to be a real fraction of
     the smaller fragment's perimeter (MERGE_MIN_CONTACT_FRAC), which lets the area cap
     be raised to catch "candy-stripe" fragments without fusing real neighbours.
Plus STAGE2_ONLY_FOLDERS / STAGE2_FORCE_RESEGMENT for trialling on a few wells.
Everything else is identical to the phasecorr fork.

tanuki2026IPSC_phasecorr_reg.py  (2026-09-17)

Fork of tanuki2026IPSC_oldreg_claudebugs_autocrop_cellposereg.py with the
PRE -> POST optical registration replaced. The Mattes-mutual-information
cascade (moments initialiser, rigid Euler2D, four tiers gated on MMI < -0.5)
never reached its own acceptance threshold on any GBA folder (MMI -0.05 to
-0.25) and was mis-registering wells by a third of a well pitch (locked
onto the tile-scan seam grid one period out) or by a rotation (moments
centroid on a POST scan 936 px wider than its PRE).

It is replaced by the phase-correlation + tile method from the MSI
platform's single-cell pipeline (pre_post_register.py, Shane 2026-09),
ported self-contained into this file (the PRE -> POST OPTICAL REGISTRATION
section). Changes to this script, all in stage 1:
  * alignment channel chosen per image by histogram (brightfield), not a
    fixed index (REGISTRATION_CHANNEL = None; an int still forces it);
  * pixel size read from each TIFF's resolution tags, not assumed;
  * the pass/fail gate is in micrometres (tile leave-one-out residual and
    the transform's placement error), not an MMI number; a folder whose
    fit is not credible is SKIPPED, not cropped with a warning;
  * QC_registration_accuracy.txt lists the whole fit; the audit panels
    carry the fit summary in their header instead of an MMI;
  * folders registered by the old MMI code are re-registered
    (REREGISTER_OLD_MMI_FOLDERS), recognised by their QC file lacking a
    "Method: phase" line, so a re-run of THIS script is still a no-op.
Everything downstream of the registered tiffs (square finder, cube
resize, Cellpose, features, ComBat, Bonsai, Dash) is untouched.
```
