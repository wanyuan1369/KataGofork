# Verified training rows and upstream disk shuffle

Store one structured NPY per re-searched game with a raw source hash and immutable in-process metadata. Verify selected file digests before opening a window. Gather complete rows through their record and row indices, including optional auxiliary labels and TD targets. Each input game is verified once per store. Historical models do not stay in the disk store.

## Execution

The default disk mode uses the existing single permutation. For the upstream disk shuffler, enable --disk-window --shuffle-workers N with 1 to 12 spawned processes. Optionally set --shuffle-waves W above one to scatter into W waves. The source Git object for python/shuffle.py must match the pinned blob before extraction.

The adapter executes the original grouping, shardify, merge_bucket, splitting, run_two_phase_shuffle and CLI dispatch for normal and wave modes. It replaces directory discovery with the verified manifest and stores only (record, row) pairs in intermediate NPZ files. A seed, phase and task ordinal control the original entropy draws so scheduling does not change row order. Worker random state stays isolated. An empty wave contributes no files. Per-group rounding can change the requested number of rows. The driver records actual shuffled_rows and only trains complete Lookahead cycles.

## Verification and limits

The frozen smoke covers one versus two workers, full and partial selection, resource rejection, scratch cleanup and a synthetic training update. The controller independently runs upstream NPZ I/O on row markers with Q, metadata and legacy 64-channel targets. The five comparison cases cover 170 rows. Verify observed results in the specific run artifact.

Memory and scratch estimates cover arrays and estimated file overhead. They do not impose a hard limit on process RSS, decompression, background page cache, raw games or checkpoints. Use trusted local files without concurrent writers. The verified cache is process-local. Queue recovery, raw directory monitoring, reanalysis, distributed training and production throughput remain open.
