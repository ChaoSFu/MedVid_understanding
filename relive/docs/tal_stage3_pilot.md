# TAL Stage 3 Claim-guided temporal acquisition

The bounded study uses one matched public input clip per question. EA0 uses the public question and action with query ID Q0. EA1 uses frozen MC0. EA2 uses frozen MC2. EA3 uses frozen SG1. All original legal predicates are presented, including weak predicates. An empty original claim set has a recorded failure outcome and incurs no search requests.

## Time mapping

The first pass accepts the existing GT-free claim-bank runtime manifest with its provenance sidecar. The source reference and its image checksum identify the original presented frame. The source-bank mapping checks the dataset, named frame-bank layout, public sampled IDs and cadence before using a dataset-derived time domain. Dataset frame-bank seconds and raw video PTS are distinct. Search covers the entire publicly presented frame span. Gaps between prepared frames and footage outside that scope remain unknown.

A public PTS export can override the frame-bank mapping via --timestamp-manifest. Each JSONL record contains sample_key, public_record_sha256, original_video_sha256, original_video_duration_sec and frames ordered exactly as video in the runtime manifest. Each frame has source_frame_reference, source_frame_index and presentation_timestamp_sec. The input sidecar must come from the legitimate media extraction mapping. The runtime checks binding and order. Raw media is not opened to independently verify these PTS values. EgoSurgery 1315 has no applicable local source timebase and retains an unresolved outcome unless such a mapping is supplied.

## Sampling and budget

The initial window is at least 24 seconds when the presented span allows it. Long clips use overlapping wider windows to cover the entire span within eight windows. Every active arm sees the same initial window frames, with up to eight images per call. A query-wise union and temporal deduplication select up to three fine windows, each with up to 12 frames and context padding. Up to six distinct final temporal groups are shared across all queries for one target and arm. Separate times can remain for different query propositions or repeated candidate actions.

The output records input dimensions, unique frame references, total image presentations, measured visual tokens and text tokens, request count and elapsed time. Adaptive fine searches can use different actual budgets within the same caps. Keep that difference when comparing arms.

## Server execution

Activate MedVidU-cu124. Extract the prepared TAL inputs into a new work directory with stage2_frozen and public_runtime as its children. Use scripts/run_tal_stage3_pilot.sh OUT PHYSICAL_GPU all. The script uses the original Qwen3.5-9B backend configuration, runs the 266 and 829 smoke first, checks the zero-call replay and requires its real engineering gate before the eleven-question pilot. TAL_FRAME_ROOT can override the frame-bank location. TAL_TIMESTAMP_MANIFEST can supply a public PTS sidecar. The pilot can finish with an explicit unresolved sample when a timebase or frame is missing.

## Evidence and downstream interface

Candidate context bounds and tentative action bounds are separate. Candidate intervals link to ordered frame references, exact frame hashes, the underlying raw response and an uncalibrated search rank. Blind CSV and HTML review hide the arm name and show the frames, raw response and timestamps. Send the blind materials separately from review_unblind_key.jsonl. The reserved future evaluator export contains only candidate action intervals and their domains. Accuracy metrics remain NOT_EVALUATED.

The old temporal Stage 4 contract expects clip-local time, an explicit requirement binding and a candidate hypothesis. The independent adapter can form that hypothesis from an explicit action interval and a real Stage 4 requirement ID. Context-only candidates remain separately reviewable. Evidence verification, claim composition and publication require a separate downstream experiment.
