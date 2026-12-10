# Dense Captioning event-conditioned Stage 2

The input consists of a GT-free public question manifest, a verified plain Stage 1 bank and the public frozen V4.2 cohorts. Explicit target spans and IDs are preserved. A question requiring open event discovery is recorded for future visual evaluation. An explicit description request is audit metadata. The present experiment generates event-identification hypotheses.

## Independent event planning

DC1 reuses MC1, DC2 adds only Stage 1 requirements explicitly attributable to the current event, and DC3 reuses the frozen SG1 prompt block with the same event-local requirements. All arms use a small shared Dense task-scope instruction and the inherited minimal JSON parser. Each request contains one program-selected current event. Other events remain contextual, with no assumed order or exclusivity. Model-provided target fields do not control binding. If DC1 and DC2 receive the same inputs, the result is reused and the realized exposure is visible in the raw rows. Every legal declared event remains in the output.

## Cohorts and server execution

The frozen smoke selects the four Dense questions from V4.2.5 smoke6. The development pilot draws six GPT and six Gemini questions from dev90 at spaced event-count ranks, with stable question hash tie-breaking. Both selections retain every legal event. The CLI audit mode checks the full public task inventory without generating claims. The prepare mode seals the selected questions, their event sets and the requirement associations.

Extract the prepared Dense inputs into a new server output directory with smoke_inputs and dev_inputs as children. Activate MedVidU-cu124. Use scripts/run_dense_event_planning.sh OUT PHYSICAL_GPU all. The runner gates the 12-question pilot on the real smoke with at least 95% structural coverage in every arm, zero detected observed-video assertions and valid deterministic bindings. Candidate quality remains pending independent review. There are no model calls during replay or review. The older question-level DC0 runs remain descriptive because their cohorts, prompts and gates differ.

## Reviewing and evaluating

Review the claim and event CSV files, keeping the opaque review IDs and immutable text. The claim review uses the eight TAL claim flags. The event review uses TAL quality and usability scores plus the three Dense diagnostics. Uncertain diagnoses stay explicit. For results with no claims, mark UNUSABLE and leave the inapplicable quality scores blank. Record the reviewer ID and type. The evaluate command accepts --claim-review and --event-review with the completed tables and a new output directory. Use the blind CSV and HTML separately from the arm key.

The output reports structural and semantic event coverage, whole-question completeness, GPT/Gemini splits, question-level cost, paired intervals resampling questions, and the counts of false assertions found by automated checks or review. The planned descriptive content slots and visual event discovery remain separate follow-up experiments.
