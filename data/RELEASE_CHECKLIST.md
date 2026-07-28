# Participant-Level Data Release Checklist

The full MDU-RiskText JSONL should be added only after every item below is
approved.

- [ ] The consent and ethics scope permits the proposed derived-data release.
- [x] The release is explicitly named as the public MDU-RiskText / MDU-RiskBench v1 bundle.
- [ ] Raw video, images, audio, OCR/ASR, and screen content are absent.
- [ ] Exact heart-rate values, app/package names, and raw questionnaire answers are absent.
- [ ] Source paths, filenames, timestamps, participant IDs, schools, classes, and locations are absent.
- [ ] Fine-grained boxes, landmarks, trajectories, frame indices, and embeddings are absent.
- [ ] Free-form appearance and scene descriptions are absent.
- [ ] Every file passes the strict privacy-field audit.
- [ ] Evidence-combination uniqueness and linkability have been reviewed.
- [ ] Splits, labels, and sample IDs match the frozen 850-participant manifest.
- [ ] The data-use agreement prohibits re-identification and consequential use.
- [ ] Checksums and a versioned release manifest have been generated.
- [ ] A named project member has completed a final manual inspection.
