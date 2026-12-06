# Pre-registration: is the member-activity signal more than size and mechanics?

Written and committed before the control was run. Follows `README.md`, where activity and size carried most of the survival signal.

**Models** (same gradient-boosted trees, rolling origin from window 10, same training cap): Size (size only), History (size, log age, log count, log lag), Activity (size, activity rank in window k, activity rank in window k-1).

**Measures.** Per origin, AUROC computed within size strata (3, 4, 5, 6-8 people; strata with fewer than 50 test groups or one class are skipped) and averaged across strata. This removes size as a source of ranking. Dataset summary is the mean over origins; block-bootstrap interval as before.

**Criteria (activity effect survives).** On at least 4 of 6 datasets:
(a) within-size AUROC of the full Rich model is at least 0.60, and
(b) Activity minus History within-size AUROC is at least +0.02 with a bootstrap 95% lower bound above 0.

**Decision.**
- Survives: the finding is "who the members are matters more than the group's own track record, beyond size", and the survival work becomes the main candidate for a paper or an extension section, scoped as within-domain with partial transfer (the transfer test already missed its bar).
- Fails: the earlier gain was largely group size and mechanics. Survival work is dropped as a paper direction; keep as a short note.

**Known limit.** Activity in window k includes the group's own events, so some of the signal can be mechanical; this control removes size but not that overlap. A permutation check of activity within size strata is reported as a secondary result.
