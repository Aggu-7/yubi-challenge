# AI-assistance audit log

Running log of mistakes made by the AI coding assistant (Claude Code) and how each was caught and fixed.
Feeds the audit-log section of SUBMISSION.md.

| # | Step | Mistake | How it was caught | Fix |
|---|------|---------|-------------------|-----|
| 1 | 2 | Committed `src/voiceaudit.egg-info/` (build metadata from `pip install -e .`). | Reviewing `git status` output after the commit. | Untracked it and added `*.egg-info/` to `.gitignore` in a follow-up commit. |
| 2 | 2 | Police-mention exemption only knew "no/never/not", so "Nobody will arrest you" was flagged as a COL-14 threat (false positive). | Hard-negative unit test failed. | Added "nobody / no one / koi nahi" to the negation exemption. |
| 3 | 2 | CLI printed `₹` to a Windows cp1252 console and crashed with `UnicodeEncodeError`. | Smoke run on Windows. | CLI reconfigures stdout to UTF-8. |
| 4 | 3 | A verifier test asserted `not result` on the result object instead of `result.ok`; the object is always truthy, so the test always failed. | Test run. | Assert on `.ok`. |
| 5 | 3 | Fake heuristic judge treats "police will come to your house" as a field-visit description (COL-28 false positive on S04). | Comparing fake output with labels. | Left as is on purpose: tuning the fake to the 12 samples would be overfitting; it is reported as a known FP. |
| 6 | 4 | Review-queue cleanup used `rule_id NOT IN (NULL)` when a re-audit raised no items; in SQL that matches nothing, so stale review items would never be cleared. | Self-review of the SQL before running it. | Build the `NOT IN` clause only when there are ids; test `test_reaudit_clears_stale_review_items`. |
| 7 | 4 | Rate-limiter test expected a 20 s wait; the arithmetic was wrong (bucket was at 0, not -1000), so the correct code "failed". | Failing test, then re-derived by hand. | Corrected the expectation to 10 s with the derivation in a comment. |
| 8 | 4 | Accounting test used a scripted provider that reports 0 tokens, so `tokens_used > 0` failed. | Failing test. | Test uses the fake provider, which reports token usage. |
