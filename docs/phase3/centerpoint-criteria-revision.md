# CenterPoint rate criteria: REVISION 2 (relaxed after the results were known)

Written 2026-11-22. Scope: Phase 3a, CenterPoint (LiDAR 3D detection), TT backend on the p150a against TensorRT on the RTX 5090. Tool: `scripts/autoware/phase3_report.py`. Results page: `docs/phase3/README.md` (sections 3, 6, 15).
Evidence labels: **VERIFIED** = recomputed by the tool from stored files in this revision; **REPORTED** = taken from an earlier document and not recomputed here; **INFERENCE** = a reading of the numbers.

## Status

**PASS under the owner-revised rate criteria (REVISION 2, revised after the results were known). FAIL under the original criteria (REVISION 1, pre-registered).** Both verdicts are printed by the tool, side by side, and neither replaces the other.
The PASS holds with criterion c read as `compare_detections.py` computes it (matching on the full lists). Which reading of c to hold is owner decision 6 of `README.md` section 15 and is **not touched** by this revision: under the strict reading (only objects with score >= 0.5 on both sides are matched) c4 fails in the sample-bag base cell (margin -0.0248 against 0.02) and the exit condition would stay FAIL whatever the rate criteria say.

## 1. The decision, and what it is not

On 2026-11-22, after the results of the measurement session `p3_w1` (2026-11-21) were known, the owner decided, verbatim:

> CenterPoint에서 우리의 구현은 RTX 5090의 TensorRT 보다 느릴 수 밖에 없다. 기준을 완화해라

(Our CenterPoint implementation cannot help being slower than TensorRT on an RTX 5090. Relax the criteria.) The reasoning is the owner's: the TT path on a p150a cannot be as fast as TensorRT on an RTX 5090, so the rate criteria are to be relaxed.

- **This is a post-hoc decision.** The original criteria (`CRIT_R1`, 2026-11-21) were written before any Phase 3 data existed; the revised ones were written after the data were known. The revised verdict is not evidence that the backend got better; the numbers it is computed from are the same.
- **Nothing of the original is changed.** The original criteria, the original verdict (FAIL) and the original numbers stay in the record: the session's `report.md` / `report.json` are untouched, the README sections 3 to 8 are kept, and the tool still evaluates the original rule set on every session.
- **The rule was given by the lead after the results were known, and the implementer did not adjust it.** The numbers 1.5 and 2 were set with the failing values in view (131.9 ms, one lost frame); no calibration or independent data stand behind them. The verifier's check shows how close they sit to the data: 2 is exactly the smallest excused-output count that passes the sample bag (the lost frame is at output index 1; an index of 2 would fail, the selftest boundary), and of the measured p99 values (largest 131.9 ms) a limit of 140 ms would also have passed. The implementer implemented the rule as written and computed the verdict after the implementation; the intent behind 1.5 and 2 is not claimed here.

## 2. The revised rule

| criterion | REVISION 1 (original, pre-registered 2026-11-21) | REVISION 2 (2026-11-22, after the results) |
| --- | --- | --- |
| a1 | output period p99 <= 120 ms per cell; integrated run <= 130 ms | **a1'** output period p99 <= **1.5 x the nominal input period = 150 ms** (10 Hz lidar), the same limit in every cell. The TT output latency relative to TensorRT is not part of it |
| a2 | no client failure of any kind | unchanged |
| a3 | no TensorRT-r1 frame missing in TT from the common start on; TT starts at most 5 frames later | **a3'** missing frames are counted only **after the first 2 outputs** (of the TensorRT run r1, from the common start on): the first 2 may be missing (start-up backlog), any later one that TT lacks fails; the start-skew limit (5 frames) is unchanged |
| a4 | mean output rate >= 95 % of TensorRT (integrated run also >= 9.5 Hz, a5) | unchanged |
| b, c, d | as pre-registered | unchanged |
| reported, not gated | latency of the TT output (README section 6.3) | the median and p95 delay of TT behind TensorRT, per cell (section 5), and the margin of every rate value to its limit (section 4) |

## 3. How it is implemented (`scripts/autoware/phase3_report.py`)

- **Two dicts.** `CRIT_R1` keeps the original numbers (its body is byte-identical to the body of the old `CRIT`); `CRIT` holds the current ones (`a_period_p99_factor_of_nominal` 1.5, `a_nominal_input_period_ms` 100, `a_startup_outputs_excused` 2; everything else as before). `REVISIONS = 2`. The header of the file has a REVISION 2 block that says it was made after the results were known, quotes the owner's decision, and lists the old values.
- **Both verdicts.** `eval_a()` returns the REVISION 2 evaluation and, under `"original"`, the REVISION 1 evaluation of the same data. The report has `exit_condition` (revised) and `exit_condition_original`, a per-cell table of both verdicts, and the table of section 4 (`rate_table` in `report.json`). The console line prints both.
- **a3' needs the stamps**, not only the counts of `compare.json` (which keeps only the first 5 missing stamps and no index): the tool reads the detection-list stamps of the recorded bags (`replay_bag/`, `bag/`, sqlite3 storage, stdlib only, read-only) and checks that its count of missing frames from the common start equals the `compare.json` count; if it cannot read the bags, a3' is decided only when nothing is missing, otherwise it is UNDETERMINED (never PASS).
- **CRIT hash.** `crit_block_hash()` = sha256 of the body of the dict (the lines after the opening line, up to the closing `}`), first 16 hex characters. `phase3_report.py --crit-hash` prints both and exits 3 if one differs from the recorded value; the report prints them; the selftest tamper-checks them.

| block | sha256 prefix | note |
| --- | --- | --- |
| `CRIT_R1` (REVISION 1, original) | `98f6051607053ad9` | **computed retroactively on 2026-11-22**: the file had no hash when the window ran. VERIFIED: the body of `CRIT` in commit `84450b3` (`git show HEAD:...` before this revision) hashes to the same value, and that file has the sha256 `f3590639377a8f4e...` of the copy the window ran from (`$TTAW_HOME/tmp/frozen_p3_p3_w1/scripts/autoware/phase3_report.py`). Commit `84450b3` post-dates the measurement session (the session ran 2026-11-21 23:37 to 00:01 KST, the commit is of 2026-11-22 02:44 KST): the pre-registration evidence is the frozen copy of the scripts the session ran from, whose sha256 equals the committed file, not the commit time. `phase3b_report.py`'s method (whole block including the opening line) would give `151da5196b3f3d9e` for the old block |
| `CRIT` (REVISION 2, current) | `b888e18a29328523` | recorded when REVISION 2 was written (2026-11-22) |

- **Selftest:** `python3 scripts/autoware/phase3_report.py --selftest` PASS, 52 checks (29 before; 51 in the first version of this revision, the 52nd, the a4-only case, was added after verification, section 8). Added: the constants of both revisions; a1' with an output period p99 of 151 ms FAIL and 149 ms PASS (original FAIL in both); the integrated run under the same 150 ms limit; a3' with a frame missing at output index 5 FAIL, at index 1 PASS, at index 2 FAIL (the boundary), each with the original FAIL; a3' UNDETERMINED without readable bags when a frame is missing and PASS without bags when none is; `stamp_set_missing`; an 80 ms later TT output is reported and changes no verdict; the table, the markdown (both verdicts, the post-hoc note); the hash tamper check (one number of `CRIT` changes only its hash, one number of `CRIT_R1` changes only its hash, a change outside the blocks changes neither); `--crit-hash`. `compare_detections.py --selftest --no-ros` and `phase3b_report.py --selftest` are unaffected (PASS). No other test imports `phase3_report.py`.
- **Recomputation:** `python3 scripts/autoware/phase3_report.py $TTAW_HOME/logs/phase3/p3_w1 --out-md .../report_rev2.md --out-json .../report_rev2.json` (from the stored `compare/*/compare.json`, the stored run directories and the recorded bags of the same session `p3_w1`; no chip, no TT server, no GPU run, no container). The original `report.md` / `report.json` of the session are untouched (md5 checked); the new files are `report_rev2.md` and `report_rev2.json` next to them (outside git). The original verdicts, recomputed by the revised tool, equal the stored ones in every cell (VERIFIED).

## 4. The verdicts, recomputed (VERIFIED)

Session `p3_w1`. Percentile convention: the repository's (`pct()` in the tool: the sorted value at index round(q x (n - 1))); a linear interpolation would read 130.4 ms for the sample-bag base p99 and 105.7 ms for PandaSet 090 (REPORTED by the verification, not computed by the tool), still inside 150 ms. Margin = headroom to the limit in the unit of the value (>= 0 inside the limit, < 0 beyond it). a2 value = client-failure log lines + ERROR `/diagnostics` messages. a3 value = TensorRT-r1 frames missing in TT.

| cell | criterion | value | original limit | original margin | original verdict | revised limit | revised margin | revised verdict |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| sample bag, base | a1 output period p99 [ms] | 128.2 | <= 120 | -8.2 | FAIL | <= 150 | 21.8 | PASS |
| sample bag, base | a2 client failures | 0 + 0 | 0 | - | PASS | 0 (unchanged) | - | PASS |
| sample bag, base | a3 TensorRT frames missing in TT | 1 missing from the common start on (at output index 1); 0 counted after the first 2 outputs | 0 from the common start on | - | FAIL | 0 after the first 2 outputs | - | PASS |
| sample bag, base | a4 mean output rate TT [Hz] | 10.169 | >= 0.95 x TensorRT = 9.710 | 0.460 | PASS | >= 0.95 x TensorRT (unchanged) | 0.460 | PASS |
| PandaSet 019, base | a1 output period p99 [ms] | 104.3 | <= 120 | 15.7 | PASS | <= 150 | 45.7 | PASS |
| PandaSet 019, base | a2 client failures | 0 + 0 | 0 | - | PASS | 0 (unchanged) | - | PASS |
| PandaSet 019, base | a3 TensorRT frames missing in TT | 0 missing from the common start on; 0 counted after the first 2 outputs | 0 from the common start on | - | PASS | 0 after the first 2 outputs | - | PASS |
| PandaSet 019, base | a4 mean output rate TT [Hz] | 10.067 | >= 0.95 x TensorRT = 9.564 | 0.503 | PASS | >= 0.95 x TensorRT (unchanged) | 0.503 | PASS |
| PandaSet 090, base | a1 output period p99 [ms] | 105.6 | <= 120 | 14.4 | PASS | <= 150 | 44.4 | PASS |
| PandaSet 090, base | a2 client failures | 0 + 0 | 0 | - | PASS | 0 (unchanged) | - | PASS |
| PandaSet 090, base | a3 TensorRT frames missing in TT | 0 missing from the common start on; 0 counted after the first 2 outputs | 0 from the common start on | - | PASS | 0 after the first 2 outputs | - | PASS |
| PandaSet 090, base | a4 mean output rate TT [Hz] | 10.066 | >= 0.95 x TensorRT = 9.565 | 0.501 | PASS | >= 0.95 x TensorRT (unchanged) | 0.501 | PASS |
| integrated run (sample bag), base | a1 output period p99 [ms] | 131.9 | <= 130 | -1.9 | FAIL | <= 150 | 18.1 | PASS |
| integrated run (sample bag), base | a2 client failures | 0 + 0 | 0 | - | PASS | 0 (unchanged) | - | PASS |
| integrated run (sample bag), base | a3 TensorRT frames missing in TT | 0 missing from the common start on; 0 counted after the first 2 outputs | 0 from the common start on | - | PASS | 0 after the first 2 outputs | - | PASS |
| integrated run (sample bag), base | a4 mean output rate TT [Hz] | 10.204 | >= 0.95 x TensorRT = 9.682 | 0.522 | PASS | >= 0.95 x TensorRT (unchanged) | 0.522 | PASS |
| integrated run (sample bag), base | a5 detection-list mean rate [Hz] | 10.204 | >= 9.5 | 0.704 | PASS | >= 9.5 (unchanged) | 0.704 | PASS |
| sample bag, tiny (not gated) | a1 output period p99 [ms] | 131.2 | <= 120 | -11.2 | FAIL | <= 150 | 18.8 | PASS |
| sample bag, tiny (not gated) | a2 client failures | 0 + 0 | 0 | - | PASS | 0 (unchanged) | - | PASS |
| sample bag, tiny (not gated) | a3 TensorRT frames missing in TT | 1 missing from the common start on (at output index 1); 0 counted after the first 2 outputs | 0 from the common start on | - | FAIL | 0 after the first 2 outputs | - | PASS |
| sample bag, tiny (not gated) | a4 mean output rate TT [Hz] | 10.186 | >= 0.95 x TensorRT = 9.711 | 0.475 | PASS | >= 0.95 x TensorRT (unchanged) | 0.475 | PASS |
| PandaSet 019, tiny (not gated) | a1 output period p99 [ms] | 101.6 | <= 120 | 18.4 | PASS | <= 150 | 48.4 | PASS |
| PandaSet 019, tiny (not gated) | a2 client failures | 0 + 0 | 0 | - | PASS | 0 (unchanged) | - | PASS |
| PandaSet 019, tiny (not gated) | a3 TensorRT frames missing in TT | 0 missing from the common start on; 0 counted after the first 2 outputs | 0 from the common start on | - | PASS | 0 after the first 2 outputs | - | PASS |
| PandaSet 019, tiny (not gated) | a4 mean output rate TT [Hz] | 10.059 | >= 0.95 x TensorRT = 9.567 | 0.493 | PASS | >= 0.95 x TensorRT (unchanged) | 0.493 | PASS |
Cell verdicts (a, b, c, d; b, c, d are unchanged and PASS everywhere, c under the full-list matching): the four gated cells and the two tiny cells are **PASS under REVISION 2**; under REVISION 1 the sample bag (base and tiny) and the integrated run are FAIL and the two PandaSet cells PASS. Exit condition: **PASS under REVISION 2, FAIL under REVISION 1** (the stored verdict).

## 5. The delay of the TT output behind TensorRT (reported, not gated; VERIFIED from the recorded bags)

Method. *Integrated run:* the recorded receive time of each detection list minus its `header.stamp`; both are on the simulation clock (the bag's `/clock`), so the difference is the delay after the cloud; the TT delay minus the TensorRT-r1 delay is formed per `header.stamp`. *Standalone replays:* the recorded receive times are wall clock with an unknown offset to the 2020 stamps of the input bag, so receive time minus stamp cannot be formed; the node's own `debug/pipeline_latency_ms` (its simulation-clock time at publish minus the cloud stamp, published in the same callback) is paired with each list by receive time and then by stamp. The simulation clock ticks at about 100 Hz, so the values are quantised to about 10 ms (the replay rows read 70.0, 59.8, 40.0). "After the first 40" drops the start-up backlog (the cut-off of README section 6.3, the 40th common stamp).

| cell | paired outputs | median delay after the cloud stamp, TT / TensorRT r1 [ms] | TT minus TensorRT per stamp, p50 / p95 [ms], all outputs | the same after the first 40 outputs | difference of the two medians [ms], all / after the first 40 | median delay after the first 40, TT / TensorRT r1 [ms] |
| --- | --- | --- | --- | --- | --- | --- |
| sample bag, base | 258 | 268.8 / 189.1 | 70.0 / 140.0 | 70.0 / 110.0 | 79.8 / 79.2 | 268.3 / 189.2 |
| PandaSet 019, base | 78 | 93.0 / 52.9 | 40.0 / 40.1 | 40.0 / 40.0 | 40.1 / 40.0 | 92.7 / 52.6 |
| PandaSet 090, base | 78 | 94.0 / 53.7 | 40.3 / 40.4 | 40.3 / 40.3 | 40.3 / 40.3 | 93.3 / 53.0 |
| integrated run (sample bag), base | 261 | 279.8 / 187.4 | 81.3 / 213.6 | 81.3 / 131.9 | 92.4 / 87.9 | 276.5 / 188.6 |
| sample bag, tiny (not gated) | 257 | 249.2 / 188.8 | 59.8 / 89.8 | 59.8 / 69.2 | 60.3 / 59.5 | 248.6 / 189.1 |
| PandaSet 019, tiny (not gated) | 78 | 92.0 / 52.9 | 40.0 / 40.2 | 40.1 / 40.2 | 39.1 / 39.6 | 92.2 / 52.6 |
**How it relates to the "about 89 ms" of the task text and the earlier docs.** The README (sections 6.3, 12, 15) quotes "88 to 94 ms later" for the CenterPoint output in the stack: the difference of the two runs' median delays after the cloud stamp, **87.9 ms** from list index 40 on (276.5 against 188.6) and **92.4 ms** over all lists (279.8 against 187.4; 93.3 against the second TensorRT run), "about 89 ms" being a rounded figure given with the task, not a value computed here (the computed values are 87.9, 81.3 and 92.4 ms depending on the statistic; this revision writes "about 88 ms (median difference 87.9 ms from output 40 on)"). It is a difference of medians. The median of the per-stamp differences is **81.3 ms** (p95 131.9 ms after the first 40 outputs, 213.6 ms over all outputs including the start-up backlog, max 416.6 ms over all, 152.3 ms after the first 40): the two statistics differ because the distribution of the difference is skewed. In the standalone replays the delay is smaller (sample bag 70 to 80 ms, PandaSet 40 ms: roughly the TT node callback minus the TensorRT callback, README section 7).

## 6. Honest limits

1. **A post-hoc relaxation.** The data were known; the owner chose the new limits for a stated reason (the TT path cannot match an RTX 5090), not because a measurement gave them. The PASS is a statement about the new rule. The only cells that changed verdict are the sample bag (base and tiny: a1 and a3) and the integrated run (a1); PandaSet passed before.
2. **The input itself fails the original limit.** The sample bag's own storage-time period has p99 131.8 ms and TensorRT 132.1 ms against 120 ms (README section 6.3, REPORTED): the original a1 could not be passed on that input by any node that publishes when a cloud arrives. That is a flaw of the original criterion, independent of this decision.
3. **What the relaxed rule would not have caught.** (a) A period p99 of up to 150 ms: a stall of up to 150 ms in every hundredth output passes; the tightest margin is 18.1 ms (integrated run), 21.8 ms (sample bag base). (b) The integrated run's **p99 excess is real and now passes**: p99 131.9 ms against 122.0 / 122.1 ms for the two TensorRT runs, 7 of 260 periods of 125 ms or more against 1 and 3 (README section 6.3, REPORTED); a limit at 130 ms flagged it, the revised rule does not. (c) **Latency**: a mean rate and a period distribution that are kept say nothing about a constant delay; the TT output is later by about 88 ms (median difference 87.9 ms from output 40 on, section 5) and the tracker input by about 60 ms (REPORTED, `monitor.json`), and the tracker runs without delay compensation here (effect on tracking not measured). **The delay of about 88 ms is a real cost of the TT path**, not an artefact of the criteria, and no criterion gates it. (d) A frame lost in the first two outputs: a3' excuses it by construction; the mechanism (a queue overflow while the node waits for the first transform) is an inference from receive times (README section 6.3), not a traced cause, and the integrated run lost none.
4. **What is unchanged and still limits the claim.** One window, one machine, one TT repeat per cell and two TensorRT repeats: observations, not distributions; the noise floor rests on one pair per cell. Accuracy against labels was not measured. The reading of c (decision 6), the shutdown race of the integrated stack (section 8 of the README), and the open items of README section 15 are untouched by this revision.
5. **The rule is not a guarantee for a new run.** 1.5 x nominal is the lead's rule; no data were used to set it, so it has no calibration behind it either.

## 7. Where this is recorded

`scripts/autoware/phase3_report.py` (header REVISION 2, `CRIT_R1`, `CRIT`, `--crit-hash`, selftest); `docs/phase3/README.md` (status, section 3.1, 6.4, 15, 16); `docs/phase3/centerpoint-backend.md` (section 7); `PLAN.md` (Phase 3, Korean); the session files `report_rev2.md` / `report_rev2.json` (outside git).

## 8. Corrections after verification

An independent verification (task V) recomputed every 3a cell from the stored bags with its own code and found the numbers, the original REVISION 1 evaluation, the hashes and the tool consistent; it found stale prose and a selftest gap. Each finding was checked against the files before acting. No finding changed the revised rule of the lead (1.5 x nominal, 2 excused outputs, a2/a4/b/c/d unchanged), any number or the CRIT bodies (hashes unchanged: `--crit-hash` exit 0, 98f6051607053ad9 and b888e18a29328523).

| id | verdict | what was done |
| --- | --- | --- |
| V1 | fixed | `PLAN.md`, the CenterPoint result bullet: "the verdict is the same under either reading (fails by a)" now says that this holds for the original criteria only, and that under the relaxed criteria the reading of c decides (full-list matching PASS, strict reading FAIL by c4). Confirmed by grep: the sentence was unqualified and contradicted the next bullet |
| V2 | fixed | `PLAN.md`, "decisions that need the user", first bullet: now says that the original rate criterion fails either way, that under the relaxed criteria decision 6 (the reading of c) decides the exit verdict |
| V3 | fixed | `README.md` section 12, item 18: the same correction (original criteria FAIL by a under either reading; REVISION 2: the reading of c decides) |
| V4 | fixed | the claim "not tuned / not chosen to make a cell pass or fail / computed once" was an assertion about intent that no file can show, and the numbers sit close to the data (2 is the smallest excused count that passes the sample bag: index 1 passes, 2 fails; a 140 ms limit would also have passed every measured p99). Reworded in section 1 above, in the tool header and in `README.md` section 3.1 to: given by the lead after the results were known, the implementer did not adjust it, set with the failing values in view, no calibration behind it. (The sentence "they are not tuned afterwards" in the header text of REVISION 1 refers to the original, pre-registered criteria and is kept) |
| V5 | fixed for the files of this task; rejected for others | the user's request was to replace "chip window" and the tail wording. Replaced everywhere in `PLAN.md` ("칩 창" and the bare "창" for a session -> "칩 측정 세션" / "측정 세션", including the YOLOX lines 77, 80, 81, 85, 101, 218: they are wording only, no number), `docs/phase3/README.md`, `centerpoint-backend.md`, this document and `phase3_report.py` (comments and the report heading "Chip measurement sessions", with its selftest check). "tail" became "the upper end of the period distribution (p99)" / "p99 excess". `README.md` now says once, at the top, that "the window" is short for "chip measurement session" (the identifiers `p3_w1`, `p3b_w1` keep their letters). **Not changed:** other tasks' and other phases' files (`yolox-backend.md`, `yolox-design.md`, `phase3b_*`, bevdet/bevformer files, phase0 to 2 docs, other scripts) and `phase3_matrix.sh` (a recorded harness: only the comment of V9 was fixed there); those still say "chip window" and should be done by their owners or in a separate pass |
| V6 | fixed | `README.md` section 18 table (the PLAN wording row) and `PLAN.md` line 101 (YOLOX result paragraph): "failed" / "미충족" now says "under the original pre-registered criteria" and that the owner-relaxed criteria (after the results) pass |
| V7 | fixed | the header named `CRIT["a_nominal_period_ms"]` and `CRIT["a_startup_outputs_excluded"]`; the real, hashed keys are `a_nominal_input_period_ms` and `a_startup_outputs_excused`. Comment only; CRIT bodies untouched |
| V8 | fixed | selftest case added: a TT output period of 110 ms (9.09 Hz, below 95 % of TensorRT) has p99 110 ms, inside both limits, so only a4 can fail; revised and original verdicts and both exit conditions must be FAIL. VERIFIED with a mutant (a4 removed from the revised verdict, scratchpad copy): the selftest now fails on it (1 FAIL). Selftest now 52 checks |
| V9 | fixed | `phase3_matrix.sh` line 16 (comment only): the report applies the criteria of REVISION 1 (pre-registered) and REVISION 2 (relaxed after the results), both verdicts printed. `bash -n` ok |
| V10 | fixed | `PREREGISTERED_CRIT_SHA16` renamed `CRIT_SHA16_RECORDED` (it is used only inside `phase3_report.py`; `phase3b_report.py` and `phase3c_report.py` have their own constants of that name, untouched), with a comment that only entry [1] predates the data (retroactively hashed) and [2] belongs to the post-hoc revision |
| V11 | fixed | section 3 above: commit `84450b3` (2026-11-22 02:44 KST, checked with `git log`) post-dates the measurement session (2026-11-21 23:37 to 00:01 KST); the pre-registration evidence is the frozen copy the session ran from, whose sha256 equals the committed file |
| V12 | fixed | "about 89 ms" was a rounded figure from the task text, not a computed value (computed: 87.9 ms median difference from output 40 on, 81.3 ms per-stamp median, 92.4 ms over all outputs). `PLAN.md`, `README.md` status table (line 30), `centerpoint-backend.md` and section 5/6 above now write "about 88 ms (median difference 87.9 ms from output 40 on)". The quotation of the earlier "about 89 ms" in README 6.3/section 6.4 as a quotation is kept. The percentile convention is named in section 4 |
