# Phase 5: Machine 1 cycling rehearsal (`ttaw-rehearsal`) - working page

Written 2026-11-24 for PLAN.md Phase 5 on Machine 1. **This page describes a tool that was built and tested chip-free, the procedure for the lead, and the pre-registered readiness checklist. It contains no measurement; the result sections at the end are empty on purpose. The first chip session (`w2`, 2026-11-24, verdict NOT READY) is written up in `docs/phase5/results.md`; the page below was not edited with results.**

Evidence tags used on this page: **VERIFIED** = seen in this repository, or in the output of a chip-free command run for this page; **REPORTED** = taken from a cited document, from a lane report or from the lead's brief, not re-checked here; **INFERENCE** = derived, not measured; **NOT RUN** = no run exists.

## Status

| Item (PLAN.md Phase 5) | State | Where |
| --- | --- | --- |
| 1. Cycling rehearsal that swaps every module to its Tenstorrent backend in turn | **Run twice. `w3` (2026-11-25, 3 cycles over all five modules plus the side swap, 41.7 minutes of exclusive chip use in two stretches; one interruption and resume, recorded): all five modules have 3 ok runs, the computed verdict is READY WITH FLAGS (`results-w3.md`).** The first session: `w2`, 2026-11-24, 3 cycles over all five modules plus one BEVFormer `accurate` to `fast` side swap, 26.5 minutes of exclusive chip use. Four modules have 3 ok runs; YOLOX has 3 `bad_result` runs (a once-per-run timeout, cause not established). Only the Diffusion Planner and CenterPoint have an integrated launch; YOLOX, BEVDet and BEVFormer ran as bag replay with the TT node, GPU hidden. In `w2` the restore path of the harness was not exercised on hardware; in `w3` it ran twice and was verified | `results-w3.md`, `results.md`, sections 1, 4, 5 |
| 2. Measure the model-swap time (server restart plus node restart) | **Measured once (N=3 per module, N=1 side swap, Machine 1).** Server part 12.6 to 16.4 s; server plus node restart 24 s (YOLOX) to 67 s (BEVFormer), dominated by the node for the replay modules. Host stack was not the validated one (deviation) `w3` (same procedure, other kernel module, a busier host): server part 17 to 28 s, server plus node restart 33 s (YOLOX) to 77 s (BEVFormer) in the medians; not comparable one to one with `w2`, see `results-w3.md`. | `results-w3.md`, `results.md`, section 2 |
| 3. Demo dashboard draft (chip layout diagram, per-module latency) | A generator and a committed draft exist. The draft was made without a Phase 5 session: every Phase 5 cell reads "not measured", the reference numbers come from earlier phases with their sources, and the page says DRAFT | `scripts/tt/ttaw_dashboard.py`, `docs/phase5/dashboard-draft.html` |
| Exit condition (ready to move to the QB2 phases) | **The computed verdict of `w3` is READY WITH FLAGS** (flag R6: the host load when the swaps started; every other item passes; D1 to D8 stay open). The verdict of `w2` was NOT READY (failed R1, R4, R10, R11). A computed READY is a statement about the rehearsal, not about QB2 hardware; moving to Phase 6 stays the decision of the lead and the owner | `results-w3.md`, `results.md` |

## 1. Scope and honest limits

**What a Machine 1 rehearsal is.** One measurement session on Machine 1 (RTX 5090 and ONE p150a, chip 0). The five modules are served one after another on chip 0: Diffusion Planner, CenterPoint `base`, YOLOX, BEVDet, BEVFormer `accurate`, in this order, for N=3 cycles, then ONE side swap BEVFormer `accurate` to `fast` (N=1). For every module the harness stops the incumbent server, starts the next one (three separately timed calls, section 5), runs the module's node on the TT backend with the GPU hidden, and extracts numbers from what the run left behind. It is **single or few runs: one machine, one session, not statistics.** Every number carries its N; across cycles the report shows min, median, max and the raw list, and never a p99 of N=3 values.

**What it is not.**

- **Not QB2 hardware.** No chip above 0, no layout `qb2`, no second server at the same time (`scripts/tt/ttserve.sh` blocks a second `tt-model-*` container, `docs/phase4/README.md` section 3 and request 1: **REPORTED**).
- **Not concurrency.** Nothing here measures four servers at once, the host CPU shared by four servers and the Autoware stack, or concurrent latency against solo latency. Every number is solo on chip 0. **QB2 and concurrency are unverified.**
- **Not accuracy, and not a Phase 3 acceptance criterion.** No detection or trajectory is compared with a reference. The numbers are never compared across modules and never mixed into Phase 3 columns.
- **Not an integrated launch for YOLOX, BEVDet and BEVFormer.** Only the Diffusion Planner (`launch planning`) and CenterPoint (`launch logging`) have one (`docs/phase4/README.md` section 2: **REPORTED**). YOLOX, BEVDet and BEVFormer are bag replays through `scripts/autoware/replay_*.sh` with the TT node in a container without the GPU. CenterPoint can instead be run as a bag replay (`session-begin --cp-node replay`, recorded as a deviation).
- **Not the QB2 scene time.** On Machine 1 a swap stops the only server and nothing else runs. The result is a baseline for the QB2 "replace one chip, three keep running" scene (PLAN.md Phase 5, second checkbox), not that scene's time. The design calls it an upper-bound-like baseline (**INFERENCE**: the whole stack is down and nothing else competes for the host); whether QB2 numbers come out higher or lower is not measured.
- **The bag lead-in is an artefact.** BEVDet and BEVFormer replays play a bag that starts 10 and 13 seconds before its first image. The lead-in and the player delay are printed as `bag_lead_s` beside the swap estimate and are never added into it: the bag lead-in is subtracted from the swap estimate, not hidden.
- **The restored session is not identical.** The harness restores the owner's standard session afterwards (section 8), but pose, goal, AUTO state, the objects the owner added in RViz and the RViz view state are lost (section 9).

**Owner decisions in force (2026-11-23; REPORTED, the lead's brief).** The owner allows taking everything down for the chip session (their planner server container `tt-model-diffusion-planner-p150-default` and the RViz and simulator container `ttaw-aw-viz`) and a clean start. The lead runs the chip session after this build wave and restores a standard session afterwards.

**Phase 4 decisions that stay open.** BEVFormer demo profile accurate or fast: the cycles run on `accurate`, one `accurate` to `fast` swap is measured on the side (N=1). BEVDet request deadline 300 ms is an unmeasured draft (`docs/phase4/README.md` section 9 item 4: **REPORTED**): the rehearsal runs on it and does not settle it. Both are listed under D8 in section 7.

**READY means.** `READY is a statement about the rehearsal (procedure and data complete), not about QB2 hardware: moving to Phase 6 stays the lead's and the owner's decision.` (`config/ttaw_p5_plan.json`, `readiness.readiness_meaning`). The scope sentence printed with every verdict: `Machine 1, one p150a (chip 0), N=3 cycles, one session, single or few runs; nothing about QB2 hardware, concurrency, accuracy or any Phase 3 criterion.`

## 2. What was and was not run in the build wave

### 2.1 What was built

Thirteen new files and one allowed edit, in six disjoint lanes. Nothing of Phase 4 was edited: `scripts/tt/autoware_tt.py` has no new verb, and `README.md`, `PLAN.md`, `docs/phase0` to `docs/phase4` and `scripts/tt/ttserve.sh` are untouched (**VERIFIED** at the time of writing with `git status --short`: only new Phase 5 paths are listed as untracked and no tracked file shows as modified). The three Phase 4 suites therefore do not depend on any Phase 5 file.

| Path | Lane | Content |
| --- | --- | --- |
| `bin/ttaw-rehearsal` | L2 | the one command: sources `scripts/env.sh`, checks python3 >= 3.8, runs `scripts/tt/ttaw_p5.py` |
| `scripts/tt/ttaw_p5.py` | L2 | the operator CLI: the verbs of section 3 |
| `scripts/tt/ttaw_p5_lib.py` | L1 | shared contract: constants, plan loader, fake guard, call allow-list, session store, line-stamped child runner, swap arithmetic, docker and HTTP helpers, health poller, chain pins |
| `config/ttaw_p5_plan.json` | L1 | the plan as data: order, cycles, recipes, marker regexes, thresholds, segment definitions, the pre-registered readiness block, chain globs. It holds no measured result |
| `scripts/tt/ttaw_p5_extract.py` | L3 | what one node run left behind turned into numbers: marker timing, a read-only rosbag2 (sqlite3) reader, the GPU-hidden verdict, the server access log |
| `scripts/tt/ttaw_p5_report.py` | L3 | `results.json`, `readiness.json`, `summary.md` from one session directory; the verdict is computed there |
| `scripts/tt/ttaw_dashboard.py` | L4 | the dashboard generator and its verifier (`--verify`, `--check`, `--check-sources`, `--contrast`) |
| `docs/phase5/reference_numbers.json` | L4 | curated reference numbers of earlier phases, each with its source, for the draft |
| `docs/phase5/dashboard-draft.html` | L4 | the committed draft snapshot (no Phase 5 data) |
| `scripts/tt/ttaw_p5_testkit.py`, `scripts/tt/test_ttaw_p5.py`, `scripts/tt/test_ttaw_p5_report.py` | L5 | fakes and the two chip-free Phase 5 suites |
| `scripts/tt/test_autoware_tt_docs.py` | L5 | the one allowed edit: its allowed-path check learns the Phase 5 file map |
| `docs/phase5/README.md` | L6 | this page |

### 2.2 What was run (all chip-free)

Everything below ran with `AUTOWARE_TT_NO_CHIP=1`, on 2026-11-24, by the author of this page, and **no server, container or chip was started, stopped or opened**. The Phase 5 verbs run here changed nothing.

| Command | What it printed |
| --- | --- |
| `bin/ttaw-rehearsal -h` and `bin/ttaw-rehearsal VERB -h` for all 13 verbs | the help of each, exit 0; every command and flag shown in sections 3 and 8 was taken from them |
| `bin/ttaw-rehearsal plan` | the 40 steps (takedown, 5 warm, 3 cycles of 5 swaps and 5 node runs, the side swap and its node run, `final.stop`, `restore`), every argv, the planning figure of 45 to 75 minutes with the hold limit of 150, the readiness list, the scope sentence; exit 0. Line 2 prints `readiness fingerprint 1b6523c876619625` |
| `bin/ttaw-rehearsal` with `--dry-run` for `check`, `session-begin`, `takedown`, `warm`, `swap planner`, `run-node yolox`, `drive`, `run`, `session-end`, and `status` | each exit 0 and printed what it would do; the listing of `$TTAW_HOME/logs/p5_*` was identical before and after, so nothing was written |
| `bin/ttaw-rehearsal --session <id> session-begin` and `bin/ttaw-rehearsal takedown`, without `--dry-run` | exit 3, `REFUSED: AUTOWARE_TT_NO_CHIP=1: ... needs the chip and is refused; nothing was started or changed`; no session directory appeared |
| `lib.plan_problems(plan)` on `config/ttaw_p5_plan.json`, `lib.readiness_fingerprint(plan)` | no problem; fingerprint `1b6523c876619625` |
| `python3 -B -I scripts/tt/ttaw_dashboard.py --verify docs/phase5/dashboard-draft.html`, then `--check docs/phase5/dashboard-draft.html`, then `--check-sources` | `34 checks, 0 failed`; `up to date`; `152 checks, 0 failed` |
| the three Phase 4 suites (`test_autoware_tt.py`, `test_autoware_tt_cli.py`, `test_autoware_tt_docs.py`), run again after the integration fixes below with `python3 -B -I` | 612, 424 and 114 checks passed, no FAIL, no SKIP, all exit 0 |
| the two Phase 5 suites `test_ttaw_p5.py` and `test_ttaw_p5_report.py`, run after the integration fixes below (fakes only: a stub docker, a fake ttserve, fake node scripts, a temporary `TTAW_HOME`; the suite also checks that the real `$TTAW_HOME` and `~/.cache` are unchanged) | `test_ttaw_p5: 654 checks passed (0 skipped)` and `test_ttaw_p5_report: 588 checks passed (0 skipped)`, both exit 0 |
| `bin/ttaw-rehearsal --session fixchk1 check` with `AUTOWARE_TT_NO_CHIP=1` on Machine 1, read-only (it writes only its own `$TTAW_HOME/logs/p5_fixchk1_chk<UTC>/`) | `PASS 28  WARN 5  FAIL 1`; `nodes.dry_run` PASS (`5 of 5 recipes accepted by their scripts`); the one FAIL is `chip.mesh_state` (section 8.0 step 5); exit 3, nothing touched. Before the fix `nodes.dry_run` FAILed on the real machine and refused every session |
| a script of the author (outside the repository) over this page | ASCII only, no coined banned term, every segment name and readiness id present, the fingerprint line equals the recomputed value, every `bin/ttaw-rehearsal` command shown parses with the real argument parser, the result sections hold no digits. The committed lint is lane L5's |

**REPORTED, not re-run here.** The lanes ran scratch checks of their own files against fake servers and a fake docker (lane reports of this wave). The lead runs all five suites again in step 0 of section 8.

### 2.2.1 Integration fixes after the first suite run

The first run of the two Phase 5 suites showed 3 FAILED checks and the online `check` showed a refusal. Five fixes, each with a check that fails on the old behaviour (negative controls were run against a copy of the code):

1. `nodes.dry_run` failed on Machine 1: `parse_delegation` could not read the `launch --dry-run` line `autoware-tt: delegating with TTAW_AW_IMAGE=ttaw-autoware:humble-2.0.0-dp: ARGV`, because the image tag holds a colon. The pattern now takes everything up to the first `: `.
2. A chip left in the state `mesh still dirty, reboot the host before the next boot` by an unclean stop BEFORE the session had no check row: the first boot would have been retried once on a possibly wedged chip. New row `chip.mesh_state`, new flag `--ack-dirty-mesh`, and exit 7 with no retry on any failed first boot of an acknowledged session (section 8.0 step 5). The row reads log files only.
3. R10 of the report listed a `cache-check` with exit 1 (a model is not WARM, its documented answer) as a Phase 4 defect candidate. Exit 1 of `cache-check` is now a normal answer, like exit 1 of `launch`.
4. `report --dry-run` and `dashboard --dry-run` ignored the flag and wrote their files, which then blocked the real `report` (it refuses to overwrite `results.json`). Both now print what they would write and write nothing; the refusal text names `--out DIR` only.
5. An unexpected exception in a hand-walked verb (`session-begin`, `takedown`, `warm`, `swap`, `run-node`, `session-end`) ended with a bare traceback and exit 1 and no hint while the owner's stack was down. Every verb now ends such an error with exit 4, the traceback in `orchestrator.log` and on stderr, and the `OWNER STACK DOWN ... session-end --restore-only` lines.

### 2.2.2 Dry-run fixes (second integration pass)

A dry run of a clean 3-cycle session against the fakes (real `ttaw_cache`, real ini, fake servers) and a review of the queued-start path against `scripts/tt/ttserve.sh` gave two findings. Each was checked first, then fixed, each with checks that fail on the old behaviour:

1. **Warm was judged per package, not per profile the plan serves.** `warm <spec>` boots one profile (`centerpoint:base`, `bevformer:accurate`), while the ini lists `base tiny` and `accurate fast` as warm profiles, so `cache-check` keeps CenterPoint and BEVFormer at PARTIAL after a correct warm step. The old harness turned that into two `[numeric]` deviations ("still not WARM after the warm step") and a `cache_not_warm` flag on every CenterPoint and BEVFormer cell. Now the judgement is per served profile (`served` block of `warm_summary.json`, section 8.4): only the side swap `bevformer:fast` carries `cache_not_warm`, and the deviation remains for a served profile that really has no record (a `warm --skip` on cold caches, checked). A deviation line containing the word warm also tells the report that a missing warm record is explained, so a benign line there would have hidden a real gap.
2. **The queued-start behaviour of the fake and of this page was the opposite of the script.** `ttserve.sh start --wait N` CANCELS a still-queued holder when the wait ends; only a holder that is already past the lock (phase `serving`) keeps booting. The fake kept the queue alive, so `late_ready` was validated for a case that cannot happen. The fake now cancels (phase `aborted`), the modes that really outlive the wait are `slow`, `slow_fail` and `slow_timeout`, and the suite has scenarios `queue` (cancelled, one retry, ok) and `queue2` (lock busy twice: exit 6, no holder left, owner restored). Section 5.1 item 7 and section 8.9 (worst case 2 x 1500 s, and how long a signal takes) were corrected. Not changed: the one-retry rule for a cancelled queue, which is the lead's call. No real ttserve was run; the script behaviour is **REPORTED** from reading it.

Result of the suites after these fixes (chip-free with `AUTOWARE_TT_NO_CHIP=1`, run one after another with no concurrent edit; **VERIFIED** in this pass): `test_ttaw_p5` 697 checks passed (was 654: the new checks are the per-profile warm judgement, the `warm --skip` negative control, one mutation, and the slow, queue and queue2 scenarios), `test_ttaw_p5_report` 588, and the three Phase 4 suites 612, 424 and 114, all exit 0 with no FAIL and no SKIP. `docs/phase5/dashboard-draft.html` was rendered again because the plan note of `lock_pending_cap_s` changed (the page records the plan's sha256; `--check` says up to date, `--verify` 34 checks, 0 failed). The readiness fingerprint is unchanged. A first full run of `test_ttaw_p5` that overlapped edits of pinned files failed 5 checks of the crash scenario through chain drift (self-inflicted: the files changed under a running session); alone the scenario passes. No chip, server or container was touched.

### 2.3 NOT RUN

- **Any real `up`, `down`, `switch`, `warm`, `launch`, `takedown`, `session-begin`, `run`, `drive`, `swap`, `run-node` or `session-end` on Machine 1.** No chip session, no unclean stop of the owner's planner server, no restore of the owner's stack, no node run of any module under this tool.
- **Every number in a result section.** There is none (section 12).
- `check` without `--dry-run` (it writes a directory under `$TTAW_HOME/logs/`; it is read-only otherwise and the lead runs it in step 1).
- The extractors on a real Phase 5 run directory: none exists. Lane L3's own checks are **REPORTED** (scratch checks on fixtures and on records of a fake session); this page did not repeat them.
- Anything about the dashboard from a real session: `ttaw-rehearsal dashboard` has no Phase 5 `results.json` to read.

## 3. The verbs

One entry point: `bin/ttaw-rehearsal [--session ID] [--plan FILE] [--fake] [--dry-run] [--set KEY=VALUE] [--json] VERB [FLAGS]` (the global options may stand before or after the verb; `--set` and `--fake` are for fake sessions only). Every verb prints a `next:` line, refuses before it changes anything, and accepts `--dry-run`. The session id is a bare id matching `^[a-z0-9][a-z0-9_.-]{0,30}$` (default: the UTC time as `YYYYMMDDTHHMMSSZ`); a repeat is a new id, an existing non-empty session directory is refused.

| Verb | What it does | Flags | Needs the chip |
| --- | --- | --- | --- |
| `plan` | prints the order, every step id, every argv, the planning figures and the readiness list; writes nothing | `[--cycles N] [--side-swap yes\|no] [--json]` | no |
| `check` | read-only rows PASS, WARN, FAIL or SKIP, written to `$TTAW_HOME/logs/p5_<id>_chk<UTC>/`; any FAIL is exit 3 and nothing was touched | `[--offline] [--ack-dirty-mesh] [--json]` | no (read-only docker and HTTP GET) |
| `session-begin` | runs the check rows, creates the session directory, records what the owner has running, the exact restore commands and the chain pins; **stops nothing** | `[--cycles N] [--cp-node integrated\|replay] [--side-swap yes\|no] [--chip-lock PATH] [--allow-uncommitted] [--snapshot-objects] [--ack-dirty-mesh]` | reads only; refused under `AUTOWARE_TT_NO_CHIP=1` |
| `takedown` | consumer first: `docker stop -t 30 ttaw-aw-viz`, then `autoware_tt.py down diffusion-planner --include-foreign`; creates `HOLD_HEAVY` when absent; verifies the chip is free | `[--only viz\|planner]` | yes |
| `warm` | `cache-check`, then `warm <spec>` for every spec whose served profile is not warm (section 8.4), then `cache-check` again | `[--skip]` | yes |
| `swap MODULE` | `steps` (default): `down <from>`, `up <to> --no-request`, `up <to>` as three timed calls; `switch`: `switch <to> --yes` (used for the side swap) | `[--cycle K] [--via steps\|switch]` | yes |
| `run-node MODULE` | one node run on the running server, GPU hidden, extraction, server access capture | `[--cycle K]` | yes (the server) |
| `drive` | warm, the cycles, the side swap and the end of the session, in try/finally; `--resume` skips completed steps | `[--cycles N] [--resume] [--max-hold-min M] [--load-max L] [--load-wait S] [--no-restore] [--reason TEXT] [--side-swap yes\|no] [--allow-drift]` | yes |
| `run` | `session-begin` + `takedown` + `drive` in ONE unattended process | `[--cycles N] [--cp-node integrated\|replay] [--side-swap yes\|no] [--chip-lock PATH] [--allow-uncommitted] [--snapshot-objects] [--ack-dirty-mesh] [--max-hold-min M] [--load-max L] [--load-wait S] [--no-restore] [--reason TEXT] [--allow-drift]` | yes |
| `session-end` | final stop, release the hold, restore the owner's stack, verify, print OWNER ACTION NEEDED; `--restore-only` skips the final stop (recovery) | `[--restore-only] [--no-restore] [--reason TEXT] [--chip-lock PATH]` | yes |
| `status` | the first line says OWNER STACK DOWN while a restore is pending; then the next step and what runs | `[--json]` | no |
| `report` | delegates to `scripts/tt/ttaw_p5_report.py`: `results.json`, `readiness.json`, `summary.md` | `[--out DIR]` | no |
| `dashboard` | delegates to `scripts/tt/ttaw_dashboard.py`, then its `--verify`: `dashboard.html` | `[--out FILE] [--lang en\|ko]` | no |

MODULE is one of `planner centerpoint yolox bevdet bevformer bevformer-fast`; the last one is the side step (`swap bevformer-fast` defaults to `--via switch`, every other module to `--via steps`).

The lead can run `run` in the background (about 45 to 75 minutes of exclusive chip use, the lead's planning figure, not a criterion) or walk the verbs by hand. Both write the same step records. A manual walk may stop `drive`, run `swap` and `run-node` by hand, then `drive --resume`: a completed step is skipped; if a swap succeeded and its node run failed, resume runs only the node run and the record shows the larger gap.

### 3.1 Exit codes

| Code | Meaning |
| --- | --- |
| 0 | done |
| 1 | done, but at least one node run was `bad_result` (the numbers are kept) |
| 2 | usage |
| 3 | REFUSED, nothing changed: also `AUTOWARE_TT_NO_CHIP=1` for a chip verb, a failed check row, the fake guard, a changed `TTAW_CHIP_LOCK`, drift of a pinned file in a single verb |
| 4 | a step failed (infrastructure or boot); the restore was attempted. Also an unexpected error in any verb (a bug, a full disk): the traceback is in `orchestrator.log` (when the session can be read) and on stderr, and while the owner's stack is down the last lines say `OWNER STACK DOWN` with the `session-end --restore-only` command. Exit 1 is never used for an error |
| 5 | deferred: the hold limit, the load policy or chain drift stopped NEW work; the rest is `not_run` with the reason; restored |
| 6 | two infrastructure failures in a row; the stage stopped; restored |
| 7 | the chip is unusable after the take-down: the first boot after an unclean stop failed (for example `could only pin N of M pages`), or any first boot failed after a mesh that the stop logs already called dirty BEFORE the session (acknowledged with `--ack-dirty-mesh`); no retry loop; one restore attempt; the last lines say a host reboot by the owner may be needed |
| 8 | a server may still hold the chip: the planner is NOT restarted; the manual command is printed |
| 9 | the planner restart failed in the restore |
| 10 | the RViz restore failed while the planner server is healthy |
| 130, 143 | interrupted by INT, or by TERM or HUP; restored |

`report --dry-run` and `dashboard --dry-run` print what they would write and write nothing; `report` on a session directory that already holds `results.json` is refused (exit 3, also with `--dry-run`) and names `--out DIR`, the only second-pass option of the wrapper.

`report` has its own codes: 0 = verdict computed (also NOT READY), 3 = the plan file differs from the sha256 recorded at session-begin (results are written, the verdict reads `PLAN CHANGED AFTER SESSION BEGAN`) or an existing `results.json` would be overwritten, 2 = usage or no session.

### 3.2 Environment

- `TTAW_HOME` and `TTAW_CHIP_LOCK`: the wrapper sources `scripts/env.sh`, which puts the real rootless Docker first on `PATH` and keeps a `TTAW_CHIP_LOCK` the caller set. The lock path is recorded with its inode in `session.json` and passed identically to every child, in the cycles and in the restore. **Every verb after `session-begin` refuses with exit 3 when `TTAW_CHIP_LOCK` differs from the recorded value** and prints the `export` line to use. Each Bash call of the lead is a fresh shell, so the value must be on every command line (or in `env.local.sh`); see section 10.
- `AUTOWARE_TT_NO_CHIP=1`: `session-begin`, `takedown`, `warm`, `swap`, `run-node`, `drive`, `run` and `session-end` exit 3 (**VERIFIED** for `session-begin` and `takedown`; the others by reading the code). Allowed: `plan`, `check --offline`, `status`, `report`, `dashboard`, any `--dry-run`. Unset it in the shell of the chip session.
- Fake sessions only (refused otherwise with exit 3): `--fake`, `AUTOWARE_TT_TTSERVE`, `TTAW_P5_NODE_SCRIPTS`, `TTAW_P5_RUN_RVIZ_SIM`, `TTAW_P5_FAKE_*`, `TTAW_P5_CLOCK_FILE`. The fake guard requires a stub ttserve, a temporary `TTAW_HOME`, `HOME`, `TTAW_CHIP_LOCK`, `TTAW_STAMP_DIR` and `TTAW_TTM_CACHE_ROOT`, a stub `docker`, and every layout port overridden away from 20000. A fake session carries `fake=true` everywhere, the report and dashboard print `STUB / FAKE SESSION - NOT A TT RESULT`, and no readiness item is evaluated.

### 3.3 Safety rules of the tool

- The chip is reached only through `scripts/tt/autoware_tt.py` (verbs `plan url status cache-check warm up down switch launch`, always with an explicit `MODEL:PROFILE`) and, once, as the single take-down fallback, `scripts/tt/ttserve.sh stop diffusion-planner` (only when the CLI refuses with exit 3 and nothing was stopped; recorded as a deviation and as a Phase 4 defect candidate).
- Every external call goes through one helper that checks an allow-list and writes the argv to `events.jsonl`. Allowed docker verbs: `version info ps inspect top logs images network`, `stop` (only `ttaw-aw-viz` from the recorded owner state with `-t 30`, and the plan's own leftover node containers), `rm` (only own stopped node containers, never `-f`), `exec` (read-only `ps` in the viz container, and with `--snapshot-objects` one `ros2 topic echo --once`). Node scripts: `scripts/autoware/replay_*.sh`, `run_rviz_sim.sh` (restore only), the two parameter makers. `nvidia-smi --query-compute-apps` (read-only; the GPU, not the chip).
- A child runs in its own session and is **never killed**: on a timeout the harness sends SIGTERM (`Popen.terminate`), waits, and records an abandoned child. No `kill -9`, no `docker kill`, no `rm -f`, no `sudo`, no device tool, no reset of any device (when tt-model force-stops a hung server it runs its own mesh reset; the harness never does), no `flock` of its own.

## 4. Session directory and record schemas

Everything lives under `$TTAW_HOME`, outside git. Only the files of section 2.1 are committed; no data, weight, engine, bag, log or generated cache goes into the repository.

```
$TTAW_HOME/logs/p5_<id>/            S, the session directory
  session.json                      mutable manifest, schema ttaw-p5-session/1 (atomic write)
  events.jsonl                      append-only ledger of every external call, flag, note, deviation and signal
  orchestrator.log                  UTC-stamped human log: what to watch
  commands.txt                      the command lines of this session
  deviations.txt                    one line per departure from the plan; '[numeric] ' prefix when it changes a number,
                                    deadline, rate, instrument, selection or order
  check.json, check.txt             the check rows of session-begin
  chain_pins.json                   sha256 of every file the plan's chain globs match, at session-begin
  owner_stopped.txt                 the exact restore commands, written BEFORE anything is stopped
  owner/                            docker ps, inspect and top of the two owner containers, rviz_assist.log,
                                    snap_initialpose.log, planner.state, optional objects_snapshot.txt
  steps/NNNN__<step_id>.a<n>.json   one atomic JSON per attempt, schema ttaw-p5-step/1
  console/<step_id>.a<n>.txt        every line of every call, prefixed +<seconds since the call started>
  serve/<container>.<t_spawn>/      after_start.state, after_stop.state, stop.log, container.log, holder.log,
                                    inspect.json, info.json, bench.json, smoke.txt
  nodes/<step_id>.a<n>/             node run output (SIM_LOG_ROOT of an integrated module; run/ and params/ of a replay)
  nodes/<step_id>.a<n>.evidence/    the server's docker logs -t of the run, gpu_evidence.json
  warm_summary.json                 cache-check verdicts before and after the warm step, and per module the profile the plan serves with its recorded profiles and a warm yes/no (`served`)
  restore/                          COMMAND.txt, run_rviz_sim.console.txt, viz_ps.txt, health.json
  results.json readiness.json summary.md     written by `report`
  dashboard.html                             written by `dashboard`
$TTAW_HOME/logs/p5_<id>_chk<UTC>/   output of `check`; never inside a session directory
$TTAW_HOME/logs/p5_RESTORE_PENDING.txt   exists from the take-down until a VERIFIED restore
$TTAW_HOME/tmp/HOLD_HEAVY           created by the take-down only if absent; removed by session-end only if this session made it
```

**Step ids** (`steps/`): `warm.<module>`, `c<K>.<module>.swap`, `c<K>.<module>.node`, `side.bevformer-fast.swap`, `side.bevformer-fast.node`, `final.stop`, `takedown`, `restore`. Cycle 1 of the planner is kind `entry` (no incumbent). **The first completed attempt (`ok` or `bad_result`) of a step id is the run**; later attempts are listed as discarded and never averaged in. Statuses: `ok`, `bad_result`, `infra_failed`, `refused`, `interrupted`, `not_run`, `pending_lock`. `bad_result` is data (the script's own verdict failed, for example a planner `DISTANCE_ONLY`) and is never retried; `infra_failed` is retried once after the state is verified, a second one in a row is exit 6.

**Schemas.** `ttaw-p5-plan/1` (`config/ttaw_p5_plan.json`), `ttaw-p5-session/1` (`session.json`: settings, flags `viz_stopped planner_stopped planner_stop_unclean hold_created restore_pending restore_done`, chain pins before and after, `t_exclusive_start` and `t_exclusive_end`, exit code), `ttaw-p5-step/1` (swap, node, warm, stop, takedown and restore records), `ttaw-p5-results/1` (`results.json`, written by `report`, read by `dashboard`). The field lists are in the docstrings of `scripts/tt/ttaw_p5_lib.py` and `scripts/tt/ttaw_p5_report.py`; the literal examples in the lane briefs are format-only and contain no data. **A value that cannot be obtained is null with a reason in the record's `reasons` map, never zero and never a guess.** All times are epoch seconds from `time.time()` (the clock ttserve stamps with `date +%s.%N`) plus UTC ISO strings; every duration is a difference of stamps.

**`report` and `dashboard` read only the session directory.** `report` refuses to overwrite an existing `results.json` (exit 3) and the verb has no overwrite flag: for a session directory that must stay as evidence, run `report` once, or use `--out DIR` for a second pass.

## 5. Segment definitions

A swap on the stepwise path is **three timed calls**, each with its own harness stamps, so the segments are measured and not reconstructed: `autoware_tt.py down <from>` (the server stop), `up <to> --no-request` (boot until ttserve sees READY; a harness thread polls `/health` every 0.5 s), `up <to>` on the now running server (which is only `ttserve smoke -n <warm_requests of the model in the ini>`: the first request; 1 for every model except YOLOX, 64: a stopgap, see `docs/phase5/yolox-stall.md`; for YOLOX `swap_total_s` and `swap_to_node_ready_s` therefore include about 2 s of warm-up burst and are not comparable with the w2 numbers). The independent cross-check: the poller's `t_health_ok` against the new state file's `t_serve_end` must agree within 4 s. The side swap `accurate` to `fast` goes through `switch` (one call, N=1): its segments come from the call stamps and both state files, `first_request_s` is null with the reason "not separable inside switch", and it exercises the verb the QB2 scene will use. Node-side segments are added by the report from the node record. **The headline "server restart plus node restart" is `swap_to_node_ready_s`**, defined for all five modules; a first-output extension exists only where an input and an output stamp exist (BEVDet and BEVFormer). Machine 1 swap numbers are a baseline, not the QB2 scene time (section 1).

The text of the last column is copied from `plan.segments` in `config/ttaw_p5_plan.json` (the report and the dashboard print the same text). Stamps named `down`, `up_start`, `up_smoke` and `switch` are the harness stamps of those calls; `state_new` and `state_old` are copies of ttserve state files.

| Segment | From | To | Source | Resolution | Includes and excludes | Definition (verbatim from `plan.segments`) |
| --- | --- | --- | --- | --- | --- | --- |
| `server_stop_s` | down.t0 | down.t1 | step.calls[down] | harness stamps, ms | the whole `down` call: CLI start-up (0.1 to 0.5 s), the container stop, the lock release and the ttserve post-checks that run after the holder is gone | server_stop_s = down.t1-down.t0 (CLI return, includes ttserve post-checks, CLI start-up ~0.1-0.5 s) |
| **`chip_release_s`** | down.t0 | old state t_exit | step.calls[down] + state_old | the holder's own stamp (`date +%s.%N`) against the harness stamp, ms | from the start of the stop call to the moment the holder exited (container gone AND lock released); excludes the post-checks; via `switch` the start stamp is the start of the whole switch call | chip_release_s = old.t_exit - down.t0 (holder exit = container gone AND lock released; independent clock; the pre-registered stop metric, also defined for via switch) |
| `tt_model_stop_s` | - | - | stop log | as printed in the stop log | tt-model's own stop duration (grace period and forced stop included); read from the log text, not a harness measurement | tt_model_stop_s/total_stop_s/clean parsed from the stop log text ('tt-model stop took', 'total stop time' logged BEFORE post-check, 'clean shutdown' vs 'NOT clean') |
| `total_stop_s` | - | - | stop log | as printed in the stop log | ttserve's own total stop time, logged BEFORE its post-check; the 'clean shutdown' or 'NOT clean' verdict is read from the same log | tt_model_stop_s/total_stop_s/clean parsed from the stop log text ('tt-model stop took', 'total stop time' logged BEFORE post-check, 'clean shutdown' vs 'NOT clean') |
| `gap_stop_to_start_s` | down.t1 | up_start.t0 | step.calls | harness stamps, ms | the harness turn-around between the two calls (copying state files, writing the record); belongs to neither call; inside swap_total_s | gap_stop_to_start_s = up_start.t0 - down.t1 (the harness gap between the stop call returning and the start call beginning) |
| `start_cli_s` | up_start.t0 | up_start.t1 | step.calls[up_start] | harness stamps, ms | the whole `up --no-request` call: CLI start-up, ttserve start, and waiting until ttserve itself sees READY (it polls every 3 s: **REPORTED**, `docs/phase0/tt.md` boot table caption); excludes the first request | start_cli_s = up_start wall (includes ttserve's 3 s poll) |
| **`start_to_health_s`** | up_start.t0 | poller t_health_ok | step.calls[up_start] + poller | poll period 0.5 s plus one round trip; the poller records when the OK answer was received | includes pre_spawn_s, lock wait, pre-flight and serve; ends at the first `/health` ok the poller saw, armed only after the port was closed or answered badly once, so the old server on the same port never counts; via `switch` it is counted from t_spawn | start_to_health_s = poller t_health_ok - up_start.t0 (HEADLINE start, resolution = poll period) |
| `pre_spawn_s` | up_start.t0 | state_new t_spawn | step.calls[up_start] + state_new | harness stamp against a state-file stamp (same host clock), ms | CLI start-up and its own checks before ttserve spawns the holder; no server work | pre_spawn_s = t_spawn - up_start.t0 |
| `lock_wait_s` | state_new t_spawn | state_new t_lock | state_new | state-file stamps, ms | the holder waiting for the chip lock; above 5 s marks the cell `lock_waited`: listed and excluded from the pure-swap statistics | lock_wait_s = t_lock - t_spawn |
| `preflight_s` | state_new t_lock | state_new t_serve_start | state_new | state-file stamps, ms | ttserve's pre-flight while it holds the lock (`docs/phase4/README.md` section 8 request 1 lists what it reads) | preflight_s = t_serve_start - t_lock |
| `serve_s` | state_new t_spawn | state_new t_serve_end | state_new | state-file stamps, ms | ttserve's own READY definition: spawn to the end of `serve`; includes lock wait and pre-flight; equals the boot_summary line 'start call -> serve returned (READY)' of ttserve, not the poll-time line 'READY: ... s after the start call' (that one is stamped when ttserve's 3 s poll sees READY) | serve_s = t_serve_end - t_spawn (ttserve's own READY definition) |
| `container_to_startup_s` | state_new t_container_started | state_new t_startup_complete | state_new | state-file stamps taken from the container's own log times, ms | tt-model's container start to its 'startup complete'; null when the state file has no value; the 'container start to startup complete' column of `docs/phase0/tt.md` | container_to_startup_s = t_startup_complete - t_container_started (null if empty) |
| `start_excl_lock_s` | - | - | derived | derived | the headline start with the lock wait taken out; for a cell that waited for the lock | start_excl_lock_s = start_to_health_s - lock_wait_s |
| `gap_start_to_smoke_s` | up_start.t1 | up_smoke.t0 | step.calls | harness stamps, ms | the harness turn-around between the boot call returning and the smoke call beginning; inside swap_total_s | gap_start_to_smoke_s = up_smoke.t0 - up_start.t1 (the harness gap between the boot call returning and the smoke call beginning) |
| `first_request_s` | up_smoke.t0 | up_smoke.t1 | step.calls[up_smoke] | harness stamps, ms | the whole second `up <to>` call: CLI start-up plus `ttserve smoke -n <warm_requests>` (1, YOLOX 64 timed sample requests, about 66 in all and about 2 s); excludes one-off compiles for the node's real input shape | first_request_s = up_smoke wall = ttserve smoke -n <warm_requests of the model in the ini> (1 for every model except YOLOX, 64: a stopgap, see docs/phase5/yolox-stall.md; package smoke_test.py + 1 untimed + N timed POST /predict with the package's OWN smoke input, so one-off compiles for the node's real input shape are NOT covered here); for YOLOX swap_total_s and swap_to_node_ready_s therefore include about 2 s of warm-up burst and are not comparable with the w2 numbers |
| **`swap_total_s`** | first call t0 | last call t1 | step.calls | harness stamps, ms | T1: from the start of the first call to the end of the last; excludes the node | swap_total_s = last call t1 - first call t0 (T1; identity: swap_total_s = sum of call walls + recorded gaps, exact by construction) |
| `health_to_return_s` | poller t_health_ok | switch.t1 | poller + step.calls[switch] | harness stamps and poller | side swap via `switch` only: how long the CLI kept running after `/health` was ok | health_to_return_s = switch.t1 - poller t_health_ok (side swap via `switch` only: how long the CLI kept running after /health was ok) |
| `health_vs_serve_end_s` | state_new t_serve_end | poller t_health_ok | poller + state_new | poller against a state-file stamp | cross-check only, not a duration of the swap; must be within +-4 s in at least 90 percent of the cells (R3) | cross-check health_vs_serve_end_s = t_health_ok - t_serve_end must be within +-4 s |
| `gap_swap_to_node_s` | swap.t1 | t_node_cmd | step records | harness stamps, ms | the operator or driver turn-around between the end of the swap and the node command; above 5 s is listed (R6) | gap_swap_to_node_s = t_node_cmd - swap.t1 |
| `node_ready_s` | t_node_cmd | ready marker line | node record + console | about 0.1 s from the line-stamped console; 1 s when only the inside log of the script has the marker (the record carries `resolution_s`) | includes the node script's container start, server health check and provenance work; replay: the node's publishers exist, or for BEVDet and BEVFormer the process is up and waits for camera_info and TF; excludes the node's own warm-up request, which runs inside the bag lead-in | node_ready_s = seconds from the node command (t_node_cmd) to the node's ready marker of the plan (replay: 'node up after N s', the node's publishers exist; integrated: 'stack ready after N s', the 3 AD-API services are up, not a first output); the resolution is in the node record |
| **`swap_to_node_ready_s`** | swap.t0 | ready marker line | swap record + node record | sum of the three above | HEADLINE: server restart plus node restart; the marker is not a first output for integrated modules | swap_to_node_ready_s = swap_total_s + gap_swap_to_node_s + node_ready_s (HEADLINE 'server restart + node restart'; defined for all five modules; for integrated modules the marker is 'stack ready' = 3 AD-API services up, not a first output) |
| `first_inference_s` | first_input_wall | first_output_wall | node record (recorder) | recorder wall stamps (receive times of the host clock) | first image at the recorder to first output at the recorder; includes the ApproximateTime sync hold-back of about one frame and the node's first-frame work | first_inference_s = first_output_wall - first_input_wall (BEVDet, BEVFormer only) |
| `swap_to_first_output_estimate_s` | - | - | derived | derived | an ESTIMATE: the node-internal warm-up that overlaps the bag lead-in is not in it, so it may under-count; the lead-in is printed as bag_lead_s and never added | swap_to_first_output_estimate_s = swap_to_node_ready_s + first_inference_s (BEVDet, BEVFormer only; node-internal warm-up that overlaps the bag lead-in is NOT included, so it may under-count; the bag lead-in and player delay are printed as bag_lead_s and never added) |
| `node_teardown_prev_s` | 'data complete' marker | script exit | node record + console | console stamps | informational; the outgoing node's settle time, recorder stop and node stop; null when the marker is not seen | node_teardown_prev_s (informational, outgoing node: script exit minus its 'data complete' marker; null when the marker is not seen) |
| `bag_lead_s` | - | - | plan bag block | from the plan's bag block | an artefact of the replay: printed apart, never added to a swap time or estimate | bag_lead_s = the lead-in of the replayed bag before its first image plus the player delay (bag.lead_in_s + bag.player_delay_s); an artefact of the replay, printed separately and never added to a swap time |

The headline segments of the plan (bold above) are `chip_release_s`, `start_to_health_s`, `swap_total_s`, `swap_to_node_ready_s`.

### 5.1 Where these differ from the ini notes and from the state-file fields

1. **`start_to_health_s` is not the "start call to /health ok" of the ini notes.** The ini notes and `docs/phase0/tt.md` boot tables (**REPORTED**: `config/autoware_tt.ini` notes, `docs/phase4/README.md` section 4) count from ttserve's own start call (the `t_spawn` stamp, after the CLI start-up) to the moment ttserve's 3 second poll sees READY. `start_to_health_s` starts earlier (the harness stamp of the call, before `pre_spawn_s`) and ends at the first `/health` ok of a 0.5 second poller. The nearest Phase 5 figure for those earlier numbers is `serve_s` (ttserve's own READY definition, from state-file stamps, without the poll quantisation); `start_cli_s` is the whole call including ttserve's poll granularity. The R8 line compares `start_to_health_s` (cycle boots) and `ready_s` (warm pass); `serve_s` of the cycle boots is in `results.json` under `boots.cycle_boots` beside `start_to_health_s` (**INFERENCE**: `start_to_health_s` is expected to exceed `serve_s` by about `pre_spawn_s`).
2. **`serve_s` and `container_to_startup_s` are state-file stamps**, not new measurements: `t_serve_end - t_spawn` and `t_startup_complete - t_container_started`. They are the "tt-model serve" style columns of `docs/phase0/tt.md`, not the "start call to /health ok" column.
3. **`chip_release_s` uses the holder's `t_exit`**, not the CLI's return: the holder exits when the container is gone and the lock is released, so it is on an independent clock and is the pre-registered stop metric. `server_stop_s` is longer because the CLI start-up and the ttserve post-checks are inside it (**INFERENCE** from `scripts/tt/ttserve.sh` lines 838 and 871: the post-check runs after the holder is gone). The stop log numbers `tt_model_stop_s` and `total_stop_s` are ttserve's and tt-model's own, read from the log text; `total_stop_s` is logged before the post-check.
4. **The warm step's `ready_s`** is the CLI's own wall time (seconds, printed with 0.1 s resolution in its `<spec> ready in X s` line) around its `ttserve start --wait` call (`scripts/tt/autoware_tt.py`, `warm`: `t0` before the call, `ready_s = time.time() - t0`). It starts before ttserve spawns its holder, so it contains the pre-spawn overhead, and it ends when ttserve's 3 s poll has seen READY and the call returned, so it carries that poll granularity. It is neither `serve_s` nor `start_to_health_s`. `serve_s` (state-file stamps `t_serve_end - t_spawn`) is the `t_spawn`-based figure; expect `ready_s` to exceed `serve_s` by `pre_spawn_s` plus up to about 3 s (**INFERENCE** from the code, not measured). The R8 line prints `ready_s` (warm pass) and `start_to_health_s` (cycle boots) per module; the two are different quantities with different start points and are not summed or interchanged. `serve_s` of the cycle boots is in `results.json` (`boots.cycle_boots`).
5. **`node_ready_s` is not a first output.** For the integrated modules the marker is `stack ready` (the three AD-API services exist); for replays it is `node up after N s` (the node's publishers exist, or for BEVDet and BEVFormer the process is up and waits for `camera_info` and TF). The node's own warm-up request of BEVDet and BEVFormer runs later, inside the bag lead-in, and is not in it. The harness never waits for the BEVFormer line `bevformer tt: ready` before the player starts (that is a deadlock, decision O5 of Phase 3d).
6. **`first_request_s` does not cover one-off compiles** for the node's real input shape: ttserve's smoke uses the package's own smoke input (BEVDet 0.2 to 1.6 s for a new calibration and BEVFormer about 6 s on the model card's host, `docs/phase4/README.md` section 4: **REPORTED**).
7. **A lock-waited cell** (`lock_wait_s` above 5 s) is listed and excluded from the pure-swap statistics, not hidden. The start call of a swap is `autoware_tt.py up --no-request`, which runs `ttserve.sh start --wait 1500` (`boot_timeout_s` of the ini). When that wait is over, the real script does one of two things depending on the phase of the holder (`scripts/tt/ttserve.sh` header lines 35-37 and the wait function around lines 592-620: **REPORTED**, read from the script; no real ttserve was run for this page):
   - **The holder is still QUEUED** (phase `waiting_lock` or `preflight`: another process holds the chip lock): ttserve **CANCELS the queued start** (SIGTERM to the holder, the state ends in phase `aborted`), so it cannot take the chip later. Nothing was started and the chip was never opened. The CLI exits 4 (`classify_start`: "a queued start was cancelled"). The harness does not poll such a holder: the attempt is `infra_failed` with the reason `lock_busy` (and the ttserve lines under `reasons.ttserve`), the generic rule of one more attempt after the state is verified applies, and a second `lock_busy` ends the stage with exit 6 and the restore. **A queued start therefore never becomes `late_ready`**, and the worst case with the lock held by someone else is two waits of 1500 s (INFERENCE from the code: 2 x `boot_timeout_s`) before exit 6, with the owner's stack down the whole time. Changing that retry policy is the lead's decision and was not changed here.
   - **The holder is past the lock and booting** (phase `serving`, or `ready` while `/health` does not answer yet): the boot continues under the lock and the CLI exits 4. This is the only case the harness polls: it never starts a second server and never stops anything, reads state and `/health` every 5 s for up to 1800 s (`lock_pending_cap_s`), records `late_ready` when READY comes, and past the cap exits 6 with the manual `down` command (record `pending_lock`). `late_ready` therefore means a boot that outlived the wait of the call, not a queue. A boot is normally far shorter than 1500 s (30 to 60 s cold, `docs/phase0/tt.md`), so this path is expected to be rare.
   (A `waiting_lock` or `preflight` phase can still be read after exit 4 in a race, when the cancel did not finish within its own 60 s and the holder went past the lock; the harness polls then as in the second case.) The fake ttserve of the test kit used to keep a queued holder alive after the wait ("WILL take the chip when the lock frees"), which the script never does; it now cancels it like the script and the suite has one scenario per case (section 2.2.2).
8. **The side swap boots `fast` on a JIT cache shared with `accurate`, and `fast` is not separately warmed**, so that boot is not comparable with a cold or a fully warm boot; N=1.

## 6. Per-module measurability

Node mode, run length and what each extractor can and cannot give. Run lengths are **REPORTED**: wall seconds from the first to the last console line of one earlier run of the same script, N=1, from `config/ttaw_p5_plan.json` `estimates` (the console files exist under `$TTAW_HOME/logs/`; their first and last stamps were read for this page: **VERIFIED**). They are planning figures, not criteria and not Phase 5 data.

| Module | Node mode, and the script | Earlier single run (N=1) | First output | Period and p99 source | NOT FOUND, or not measured |
| --- | --- | --- | --- | --- | --- |
| planner | **integrated**: `bin/autoware-tt launch planning --backend tt -- --no-gpu --route short --name ttaw-p5-sim ...`, which delegates to `scripts/autoware/run_planning_sim.sh`; GPU hidden by `--no-gpu` | about 124 s (`aw_sim/rehearsal_n1.console.txt`) | not measured: an integrated run has no output stamp the harness can see. The script's own `time_to_first_motion_s` and `stack_start_s` are copied as the script defines them | `drive.json` of the run: `rate_stats` of `/planning/trajectory` (period p50, p95, p99, max, count over 110 ms) and `timing_stats` of the planner node (`inference_time_ms`); n is recorded per run, not assumed | the first model output; the ready marker is `stack ready` (3 AD-API services), not an output |
| centerpoint | **integrated**: `launch logging --backend tt --profile base` (`run_logging_p3.sh`, the recorded sample bag played inside the simulator). Option `--cp-node replay`: `replay_cp.sh` on the bag `pandaset_019` | about 115 s (`phase3/p3_w1/console/lg_tt_base_r1.a1.txt`) | integrated: not measured (reason recorded). Replay option: `first_output_wall` from the recorded bag, but no input stamp, so `first_inference_s` is null | integrated: `monitor.json` wall period p50, p95, max and `timing_stats` (`processing_time_ms`, `roundtrip_ms`); **p99 is declared NOT available** (`monitor.json` has none, and the bag uses sim time). Replay option: receive-period p99 from the recorded bag | integrated: p99 and first output. Replay: input stamps |
| yolox | **bag replay**, not integrated: `scripts/autoware/replay_yolox.sh` on `pandaset_019_yolox_front` (80 frames at 10 Hz), TT node in a container without the GPU | about 33 s (`phase3b/p3b_w1/console/p019_front_left.tt_jpeg_1.attempt1.txt`) | `first_output_wall` from the recorded bag (receive time); no input stamp, so `first_inference_s` is null; `first_output_after_play_start_s` has 1 s resolution and includes the player delay | receive periods read with stdlib sqlite3 from the recorded bag (`replay_bag`, wall-clock receive time): p50, p95, p99, max, gaps over 120 and 150 ms; debug `processing_time_ms` and `roundtrip_ms` from the `Float64Stamped` topics when they decode | **at most 79 intervals, so the p99 is flagged not reliable (fewer than 100)** (**INFERENCE** from the 80-frame bag); `pipeline_latency_ms` is not meaningful in a replay (bag-time stamp against wall time) |
| bevdet | **bag replay**: `replay_bevdet.sh` on `pandaset_019_bevdet` (16 key frames at 2 Hz, 15 outputs expected, lead-in 10.0 s plus player delay 3.0 s); parameter file made per step (JPEG q95, request deadline 300 ms: an UNMEASURED DRAFT) | about 47 s (`phase3c/p3c_w1/console/p019.tt_jpeg_1.attempt1.txt`) | measurable: first image and first output at the recorder give `first_inference_s` (includes the ApproximateTime sync hold-back of about one frame and the node's first-frame work); `swap_to_first_output_estimate_s` is defined | `bboxes.jsonl`: `output_period_ms` p50, p95, p99, max over **14 intervals (p99 flagged not reliable)**; `delay_after_last_image_ms` p50, p95, max | **per-request latency: the script records no debug topics**; the node's own warm-up request (inside the lead-in) is not in `node_ready_s` |
| bevformer | **bag replay**: `replay_bevformer.sh --stack patched --ws-install-ro --record-debug` on `pandaset_019_bevformer` (16 key frames at 2 Hz, 15 outputs expected, lead-in 13.0 s plus player delay 3.0 s); `accurate` in the cycles, `fast` in the side step; request deadline 450 ms; parameter file from `make_tt_bevformer_param.py` with `--ref-time-source front_stamp` (never `backend render bevformer`) | about 54 s (`phase3d/p3d_w1/console/p019.tt_jpeg_1.attempt1.txt`) | as BEVDet | as BEVDet (14 intervals, p99 flagged not reliable) plus `debug.jsonl`: `encode_ms`, `roundtrip_ms`, `server_total_ms`, `request_bytes`, the k-th value belonging to the k-th output | `fast` is not separately warmed (section 5.1 item 8); a late first callback is a finding, not an excuse |

The bag sizes (80 frames, 16 key frames, the lead-ins) are **REPORTED** from the `bag` blocks of `config/ttaw_p5_plan.json` (conversion manifests and the recorded bags). The recon gap "no single-run period or p99 for YOLOX and CenterPoint replay" is closed by the sqlite3 reader (**REPORTED** in the lead's design: the recorded bag is plain sqlite with wall-clock receive times, read-only access was checked on the YOLOX bag; this page did not repeat that). Output periods are receive periods at the recorder, not model latency, and use the same percentile method as the Phase 3 tools. For the readiness item R4 the named fields must be non-null in at least three `ok` runs per module; items that cannot be measured are listed as "not measured: reason".

## 7. The pre-registered readiness checklist

> These items live in config/ttaw_p5_plan.json (this readiness block) and as a table in docs/phase5/README.md. READINESS_FINGERPRINT (first 16 hex of sha256 of the canonical JSON of this block) is printed in the README and checked by ttaw_p5_report.py and by the tests. They are committed BEFORE the chip session; after the first Phase 5 record exists any change is a numbered REVISION line (plan key `revisions`) with date and reason. The verdict is computed by code from the session files, never typed.

The items below are copied from the `readiness` block of `config/ttaw_p5_plan.json` (the table is generated from it; per the lead's brief the tests of lane L5 check the fingerprint and the ids against this page). Kinds: **MECH** = computed PASS or FAIL; **FLAG** = computed, does not block, is listed; **INFO** = numbers only; **DECISION** = needs a named person, never an automatic PASS.

READINESS_FINGERPRINT: 1b6523c876619625

The fingerprint is the first 16 hex digits of the sha256 of the canonical JSON (`sort_keys`, separators `,` and `:`, ASCII) of the `readiness` block. `bin/ttaw-rehearsal plan` prints it on its second line; `scripts/tt/ttaw_p5_report.py` and the tests check it against this page. **REVISION rule:** the plan key `revisions` is empty today. Until the first Phase 5 record exists, a change to the readiness block changes the fingerprint and needs this table and the line above regenerated. After the first Phase 5 record exists, any change is a numbered REVISION line (in the plan's `revisions`, and here) with the date and the reason, and the old fingerprint stays on record. The verdict is computed by code from the session files, never typed.

| Id | Kind | Title | Rule (verbatim from the plan) | Threshold | Decider |
| --- | --- | --- | --- | --- | --- |
| R1 | MECH | Node runs on the TT backend with the GPU hidden | Node runs on the TT backend with the GPU hidden: each of planner, centerpoint, yolox, bevdet, bevformer has >= 3 node runs with status ok across the cycles (bad_result runs are data but not ok; infra_failed and not_run count as missing). The report prints the mode per module (planner and centerpoint integrated or centerpoint replay if chosen; yolox, bevdet, bevformer bag replay, not integrated). | `{"min_ok_runs":3}` | - |
| R1b | FLAG | Node runs with status bad_result are listed | Any node run with status bad_result (the script's own verdict failed: planner DISTANCE_ONLY, CenterPoint unhealthy) is listed with its numbers; no retry was made. | - | - |
| R2 | MECH | GPU hidden evidence | GPU hidden evidence: every node run has gpu_hidden.verdict PASS (script provenance + docker inspect of the live node container + no node pid among nvidia-smi compute apps) and every server start shows only /dev/tenstorrent/0 and no DeviceRequests. INCOMPLETE or FAIL fails the item. | `{"server_device_requests_allowed":0,"server_devices_allowed":["/dev/tenstorrent/0"]}` | - |
| R3 | MECH | Swap times with N | Swap times with N: every module has >= 3 server starts (entry or swap) with start_to_health_s, start_cli_s, first_request_s and swap_total_s non-null; chip_release_s non-null for every recorded stop (planner as incoming module has >= 2 stops because cycle 1 is an entry; the others >= 3; the side swap counts for bevformer); server_stop_s non-null for stops made through the stepwise path; health_vs_serve_end_s within 4 s in >= 90 % of the cells; swap_to_node_ready_s non-null for every module in >= 3 cells; definitions text present in results.json. The warm step ran or was skipped with a recorded reason. Lock-waited cells (lock_wait_s > 5 s) are listed and excluded from the pure-swap statistics, not hidden. | `{"health_vs_serve_end_limit_s":4.0,"health_vs_serve_end_min_fraction":0.9,"lock_wait_pure_limit_s":5.0,"min_cells_swap_to_node_ready":3,"min_starts":3,"min_stops":{"bevdet":3,"bevformer":3,"centerpoint":3,"planner":2,"yolox":3},"start_fields":["start_to_health_s","start_cli_s","first_request_s","swap_total_s"],"stepwise_stop_fields":["server_stop_s"],"stop_fields":["chip_release_s"]}` | - |
| R4 | MECH | Per-module latency | Per-module latency recorded in >= 3 ok runs each, with the named fields non-null and their definitions beside them: planner = trajectory_period_ms p50/p95/p99/max and inference_time_ms median; centerpoint = processing_time_ms and roundtrip_ms median/p95/max (integrated: p99 declared NOT available) or db3 receive_period p99 (replay); yolox = db3 receive_period p99 and debug processing_time_ms median; bevdet = output_period_ms p99 (flagged n<100) and delay_after_last_image_ms; bevformer = output_period_ms p99 and debug roundtrip_ms median. Items that cannot be measured are listed as 'not measured: reason'. Numbers are never compared across modules or mixed into Phase 3 columns. | `{"declared_not_available":{"bevdet":["per-request latency (the script does not record it)"],"centerpoint_integrated":["p99 (monitor.json has no p99; the bag uses sim time)"]},"min_ok_runs":3,"p99_reliable_min_n":100,"required_fields":{"bevdet":["metrics.output_period_ms.p99","metrics.delay_after_last_image_ms.p50"],"bevformer":["metrics.output_period_ms.p99","metrics.debug.roundtrip_ms.median"],"centerpoint_integrated":["metrics.processing_time_ms.median","metrics.processing_time_ms.p95","metrics.processing_time_ms.max","metrics.roundtrip_ms.median","metrics.roundtrip_ms.p95","metrics.roundtrip_ms.max"],"centerpoint_replay":["metrics.receive_period_ms.p99"],"planner":["metrics.trajectory_period_ms.p50","metrics.trajectory_period_ms.p95","metrics.trajectory_period_ms.p99","metrics.trajectory_period_ms.max","metrics.inference_time_ms.median"],"yolox":["metrics.receive_period_ms.p99","metrics.debug.processing_time_ms.median"]}}` | - |
| R5 | MECH | Every swap stop was verified | Every swap stop was verified: after each down docker shows no tt-model-* container, the state file has phase=exited with t_exit, and the stop log has no [FAIL] line. | `{"state_phase":"exited","stop_log_fail_marker":"[FAIL]"}` | - |
| R5b | FLAG | Unclean stop or tt-model mesh reset | Any 'NOT clean' stop or tt-model mesh reset during the cycles (stop log attached). The take-down stop of the owner's hung planner is reported as an event, not scored. | - | - |
| R6 | FLAG | Timing validity | Timing validity: number of cells with load_high (1-min load >= 3.0 at start) listed; any operator gap gap_swap_to_node_s > 5 s listed (T2 not driver-continuous). PASS state = none. | `{"gap_swap_to_node_max_s":5.0,"load1_high":3.0}` | - |
| R7 | FLAG | Reproducibility of the boot time | Reproducibility: per module max/min of start_to_health_s across cycles <= 1.5; the cycle-1 value is shown separately (cache and first-compile effects are never hidden). | `{"max_over_min":1.5}` | - |
| R8 | INFO | Warm boots against the PLAN assumption | Warm boots: ready_s and start_to_health_s per module against the PLAN assumption 'design the swap scene on warm 9-13 s' (PLAN.md:267): confirmed / above / below per module; YOLOX, BEVDet and BEVFormer boots with populated caches become measured for the first time (open PLAN.md:120 question). The owner decides the swap-scene design. | `{"assumption_source":"PLAN.md:267","warm_assumption_s":[9,13]}` | - |
| R9 | MECH | Side swap bevformer accurate -> fast | Side swap bevformer accurate -> fast has a complete record via `switch` (chip_release_s, start_to_health_s, swap_total_s, node run) with the cache-state note (JIT cache shared with accurate, fast not separately warmed), N=1; or --side-swap no with a deviation line. | `{"n":1,"required_fields":["chip_release_s","start_to_health_s","swap_total_s"]}` | - |
| R10 | MECH | The Phase 4 verbs ran for real | The Phase 4 verbs ran for real: warm (or WARM skip with the pre-check), down --include-foreign (or the recorded single fallback), up (both forms), down, switch (side swap), launch planning, launch logging (or centerpoint replay recorded). Any rc != 0 of a Phase 4 verb is listed as a Phase 4 defect candidate with the exact text, never papered over. | `{"verbs":["warm","down --include-foreign","up --no-request","up","down","switch","launch planning","launch logging"]}` | - |
| R11 | MECH | Standard session restored | Standard session restored: restore/health.json shows planner server /health ok, ttaw-aw-viz Up with rviz2, autoware_diffusion_planner_node, snap_initialpose.py and rviz_assist.py processes, exit code not in {8, 9, 10}, no node or replay container left, HOLD_HEAVY removed (if created), RESTORE_PENDING file cleared, chain drift clean, nothing new inside the repo from the session; --no-restore = FAIL unless the reason is in deviations.txt. INFO: the OWNER ACTION NEEDED lines (pose, goal, AUTO, buses lost). | `{"bad_exit_codes":[8,9,10],"planner_health_wait_s":60,"viz_processes":["rviz2","autoware_diffusion_planner_node","snap_initialpose.py","rviz_assist.py"]}` | - |
| R12 | MECH | Dashboard draft exists | Dashboard draft exists: S/dashboard.html generated by ttaw_dashboard.py from this session's results.json and `ttaw_dashboard.py --verify` passes (self-contained, light and dark, all sections, DRAFT banner, 'not measured' placeholders for null values, QB2 panel labelled UNVERIFIED, no camera imagery, no fake/fixture banner). | `{"file":"dashboard.html"}` | - |
| R13 | MECH | Record integrity | Record integrity: plan sha equals the sha recorded at session-begin, no chain pin changed during the session (or every change is a deviation), no fake or fixture flag, every planned step has a record or an explicit not_run with a reason, deviations listed, exclusive-use time recorded. | - | - |
| R14 | MECH | Honest scope | Honest scope: report and dashboard contain the test-pinned statements: N per cell, 'one machine, one session, not statistics', which modules were replay and not integrated, the bag lead-in subtracted from the swap estimate, 'QB2 and concurrency are unverified', and the 'what this rehearsal does not say' section. | `{"required_statements":["n_per_cell","one_machine_one_session_not_statistics","replay_modules_not_integrated","bag_lead_in_subtracted_from_swap_estimate","qb2_and_concurrency_unverified","what_this_rehearsal_does_not_say"]}` | - |
| D1 | DECISION | ttserve.sh pre-flight refuses a second tt-model-* container | ttserve.sh pre-flight refuses a second tt-model-* container regardless of chip, so four servers on four chips cannot start; ttserve.sh is frozen (sha-pinned, executed in place by holders). | - | owner approves unfreezing; lead implements in Phase 6 with pins and tests updated |
| D2 | DECISION | Booting on a chip above 0 has never been verified | Booting on a chip above 0 has never been verified (every package manifest bakes TT_METAL_VISIBLE_DEVICES=0; chip-number mapping; board type p300 or not; `up` needs --allow-untested-chip). | - | owner (QB2 access); lead runs the day-1 check |
| D3 | DECISION | Ethernet-dispatch patch on QB2 | Ethernet-dispatch patch on QB2 (the planner container runs DIFFUSION_PLANNER_DISPATCH=eth): unverified until the board configuration is known. | - | lead after the owner supplies the QB2 configuration |
| D4 | DECISION | Host CPU headroom and concurrent-versus-solo latency | Host CPU headroom with four servers plus the Autoware stack and concurrent-versus-solo latency (PLAN.md:151-152) are unmeasured; Machine 1 numbers are solo on chip 0; the swap-scene design (stop everything vs replace one chip while three run) rests on Machine 1 numbers only. | - | lead measures in Phase 6; owner sets the acceptable margin and reads the result |
| D5 | DECISION | Chip lock identity | Chip lock identity: TTAW_CHIP_LOCK (env.local.sh) is experiments/gr00t.p150a.lock but gr00t, pi05 and rldx-1 flock experiments/gr00t/.p150a.lock, so the ttserve flock excludes none of them today (docs/phase4/README.md:50 and the memory note are wrong on this); per-chip lock names for chips above 0 are unverified. | - | owner picks the canonical file; lead aligns env.local.sh and docs |
| D6 | DECISION | QB2 layout and chip numbering | QB2 layout and chip numbering (config ini [layout.qb2]: chip 0 CenterPoint, 1 BEVFormer with BEVDet as alternative, 2 YOLOX, 3 planner) is the PLAN default, never run. | - | owner |
| D7 | DECISION | The planner server hung twice on 2026-11-23 | The planner server hung twice on 2026-11-23 (about 01:24 and 15:31 KST: /health dead, one thread at 100 % CPU, unclean stop with a tt-model mesh reset); cause unknown. A booth stack needs a watchdog (PLAN.md:175) and the cause or a mitigation. | - | lead investigates; owner accepts the residual risk |
| D8 | DECISION | Open Phase 4 owner decisions the session data informs | Open Phase 4 owner decisions the session data informs but does not make: BEVFormer demo profile accurate vs fast, BEVDet 300 ms request deadline (unmeasured draft), YOLOX deadline 100 vs 150 ms, exhibition with or without GPU, warm-up request after every start, udev 0666 on the exhibition machine. | - | owner |

**Verdicts** (computed; `results.json` `readiness.verdict`):

| Verdict | Meaning |
| --- | --- |
| READY | every MECH item PASS and every DECISION item has its named decider recorded |
| READY WITH FLAGS | same as READY with at least one FLAG raised |
| NOT READY | otherwise; the failed ids are listed |
| NOT EVALUATED (fake) | a session under --fake or with a fixture flag |
| PLAN CHANGED AFTER SESSION BEGAN | the plan sha256 differs from the one recorded at session-begin; the results are written, the verdict is not computed |

`A session under --fake or with a fixture flag evaluates NO item.` The item statuses are `PASS FAIL FLAG INFO DECISION NOT_EVALUATED`. Scope sentence printed with the verdict: `Machine 1, one p150a (chip 0), N=3 cycles, one session, single or few runs; nothing about QB2 hardware, concurrency, accuracy or any Phase 3 criterion.` `READY is a statement about the rehearsal (procedure and data complete), not about QB2 hardware: moving to Phase 6 stays the lead's and the owner's decision.`

## 8. Lead runbook

All commands run from the repository root. Each Bash call is a fresh shell: `bin/ttaw-rehearsal` sources `scripts/env.sh` itself (real rootless Docker first), so never `source scripts/env.sh` inside a pipe. The foreground limit of one call is 10 minutes: `run` and `drive` go to the background (`run_in_background`), a single `swap` or `run-node` can stay in the foreground.

### 8.0 Before the session (no chip)

1. **The five suites are green** (the three of Phase 4 and the two of Phase 5), and the tree is committed:
   ```
   python3 -B -I scripts/tt/test_autoware_tt.py
   python3 -B -I scripts/tt/test_autoware_tt_cli.py
   python3 -B -I scripts/tt/test_autoware_tt_docs.py
   python3 -B -I scripts/tt/test_ttaw_p5.py
   python3 -B -I scripts/tt/test_ttaw_p5_report.py
   git status --short
   ```
   `session-begin` refuses an uncommitted tree (exit 3) unless `--allow-uncommitted`, which is then a recorded deviation. `config/ttaw_p5_plan.json` and this page (with the fingerprint) must be committed BEFORE the session; the lead may tag that commit `p5-plan`. The plan's sha256 is recorded at `session-begin`; `report` refuses a READY verdict when it differs.
2. **Decide the chip lock** (section 10, D5) and use the same value on every command line of the session, cycles and restore.
3. **Tell the owner** (a notice, not a request): the owner's planner server is hung or may be (the `check` row `owner.planner` records `hung`, `healthy` or `unknown` as information; it was hung since 15:31 KST at the time of the recon: **REPORTED**), so its stop is expected to be unclean and to take about 2 to 3 minutes; RViz and the planner server are down for the whole exclusive chip use (planning figure 45 to 75 minutes, hold limit 150) plus the take-down and the restore; and the objects listed in section 9 cannot be restored.
4. **A quiet host.** Every other lane idle; the 1-minute load average at or below 3.0 (it was about 7 at the recon: **REPORTED**; `drive` waits up to 300 s per step and then goes on flagged `load_high`, it never aborts after the owner's stack is down). `scripts/` and `config/` are not edited for the whole session: the pinned files are re-hashed before every step, drift stops new work (exit 5). `AUTOWARE_TT_NO_CHIP` is unset in the shell of the chip session.
5. **The chip state left by the earlier unclean stop (decision of the lead before the session).** On 2026-11-24 02:17 KST the stop of the owner's planner server (`ttserve_tt-model-diffusion-planner-p150-default_stop_20261123T171450Z.log` under `$TTAW_HOME/logs/`) ended with `killed - mesh reset did NOT complete` and `the mesh is still dirty (see issue #107). Reboot the HOST before the next boot - retrying will wedge at device open` (**REPORTED** by that log; the host was last booted on 2026-11-20, so no reboot has cleared it). The actual chip state is **UNVERIFIED**: this build wave opened no device. The check row `chip.mesh_state` (section 8.1) reads the stop logs and FAILs while the newest one says so and neither a host boot nor a later server boot came after it; `check`, `session-begin` and `run` are then refused with exit 3. Either the owner reboots the host (the row then passes by itself), or the lead looks at the chip by hand with the read-only `tt-smi -s` and, only when it answers, passes `--ack-dirty-mesh` to `check` and to `session-begin` or `run`. With the acknowledgement the session records `mesh_prior` in `session.json` and a deviation line, and a failed first boot is exit 7 at once, never an automatic second try.

6. **The host stack against its pins (`chip.host_stack`).** On 2026-11-24 the desktop updater (aptdaemon, 09:14 to 09:16 KST, after the host reboot) upgraded `tenstorrent-dkms` 2.11.0 to 2.12.0 and `sfpi` 7.71.0 to 7.96.0. The loaded module stayed 2.11.0 but the one on disk is 2.12.0, and the `ttserve.sh` pre-flight compares the one on disk, so the first chip session (`w1`) was refused at its first `warm` (exit 6, nothing started, the lock was not taken, no owner container had been running). The row `chip.host_stack` reads `modinfo` and the package metadata and FAILs in that case (exit 3 before anything is touched). Restoring the validated versions needs sudo and belongs to the owner (the earlier command is in `/var/log/apt/history.log` of 2026-11-20); skipping the pin with `TTSERVE_EXPECT_KMD=` is a decision about an unvalidated stack, never made by this tool, and a session run that way must say so beside every number.

### 8.1 `check` (read-only)

```
bin/ttaw-rehearsal check
```

Writes `$TTAW_HOME/logs/p5_<id>_chk<UTC>/` and prints one row per check. **FAIL is exit 3 and nothing was touched**; every refusal that would hurt after the take-down lives here. `session-begin` runs the same rows again. The rows (generated from `ROW_DOC` of `scripts/tt/ttaw_p5.py`):

| Row | What it checks |
| --- | --- |
| `python` | Python >= 3.8 |
| `plan.file` | config/ttaw_p5_plan.json parses, has no defect; its sha256 and the readiness fingerprint are recorded |
| `plan.consistency` | the plan's container names equal the live ini; the request deadlines (and the unmeasured draft flag) are recorded |
| `extract.module` | scripts/tt/ttaw_p5_extract.py imports |
| `docker.engine` | `docker` is the real rootless 28.x engine, not the podman shim |
| `docker.images` | the five tt-model images and ttaw-autoware:humble-2.0.0-dp are loaded |
| `docker.network` | the docker network ttaw exists |
| `cli.plan` | `autoware_tt.py --json plan --layout machine1` parses: one chip, concurrent no, container names equal the plan |
| `cli.status` | `autoware_tt.py --json status` parses (the phase and health of every state file are recorded) |
| `cli.cache_check` | `autoware_tt.py --json cache-check --no-hash` verdicts are recorded |
| `containers.running` | the running containers are a subset of {ttaw-aw-viz, the planner server}; no replay, no other tt-model-*, no leftover ttaw-p5*/ttaw-p3* |
| `hold.heavy` | $TTAW_HOME/tmp/HOLD_HEAVY is absent |
| `host.load` | 1-minute load <= 3.0 (WARN when higher: the drive waits for it) |
| `host.disk` | free disk >= 20 GB in $TTAW_HOME |
| `host.rmem` | net.core.rmem_max >= 5 MB |
| `chip.users` | no other chip user: process scan, holders of /dev/tenstorrent/0 other than the planner server |
| `chip.lock_file` | TTAW_CHIP_LOCK: path, inode, holders |
| `chip.gr00t_lock` | experiments/gr00t/.p150a.lock: inode, holders, age of .device_guard.log |
| `chip.lock_identity` | TTAW_CHIP_LOCK is the file the other chip users lock (decision D5; WARN with the text when it is not) |
| `chip.pins` | firmware and kernel-module pins from the cached reading (file read only; the chip is never read) |
| `chip.host_stack` | the kernel module on disk (modinfo, what the ttserve.sh pre-flight compares) against its pin, the loaded module and the installed SFPI (package metadata only); FAIL = ttserve would refuse every start |
| `chip.mesh_state` | the newest ttserve stop log does not say 'mesh is still dirty ... reboot the HOST' (an unclean stop BEFORE this session; log files only, the chip is never read); FAIL unless a host boot or a later server boot superseded it, or `--ack-dirty-mesh` (then WARN) |
| `owner.planner` | the owner's planner server: /health, last POST /predict, verdict hung\|healthy\|unknown (information) |
| `data.bags` | the four bags of the node runs |
| `data.sample_rosbag` | the sample rosbag of the integrated CenterPoint run |
| `data.maps` | the sample maps |
| `data.ml_models` | ml_models with their ONNX files (needed even for tt) |
| `data.stock_params` | the stock parameter files under aw_ws_tt |
| `data.hf_weights` | the Hugging Face weights are cached (a download inside the session would hold the chip lock) |
| `param.makers` | the parameter makers render into scratch: BEVFormer front_stamp + -accurate URL, BEVDet timeout and jpeg q95 |
| `nodes.dry_run` | every node script --dry-run accepts the recipe argv; launch planning\|logging --dry-run delegates to the recipe |
| `restore.prereq` | DISPLAY, XAUTHORITY, /tmp/.X11-unix, packages.ros.org reachable, run_rviz_sim.sh executable |
| `chain.pins` | the chain globs resolve to files (the pins are recorded at session-begin) |
| `git.state` | git head and the dirty list |

Rows the lead should expect to see as WARN rather than PASS (**REPORTED**, the lead's design; the code is authoritative): `chip.lock_identity` (the D5 finding, with its decision text, section 10), `host.load` when the load is above 3.0, `git.state` on a dirty tree, `restore.prereq` when `packages.ros.org` is unreachable (the stock viz image apt-installs `ros-humble-demo-nodes-cpp` during the restore). `chip.mesh_state` is a WARN only with `--ack-dirty-mesh`. `owner.planner` is information, never a refusal. Online only: a GET on the planner `/health` (3 s timeout), `ttserve status` and the last `POST /predict` time from `docker logs -t --tail`.

### 8.2 `session-begin` (stops nothing)

```
bin/ttaw-rehearsal --session w1 session-begin --cycles 3
```

Add `--chip-lock PATH` to record a lock other than the one `env.sh` gives, `--snapshot-objects` to save one read-only `ros2 topic echo --once` of the object topic from the viz container (to record what the owner placed), `--cp-node replay` to run CenterPoint as a replay (recorded as a deviation). It re-runs the check rows, creates `S`, copies the state files, records `docker ps`, `inspect` and `top` of both owner containers and the `rviz_assist` command line (to recover `--traffic` and `--ped-speed`; the defaults are 10 and 1.2), copies `rviz_assist.log` and `snap_initialpose.log` (the restore truncates them), pins the chain, and writes `owner_stopped.txt` with the exact restore commands BEFORE anything is stopped.

### 8.3 `takedown`

```
bin/ttaw-rehearsal --session w1 takedown
```

Consumer first. (a) `viz_stopped` and `restore_pending` are set and `p5_RESTORE_PENDING.txt` is written BEFORE the stop; then `docker stop -t 30 ttaw-aw-viz`, and the step fails if it is still running. (b) `planner_stopped` is set BEFORE `autoware_tt.py down diffusion-planner --include-foreign`, which has **no timeout and nothing is forced**. **For a hung planner server expect about 2 minutes 46 seconds** (**REPORTED**, the lead's recon: tt-model force-kills the container after its 120 s grace and runs its own mesh reset; the harness never resets anything). The stop is judged by docker state, the state file (`phase=exited`, `t_exit`) and the stop log (`[FAIL]` lines such as fuser, flock, still alive), not by the return code alone. "NOT clean" is a deviation, the flag `planner_stop_unclean` and an event, not an abort; the take-down stop is an event and is not scored (R5b). If the CLI refuses with exit 3 and nothing was stopped, `scripts/tt/ttserve.sh stop diffusion-planner` is run ONCE (a deviation and a Phase 4 defect candidate). If the container may still exist: **exit 8, the planner is NOT restarted**, the manual command is printed. (c) It verifies that no `tt-model-*` container exists and the port is closed, creates `HOLD_HEAVY` if absent, and starts the exclusive-use clock.

**If the first server start after an unclean stop fails** (exit 3 or 4 of the CLI, or `could only pin N of M pages` in the logs): **exit 7**, one restore attempt, no retry loop on a possibly wedged chip. The final lines are `OWNER ACTION NEEDED` and say that **a host reboot may be required (tt-model issue #107, REPORTED in the lead's brief; not re-checked)**. Do not start anything else on the chip.

### 8.4 `warm`

```
bin/ttaw-rehearsal --session w1 warm
```

Runs `cache-check`, then the real `warm <spec>` once per spec whose served profile is not warm (the specs are `diffusion-planner`, `centerpoint:base`, `yolox`, `bevdet`, `bevformer:accurate`; `bevformer:fast` is not warmed), then `cache-check` again. All five verdicts were UNRECORDED at the last Phase 4 check (**REPORTED**, `docs/phase4/README.md` section 6), so each is expected to be warmed here. A lock-busy return code means a queued lock: the harness waits 60 s and retries for up to 15 minutes and never bypasses it. It records `ready_s` per profile (kind `warm`, N=1: these are the first measured boots of YOLOX, BEVDet and BEVFormer after their caches were populated, the open question of PLAN.md line 120) and the JIT cache bytes at the start of each call as the cache-state evidence. No server remains afterwards. `--skip` is a numeric deviation for every spec whose served profile is not warm.

**What "warm" means here (the `served` block of `warm_summary.json`).** `warm <spec>` boots ONE profile, and `cache-check` calls a package PARTIAL while any profile of the ini's `warm_profiles` has no boot record. The ini lists `base tiny` for CenterPoint and `accurate fast` for BEVFormer, and the cycles serve only `base` and `accurate`, so after a correct warm step both packages stay PARTIAL by design (**VERIFIED** in a chip-free run with the real `ttaw_cache` and the real ini, fake servers). The harness therefore judges warm per profile the plan serves: the verdict is WARM, or PARTIAL and the served profile is listed in the record. COLD, UNRECORDED and STALE are never warm. A module whose served profile is still not warm afterwards is a `[numeric]` deviation and its later cells carry `cache_not_warm`. A PARTIAL package whose served profile IS recorded is only a line in `orchestrator.log` (no deviation, no flag; the report treats any deviation line with the word warm as an explanation for a missing warm record, so a benign line must not be one). The one cell that carries `cache_not_warm` by design is the side swap `bevformer:fast` (its profile has no record unless the owner adopted it earlier); the report lists it as an event. The same rule decides which specs the warm step boots, so a package PARTIAL from an earlier session with its served profile recorded is not booted again.

### 8.5 `drive` or `run`

Unattended, in one process (session-begin, take-down, warm, cycles, side swap, session-end and restore):

```
bin/ttaw-rehearsal --session w1 run --cycles 3
```

or, after `session-begin` and `takedown`, the stage alone:

```
bin/ttaw-rehearsal --session w1 drive
```

`run` starts with the same check rows as `session-begin`; a FAIL is exit 3 and nothing is touched. Start either with `run_in_background`, then watch the log (every line is UTC-stamped; the exit code and `exclusive chip use lasted N minutes` are the last lines):

```
tail -n 20 "$TTAW_HOME/logs/p5_w1/orchestrator.log"
bin/ttaw-rehearsal --session w1 status
```

Per step: a load wait (up to 300 s, then it goes on flagged `load_high`), the hold limit (`--max-hold-min`, default 150, stops NEW steps; the rest is `not_run` with the reason, exit 5), the chain drift check (drift stops new work and restores, exit 5, unless `--allow-drift`), then the swap (cycle 1 of the planner is an entry from an empty chip), the state files copied after start and after stop, the stop log, `bench.json`, one `GET /info`, a `/health` check, the node run (the recipe of the plan, a timeout, GPU evidence: a docker-inspect poll of the live node container every 0.5 s, and `nvidia-smi` compute apps at the start, every 20 s while the run lasts, and at the end), the extraction, and `docker logs -t` of the server captured right after the node run and before the next `down`. A stale node container of an interrupted run is removed only if it is one of the plan's own names and was created during this session (`docker stop -t 30`, then `docker rm`, never `-f`).

Failure policy: `infra_failed` is retried once after the state is verified; a second one in a row is exit 6; `bad_result` is data and is never retried. After the last cycle the side swap runs (`switch bevformer:fast --yes`, then the BEVFormer replay on the `...-fast` URL), unless `--side-swap no` (a deviation). `--no-restore` leaves the owner's stack down at the end and takes `--reason TEXT`, which is written to `deviations.txt`; item R11 fails for a `--no-restore` session unless the reason is recorded there. Any other departure from the defaults (`--max-hold-min`, `--load-max`, `--load-wait`, `--allow-drift`, `--allow-uncommitted`) is a line in `deviations.txt`, and the ones that change a number carry the `[numeric]` prefix.

By hand, one verb at a time (each step writes the same record; `drive --resume` continues and skips completed steps):

```
bin/ttaw-rehearsal --session w1 swap planner --cycle 1
bin/ttaw-rehearsal --session w1 run-node planner --cycle 1
bin/ttaw-rehearsal --session w1 swap centerpoint --cycle 1
bin/ttaw-rehearsal --session w1 run-node centerpoint --cycle 1
bin/ttaw-rehearsal --session w1 drive --resume
```

### 8.6 `session-end`

```
bin/ttaw-rehearsal --session w1 session-end
```

`drive` and `run` already end the session through the same path (in a `finally` block and from signal handlers), so this verb is for a hand-walked session and for recovery. Steps: the final `down` of the last server (`final.stop`), verify no `tt-model-*` and no node container, release `HOLD_HEAVY` (only if this session created it), record the end of the exclusive use, then the restore (idempotent, never run when a server may still hold the chip):

- **R0** verify the chip is free and no leftover server of this session; **R1** remove own leftover node containers;
- **R2** `scripts/autoware/run_rviz_sim.sh --backend tt --traffic <recorded> --ped-speed <recorded>`, always **from the repository path** (never from a copy: the container bind-mounts `scripts/autoware`), in its own session, with SIGTERM only after 900 s. It recreates `ttaw-aw-viz`, starts the planner server through ttserve when `/health` is not ok, apt-installs `ros-humble-demo-nodes-cpp`, starts the stack with `--reuse --no-drive --rviz`, and starts `snap_initialpose` and `rviz_assist`. If the ttserve start returns exit 4 (READY but the network attach failed), run `docker network connect ttaw tt-model-diffusion-planner-p150-default` by hand, as Phase 3d did;
- **R3** verify, written to `restore/health.json`: planner `/health` ok within 60 s, the state file `phase=ready`, one `GET /info`, `ttaw-aw-viz` Up, and `docker exec ttaw-aw-viz ps -eo args` shows `rviz2`, `autoware_diffusion_planner_node`, `snap_initialpose.py` and `rviz_assist.py`. Server unhealthy is exit 9; server healthy but the viz verification failed is exit 10. `p5_RESTORE_PENDING.txt` is cleared ONLY after a verified restore. After the restore the planner server is again foreign to the Phase 4 tool (no `started` record), as it is today.

The last console lines are the owner's action list (section 9): `OWNER ACTION NEEDED: set 2D Pose Estimate and 2D Goal Pose, press AUTO`, and the list of what is gone.

### 8.7 `report` and `dashboard` (no chip)

```
bin/ttaw-rehearsal --session w1 report
bin/ttaw-rehearsal --session w1 dashboard
```

`report` writes `results.json`, `readiness.json` and `summary.md` into the session directory; the verdict is computed, never typed. Because item R12 needs a verified dashboard, `report` renders the page in memory and verifies it, so the first pass already carries the final verdict. `dashboard` then writes and verifies `dashboard.html`. A session directory that stays as evidence is not written twice: use `report --out DIR` for another pass. **The lead, not the tool, writes `docs/phase5/results.md` and the Korean summary for the owner** from the computed files; this page is not edited with results (the result sections below stay as a scaffold).

### 8.8 What not to touch during the session

- The two owner containers (the harness stops and restores them), any `tt-model-*` container, and the plan's node containers `ttaw-p5-sim`, `ttaw-p3-sim`, `ttaw-p3-replay`, `ttaw-p3b-replay`, `ttaw-p3c-replay`, `ttaw-p3d-replay`. Never `kill -9`, `docker kill`, `docker rm -f`, `tt-smi -r`, `tt-flash`, `sudo`, and never wrap the harness or `ttserve.sh` in `flock`.
- Files under `scripts/` and `config/` (the chain pins), in particular `scripts/tt/ttserve.sh` (a live holder executes the file in place), `config/ttaw_p5_plan.json`, `scripts/autoware/run_rviz_sim.sh`, `rviz_assist.py`, `snap_initialpose.py`, `rviz_mouse.sh` (the restore runs and mounts them), and `$TTAW_HOME/aw_ws`.
- Other chip users, other heavy jobs on the host (the load wait and the exclusive hold assume a quiet machine), and a second terminal running chip commands.

### 8.9 Recovery

| Exit or event | State | Do |
| --- | --- | --- |
| 3 | nothing was changed | fix the refusal (the message names it) and run the verb again |
| 4, 5, 6 | the stage stopped and the restore was attempted (check `restore/health.json`). Exit 4 from a hand-walked verb with an `OWNER STACK DOWN` line: an unexpected error left the owner's stack down, run the `session-end --restore-only` command it prints | read `orchestrator.log` and `steps/`; to continue the same session: `takedown` again (it takes the owner's stack down a second time, so that is the lead's call; a new stretch of exclusive use starts and the earlier one is kept in the total), then `drive --resume`. A fresh session needs a new id |
| 7 | the chip is unusable after the take-down (an unclean stop of this session, or a mesh that was already dirty before it and was acknowledged); one restore attempt was made | stop; the owner decides about a host reboot; no retry loop |
| 8 | a server may still hold the chip; the planner was NOT restarted | the last lines carry the commands: after `source scripts/env.sh`, `scripts/tt/ttserve.sh stop <model>` (or `bin/autoware-tt down <spec>`), then `bin/ttaw-rehearsal --session <id> session-end --restore-only` |
| 9 | the planner restart failed; the owner's planner is down | the last lines carry `scripts/tt/ttserve.sh start diffusion-planner --wait 1500 --attach-net ttaw`, then `session-end --restore-only` |
| 10 | the planner is healthy, RViz is not back | run `scripts/autoware/run_rviz_sim.sh --backend tt` by hand with the `DISPLAY` and `XAUTHORITY` of `owner_stopped.txt` |
| 130, 143 | INT, TERM or HUP: the current child finished, the record says `interrupted`, the harness restored (unless `--no-restore`); a second signal is only logged. **The signal takes effect only when the current child returns, see "How long a signal takes" below** | check `restore/health.json` |
| SIGKILL of the harness, a reboot or a lost terminal | **cannot be cleaned up by the harness** | `bin/ttaw-rehearsal --session <id> session-end --restore-only` (the same `TTAW_CHIP_LOCK` or `--chip-lock PATH`), remove `$TTAW_HOME/tmp/HOLD_HEAVY` by hand if it is stale, and use the manual commands in `$TTAW_HOME/logs/p5_RESTORE_PENDING.txt` and `owner_stopped.txt` (they name the environment, the `run_rviz_sim.sh` command line and the planner start line) |

**How long a signal takes (INFERENCE from the code, not measured).** The harness never signals or kills a child; INT, TERM and HUP only set a flag that is read when the current child has returned (and in the loops that poll). The longest children are the start calls: `up --no-request` and `warm <spec>` wait up to `boot_timeout_s` = 1500 s (25 minutes) for a boot or for a busy chip lock, because the lock wait counts inside that bound. So a signal sent while a start waits behind a foreign lock can take up to about 25 minutes to act, and a retry of the same swap is not started after it (the flag is checked before every attempt). Other children: `down` of a hung planner about 2 min 46 s (**REPORTED**, the take-down note), a node run up to its timeout (`planner_node` 600 s, `centerpoint_node` 600 s, `replay_node` 400 s). The loops react faster: the poll of a boot that outlived its wait within about 5 s, the lock-busy wait of the warm step within about 1 s. If 25 minutes is too long, the commands in the table above (`ttserve.sh stop <model>` or `bin/autoware-tt down <spec>`, then `session-end --restore-only`) are the manual way; never `kill -9`.

## 9. What the owner loses at the take-down, and what comes back

The restore brings back `ttaw-aw-viz` with RViz, the planner node, `snap_initialpose` and `rviz_assist`, and a healthy planner server. It cannot bring back the state of the running scene. Items marked **REPORTED** come from the lead's brief and recon; nothing here was observed by this page.

- **Lost:** the 2D Pose Estimate, the 2D Goal Pose and the AUTO engagement (the restarted stack starts with `--no-drive`, without a route: **INFERENCE**, as in `docs/phase3/bevformer-matrix.md` section 14.6). After the restore the owner sets pose and goal and presses AUTO again.
- **Lost:** the objects the owner added in RViz: 3 stationary buses at (3736.1, 73728.0), (3746.4, 73775.4) and (3724.1, 73721.5), possibly a parked car at (3749.8, 73784.7), and the pedestrians (**REPORTED**). `session-begin --snapshot-objects` records one `ros2 topic echo --once` of the object topic into `owner/objects_snapshot.txt` as evidence of what existed.
- **Regenerated, not restored:** the 10 roaming cars, 2 buses and 6 walking pedestrians of the scene come back with a new random seed (`rviz_assist.py`'s defaults; `session-begin` recovers only `--traffic` and `--ped-speed`, so a `--buses`, `--pedestrians` or `--scene` given by hand is not carried over). The `rviz_assist` flags are inferred as `--traffic 10 --ped-speed 1.2`: `session-begin` reads them from the running `rviz_assist` command line when it can, and falls back to those two values, which are the defaults of `rviz_assist.py` (**INFERENCE**).
- **Lost:** the RViz view state is not stored anywhere.
- **Kept as evidence:** the old `rviz_assist.log` and `snap_initialpose.log` are copied to `S/owner/` before the restore truncates them.
- **Printed at the end:** the harness prints these as the last console lines, each starting with `OWNER ACTION NEEDED:` (set 2D Pose Estimate and 2D Goal Pose, press AUTO; the buses, the parked car and the pedestrians are gone; the 10 roaming cars, 2 buses and 6 pedestrians of the scene are regenerated with a new seed; the RViz view state is not stored anywhere; the old logs are in `S/owner/`).
- **Changed:** the owner's planner server is stopped (about 2 minutes 46 seconds if it is hung: **REPORTED**) and restarted fresh by the restore. If it was hung, it comes back healthy; if it hangs again, that is decision D7. After the restore it is again foreign to the Phase 4 tool.

## 10. The chip-lock finding

**Finding (D5, VERIFIED on 2026-11-24 by reading files; no lock was taken; paths named `experiments/...` are under `$HOME`).** `TTAW_CHIP_LOCK` on Machine 1 is set in `$TTAW_HOME/env.local.sh` (line 11) to `$HOME/experiments/gr00t.p150a.lock`. The other chip users take a different file, `experiments/gr00t/.p150a.lock` (inside the `gr00t` directory): `experiments/gr00t/bin/with-device.sh` line 8 (**VERIFIED**), and two `run_validation_*when_free.sh` scripts of the same project; pi05 routes every device launch through `gr00t/bin/with-device.sh` (`experiments/pi05/libero_tt/serve_pi05_tt.py` line 13: **VERIFIED**); rldx-1 states that the file is shared with GR00T (`DEVICE_RULES.md` line 15 of its tt-metal tree: **REPORTED**). The two paths are different files with different inodes (**VERIFIED** with `stat`). So the flock that `ttserve.sh` takes on `TTAW_CHIP_LOCK` excludes none of those users today.

**Which statements are wrong.** `docs/phase4/README.md` line 50 ("gr00t and pi05 on Machine 1 only know that file"), `README.md` line 12 and the lead's project memory note (outside the repository) say that all users take the same file. They are wrong on this point. Those files are not edited by this phase (`docs/phase4` and `README.md` are frozen for it); the correction belongs to the lead after the owner's decision.

**What the harness does.** It does not decide. The `check` row `chip.lock_identity` is a WARN with the decision text when `TTAW_CHIP_LOCK` is not the gr00t lock; `chip.lock_file`, `chip.gr00t_lock` and `chip.users` record both inodes and the live holders (a live other chip user is a FAIL). The chosen value is recorded in `session.json`, and the same value is used for the cycles and the restore. Per-chip lock names for chips above 0 (`${TTAW_CHIP_LOCK%.lock}.chip<N>.lock`, `docs/phase4/README.md` section 3) are unverified.

**Choices for the lead and the owner (decision D5: the owner picks the canonical file; the lead aligns `env.local.sh` and the docs).**

- Keep `$HOME/experiments/gr00t.p150a.lock` (the value `env.local.sh` gives today): nothing changes, but the lock excludes none of the other chip users. The only protection is the `check` row scan (processes, and `fuser` on `/dev/tenstorrent/0`) before the take-down, and the record says so (the WARN row).
- Use `experiments/gr00t/.p150a.lock`: the ttserve flock then really excludes the other users for the whole session, and the restored planner server is started under that lock too. Export the value on every command line, for example `TTAW_CHIP_LOCK="$HOME/experiments/gr00t/.p150a.lock" bin/ttaw-rehearsal --session w1 run --cycles 3`, or pass `--chip-lock PATH` to `session-begin`, `run` and `session-end`. A server started under a different lock than the one the restore uses is exactly what the recorded-lock refusal prevents.

## 11. Phase 6 blockers (decisions D1 to D8)

These are DECISION items of the checklist: they need a named person and are never an automatic PASS. They are open questions that this rehearsal's data informs at most; none of them is settled by running it. The title and the decider are those of the checklist in section 7 (full rule text there); the third column restates what each one means for Phase 6.

| Id | Blocker | What it means for Phase 6 | Decider |
| --- | --- | --- | --- |
| D1 | ttserve.sh pre-flight refuses a second tt-model-* container | four servers on four chips cannot start while the ttserve pre-flight refuses a second `tt-model-*` container; the file is frozen, so the owner must approve unfreezing before the lead changes it | owner approves unfreezing; lead implements in Phase 6 with pins and tests updated |
| D2 | Booting on a chip above 0 has never been verified | a first boot on a chip above 0 needs `--allow-untested-chip` and a day-1 check that a process really opens chip N (the manifests bake `TT_METAL_VISIBLE_DEVICES=0`) | owner (QB2 access); lead runs the day-1 check |
| D3 | Ethernet-dispatch patch on QB2 | the planner container's ethernet dispatch (`DIFFUSION_PLANNER_DISPATCH=eth`) stays unverified on QB2 until the board configuration is known | lead after the owner supplies the QB2 configuration |
| D4 | Host CPU headroom and concurrent-versus-solo latency | host CPU headroom with four servers plus the Autoware stack, and concurrent against solo latency, are Phase 6 measurements; until then the swap-scene design rests on Machine 1 solo numbers | lead measures in Phase 6; owner sets the acceptable margin and reads the result |
| D5 | Chip lock identity | the lock named by `TTAW_CHIP_LOCK` excludes none of the other chip users today; per-chip lock names are unverified (section 10) | owner picks the canonical file; lead aligns env.local.sh and docs |
| D6 | QB2 layout and chip numbering | the QB2 chip layout is the PLAN default and was never run | owner |
| D7 | The planner server hung twice on 2026-11-23 | a booth stack needs a watchdog and the cause or a mitigation of the planner server hang (PLAN.md line 175) | lead investigates; owner accepts the residual risk |
| D8 | Open Phase 4 owner decisions the session data informs | the session data informs these open Phase 4 owner decisions and does not make them | owner |

Sources for the facts behind them (all **REPORTED**): D1 `docs/phase4/README.md` section 3 and request 1, and `scripts/tt/ttserve.sh` pre-flight `containers` item; D2 section 9 item 2 of the same page and PLAN.md line 235 (the QB2 day-1 items: **VERIFIED** to exist); D4 PLAN.md Phase 6 (the Phase 6 checkboxes on concurrent latency and host CPU headroom); D6 `config/autoware_tt.ini` `[layout.qb2]`; D8 section 9 of `docs/phase4/README.md`. The first checkbox of PLAN.md Phase 6 is the check that the processes open one chip each (D2, D3). **INFERENCE:** with the pre-flight as it is, a second server cannot start at all, so the D1 change comes before any concurrent check.

## 12. RESULTS - TO BE FILLED AFTER THE SESSION

**No result exists yet.** Nothing below is a measurement. The sections hold only column headings; the lead fills them from `results.json`, `readiness.json` and `summary.md` of the session directory after the chip session, and from nothing else. Every row carries its N.

### Session header

| Session id | Date (UTC) | Git head | Plan file hash | Readiness fingerprint | Chip lock used | Exclusive chip use (minutes) | Exit code | Restore |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |

TO BE FILLED AFTER THE SESSION

### Run table

| Module | Mode | Cycle | Step | Status | Script verdict | GPU hidden verdict | Load high | Notes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |

TO BE FILLED AFTER THE SESSION

### Swap segments per module (one table per module, with N)

| Module | Segment | N | Min | Median | Max | Values | Lock-waited cells listed |
| --- | --- | --- | --- | --- | --- | --- | --- |

TO BE FILLED AFTER THE SESSION

### Node runs

| Module | Cycle | Node ready (s) | Period percentiles and max | Debug timings (median) | First inference (s) | Bag lead (s, printed apart) | Not measured, with reason |
| --- | --- | --- | --- | --- | --- | --- | --- |

TO BE FILLED AFTER THE SESSION

### Warm boots

| Spec | Cache verdict before | Ready (s) | JIT cache bytes at the start call | Cache verdict after | N |
| --- | --- | --- | --- | --- | --- |

TO BE FILLED AFTER THE SESSION

### Side swap bevformer accurate to fast

| Segment | Value (s) | N | Cache-state note |
| --- | --- | --- | --- |

TO BE FILLED AFTER THE SESSION

### Restore

| Planner health | Viz container | Processes seen | Planner boot (s) | Exit code | Pending file cleared | Hold released |
| --- | --- | --- | --- | --- | --- | --- |

TO BE FILLED AFTER THE SESSION

### Deviations

| Line | Numeric | Effect |
| --- | --- | --- |

TO BE FILLED AFTER THE SESSION

### Events that are not results

| Event | Step | Text |
| --- | --- | --- |

TO BE FILLED AFTER THE SESSION

### Computed verdict

| Item id | Kind | Status | Detail |
| --- | --- | --- | --- |

TO BE FILLED AFTER THE SESSION

### What this rehearsal does not say

TO BE FILLED AFTER THE SESSION
