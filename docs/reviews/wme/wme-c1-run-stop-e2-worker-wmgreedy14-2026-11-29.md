# wme-c1 run19 stop: E2 halted on a run-health incident (worker error, no registered cause) at `e2:wm_greedy:14`, 29 Nov 2026

Written by the operator. Docs-only. Process data only: no outcome field, sealed split or data/evals file was read. On the
instance, only the file listing and the `error` field of the failed unit's result were read.

## What happened

- run19's E2 started at 03:51:39Z, on main `lambda:0f6dd388…`.
- `e2:scripted_reader:14` (its second attempt after the run18 transport fault) completed OK. So did `wsr_reader:14` and
  `fugu_team:14`.
- `e2:wm_greedy:14` (study seq 4633) failed after **9.4 s** with `WorkerError: TypeError: 'NoneType' object is not
  subscriptable`.
  - The worker result's error field has `cause: null` and no traceback. The worker log has none either.
- The controller opened the run-health incident `worker_error` at 05:04:49Z (seq 4634) and recorded the attempt as
  failed with **no registered technical cause** (seq 4635–4636).
- The runguard halted the chain, and the job printed `JOB STOP at e2 rc=1` at 05:04:49Z.
- There was no re-price, no defect (4× or 3 h) and no stall.

## Records just before the failure (study seq, types and labels only)

| seq | record |
|---|---|
| 4610 | `attempt_ok e2:scripted_reader:14` |
| 4617 | `attempt_ok e2:wsr_reader:14` |
| 4619 | `canary` |
| 4629 | `attempt_ok e2:fugu_team:14` |
| 4633 | `attempt_start e2:wm_greedy:14` |
| 4634 | incident |
| 4636 | `attempt_fail e2:wm_greedy:14` (9.4 s, cause null) |

## Diagnosis (operator, preliminary, not verified)

- The failure came within seconds of the unit's start. That suggests a setup or state fault, not the registered
  workload.
- The pattern resembles addendum 13 (incident 2868):
  - In that case, a canary released the model, and the next E2 request reused the cached Env with the released model.
    `e2:random:00` then failed after 11 s on None.
  - Here, a canary (seq 4619) came two units before. The unit in between, `fugu_team:14`, is a reader arm, and
    `wm_greedy:14` may be the first unit after the canary that uses the model.
  - Earlier `wm_greedy` episodes (09–13) completed normally in 444–1,259 s.
- This is a hypothesis only. The worker kept no traceback, and I have not checked the code path. A diagnosis needs the
  chair's direction, for example a local reproduction or a code reading of the `wm_greedy` arm's Env use after a canary.

## Close

- The closing canary started at 05:05Z and passed at 05:07:25Z.
- Termination was requested at 05:07:25Z, and the instance was terminated and reconciled at 05:08:45Z.
- No instance is live. Time from stop to closed: about 4 min.

## State at the stop

| item | value |
|---|---|
| E2 eligible units (r92v2 count) | 161 / 264 (103 left) |
| `e2:wm_greedy:14` | attempt a1 failed, cause null; needs a ruling (record-repair with a registered cause, or otherwise) before a retry |
| charged (ledger) | 84.399 GPU-h-eq |
| cap in force | 128.386 (no new cap_generation; no R8 record) |
| re-price records | 5 (unchanged) |
| r92v2 projection (for information; tripwire withdrawn by addendum 14) | 132.83 |
| open run-health incident | `worker_error` seq 4634, not resolved |
| relaunch overhead | run17 2.294, run18 2.374, run19: parity 1.113 + main before E2 about 0.83 (about 1.95); 18.758 since the run10 stop before run19 |

## Not done (needs a chair ruling)

- No relaunch, re-price, rule change, cap change or `src/` change was made.
- Incident 4634 is still open.
- This report, the run19 checkout record and the l19 / l19m pre-checks are uncommitted in the run checkout (branch
  `run/wme-c1-run19`).
