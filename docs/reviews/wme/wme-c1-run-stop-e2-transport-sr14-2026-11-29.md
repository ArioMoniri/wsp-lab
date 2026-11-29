# wme-c1 run18 stop: E2 halted on a run-health incident (transport error) at `e2:scripted_reader:14`, 29 Nov 2026

Written by the operator. Docs-only. Process data only: no outcome field, sealed split or data/evals file was read.

## What happened

- `e2:scripted_reader:14` (attempt a1, study seq 4399) ran for 809.0 s. Then a call to the main instance failed with
  `TransportError: ssh exit 255: Connection timed out during banner exchange` (port 22 timed out).
- The controller recorded the run-health incident `worker_error` (kind `e2_arm`) at 02:07:57Z. It recorded the unit as
  `failed` with cause `infrastructure` (seq 4401–4402).
- The run guard then refused the next unit: `HealthHalt: e2:scripted_reader:14: open run-health incidents ['worker_error'];
  diagnose and report first`.
- The E2 step exited with rc 1 at 02:07:58Z. The run18 job printed `JOB STOP at e2 rc=1`. The guard daemon logged it at
  02:08:25Z.
- This is not an addendum-16 event. There was no re-price, no defect (4× or 3 h) and no stall. It is an ordinary
  incident halt (tripwire D(i), addendum 14 item 6).

## Close

- The operator ran the closing canary on the main instance (`step.sh opclose close --iid … --phase confirmatory`). It
  started at 02:08:43Z, and the canary passed at 02:10:33Z. **So the instance was reachable over SSH again about 2.5 min
  after the timeout.**
- Termination was requested at 02:10:33Z and confirmed by the dead-man at 02:11:48Z. It was reconciled in the ledger at
  02:11:53Z, giving study epoch 83.
- No instance is live (dead-man state).
- Instance hours for this main instance: 72.00 (launched 27 Nov 23:55:52Z).
- Time from stop to closed: about 4 min.
- The job, guard and dead-man sessions were not killed or restarted. Nothing was relaunched.

## State at the stop

| item | value |
|---|---|
| E2 eligible units (ok unit_time, r92v2 count) | 158 / 264 (106 left) |
| `e2:scripted_reader:14` | attempt a1 failed (infrastructure); counted 1, left 2 |
| charged (ledger) | 81.182 GPU-h-eq |
| cap in force | 128.386 (no new cap_generation; no R8 record) |
| re-price records (`~/wme-c1-ops/reprice/records.jsonl`) | 5 (unchanged since 28 Nov 09:54Z) |
| r92v2 projection (for information; tripwire withdrawn by addendum 14) | 130.77 = charged 81.18 + remainder 46.88 + lora_tv excess 2.22 + canaries 0.49 |
| open run-health incident | `worker_error` at 02:07:57Z (seq ≈ 4400), not cleared |

Relaunch overhead (addendum 15 item 8): 14.090 GPU-h-eq up to run16, from addendum 16 item 2. The run17 and run18
launch and parity overheads are not computed in this report.

## Diagnosis (operator, preliminary)

- The failure was in the transport layer, not in the registered workload. The SSH banner exchange timed out once, and
  the instance answered normally about 2.5 min later.
- No GPU, OOM or worker exception is involved.
- Earlier units of this run finished normally, and the chunk canaries passed up to chunk 44.

## Resolution (chair ruling, RULING-wme-c1-bank-halt addendum 17)

- The diagnosis is accepted. The attempt keeps the cause `infrastructure` and counts: 1 used, 2 left.
- Incident 4400 was resolved with `resolve-incident` at 02:13:45Z (resolution seq 4413). No incident is open.
- No record-repair: `infrastructure` is a registered technical cause, so none is required.
- The relaunch is run19 with the run18 design. Until then, no relaunch, re-price, rule change, cap change or `src/`
  change was made.
