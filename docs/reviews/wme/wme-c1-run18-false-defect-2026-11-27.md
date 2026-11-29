# wme-c1 run18: false defect stop by the guard before the main launch; operator error (27 Nov 2026)

**Sequence (UTC).**

| time | event |
|---|---|
| 20:47 | run18 job started (`run18job.sh`, commit `0bfe92e`) |
| 20:49:57 | parity pre-check (l18) and preflight: pass |
| 23:19:25 | parity launched (2×H100 SXM5, us-south-2), after about 2.5 h of polling |
| 23:47:09 | parity l18: PASS; terminated and confirmed |
| 23:48:48 | main dead-man pre-check (l18m): pass; guard daemon started |
| 23:48:48 | on its first poll, the guard reported `DEFECT wall time e2:scripted_reader:05 268943 s > 10800 s` and stopped the job |
| 23:48:58 | guard end: no main instance live, job ended |

**Cause (operator error in the guard).** The 3-h wall-time defect check (addendum 16, 3b) took the most recent E2 `attempt_start` with no outcome as "in flight". That was `e2:scripted_reader:05` (seq 3508), whose start was left without an outcome when run16 stopped about 75 h earlier. The check did not restrict itself to starts on the current, live main instance. The synthetic tests covered a fresh over-3-h start and a finished start, but not a stale start from a closed instance replayed on the real ledger.

**Consequences.** No main instance was launched, no unit ran, no attempt was used and no study record was written (ticks only). Nothing is live. Spent: the l18 parity instance (about 0.9 GPU-h-eq), whose evidence binds `0bfe92e`.

**Fix (operator script `~/wme-c1-ops/r92v5.py`; no `src/` change).**
- An attempt counts as in flight only if it was started after the latest `instance_open` / `instance_resume` record, and only while a main instance is live.
- Tested on the real ledger: nothing is in flight; the live check returns rc 0; the record chain is unchanged (3 records).
- Synthetic tests: a current-instance start over 3 h is detected; a stale start before a resume is ignored.
- A dry guard cycle on the real ledger gives no event other than its start and end.

**Next.** A ruling is needed on whether the main launch may use the l18 parity of this same cycle (same commit, passed one minute before the false stop, no main launch in between), or whether a new parity is required.
