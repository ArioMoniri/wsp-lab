# $0 diagnosis: wsr_reader unit-time growth (28 Nov 2026, ~11:00Z)
Sources: ledger unit_time; payload process fields only (rounds[].usage seconds/tokens/truncated/refused, rounds[].failure, rounds[].n_evaluated, evaluated[].seconds); controller health/controller_progress.jsonl; worker progress.jsonl (event/kind/seconds/t), heartbeat.json, worker.log, ps/free/nvidia-smi. No gain/lcb/winner/guard field read.

wsr_reader per episode: unit s | LLM s (4 calls, max call) | failed rounds | candidates evaluated
ep0 steer 426 | 26 (7.0) | 3/4 | 12
ep1 proj   91 | 24 (6.3) | 4/4 | 0
ep2 lora  212 | 22 (5.8) | 4/4 | 0
ep3 steer 409 | 27 (7.5) | 3/4 | 12
ep4 proj  123 | 38 (13.2)| 4/4 | 0
ep5 lora 1328 | 48 (14.4)| 2/4 | 24
ep6 steer 737 | 75 (34.4)| 2/4 | 24
ep7 proj 1516 | 28 (8.0) | 0/4 | 48
ep8 lora 2275 | 37 (10.3)| 0/4 | 48
Cause: unit time = fixed + per-candidate cost x candidates; candidates = 12 per parsed round (failed round evaluates nothing), max 4x12 = 48. eps 7-8 are at the maximum.
Per-candidate cost flat: steer/proj ~19-24 s (ep0 24, ep3 23, ep6 19, ep7 22), lora ~33-38 s (ep5 38, ep8 33).
Worker sub-requests per family stable (ep5 vs ep8 lora: dev_eval med 15.2/15.2 s, theta_of 6.2/6.2 s; steer/proj dev_eval 8.8-9.2 s).
Controller<->worker idle gap per sub-request: median 9-13 s, no growth (ep5 12.5, ep6 9, ep7 9, ep8 13). Worker busy share 32-48%.
Retries: none (exactly 1 LLM call per round, 4 per unit; 0 provider errors; 0 refusals). Truncations 2 at ep5/ep6, 0 at ep7/ep8.
External API: yes, the Claude CLI (claude-opus-5-5) is called controller-side from this host, 300 s per-call timeout; LLM time 22-75 s per unit, under 5% of ep7/ep8.
Context: input tokens grow within a unit (history across rounds, by design) and reset per unit (ep6 max 90k, ep7 30k, ep8 27k): no carry-over.
Memory: host used 11.5 GB of 226 GB, 215 GB available; GPU at chunk-end canary 1.37-1.39 GB across chunks 29-37 (no leak); worker.log has 0 error/retry/OOM lines.
R-cache: reader arms use dev_eval/theta_of only; lora theta_of 6.2 s vs steer 0.6 s = the known lora_tv 16-tensor cost (run14 diagnosis), same in ep5 and ep8.
Other arms since run18 began (ep5 on): no drift. Steer/proj ep6/7 equal ep3/4 (wm_e 601/602 vs 641/602; statnn 575/576 vs 589/617; random 482/483 vs 485/496); lora ep8 <= ep5 (wm_e 1284 vs 1417; statnn 1192 vs 1232; random 1060 vs 1222). fugu_team non-monotone, same mechanism (0-24 candidates).
Expectation: a wsr_reader steer unit at 48 candidates ~1,400-1,550 s, above 1.5 x 909.8 = 1,364.7 -> likely a 6th re-price record; below 4x (3,639 s) and 3 h.
