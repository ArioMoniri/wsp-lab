# wme-c1 run18: may this cycle's parity be used for the main launch after the false defect stop? Ruling and checks (27 Nov 2026)

**Ruling (chair).** The run18 parity may be used for this main launch. This is not the reuse refused on 27 Nov: it is this cycle's own launch-time parity, on the same commit, passed minutes earlier, with no main instance launched since and no change to `src/` or `scripts/`. The guard fix is accepted (an attempt is in flight only if it started after the latest open or resume on a live main instance), and the false-defect incident stays in the run18 evidence.

Conditions, all checked and recorded before `up main`; if any fails, poll for a fresh parity instead. If more than 6 h pass between the parity pass (23:47:09Z) and the main launch, poll for a fresh parity as well.

**Checks (27 Nov, 23:50Z).**

| condition | result |
|---|---|
| HEAD of the run checkout | `0bfe92e0ce4478d304d59c57abc9173fa0e6836b`, 0 tracked changes |
| Parity evidence | `docs/reviews/wme/wme-c1-launch-parity-2026-11-27-l18.json`, this cycle's (produced 23:39:09Z, pass 23:47:09Z), sha256 `ed2d910a…979f`, equal to the value logged when it was written (unaltered). `controller_commit` `0bfe92e`; `pass`, `proceed` and `hf_gen_eq_committed` are all True |
| Engine config | `ec_sha()` = `b98713ec…`, equal to the generation-1 contract's `engine_config_sha256` (`load_att`, from the log). `PL.check_binding(parity, ec_sha)` passes, as `phasel-main --resume` runs it. `attestation.json` stays the generation-0 file and is not the comparison |
| Time | the main launch must begin by 2026-11-28T05:47:09Z (6 h after the parity pass) |

`phasel-main --resume` consumes this evidence in the normal way (`main.sh` selects the newest `…-l18.json`).

**Before the launch.** The fixed guard runs one full dry cycle against the real ledger and the real state, once after the fix and again right before the launch; both must produce no event. The job then resumes from the main pre-check onward, otherwise unchanged. The pre-check tag is l18m2, because evidence files are never overwritten.
