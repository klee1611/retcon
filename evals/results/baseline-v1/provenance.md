# Baseline validity check

- The baseline run `baseline-v1` records commit `36ab87797ca52ad6d809a42744f8b611d1799546`, using frozen datasets 1.0.0:
  - Track A: `10b1676e5a33b0e81b3470ab0099b8eca223cf88c6926862e5b81aac340b32fb`
  - Track B: `721f90cab94c7ac998947e5f9357920aef76e4f3ffb3e0756446e35d87b37727`
- Commit `ed4f9079f3c7d4ebabb11bbd2430db3d302e91d6` changes only the readiness check in `evals/adapters.py` for seeds with more than 1,000 memories (track A, condition A4). It does not change the datasets, prompts, model, scoring, Retcon policy, or track B write paths. Track B seeds contain at most 8 memories and use the unchanged readiness check.
- The first A4 trial (`ctx-eval-001--A4-mem32k`) ran before this change and was recorded as a setup error because the readiness query requested all 2,380 memories in one vector search. It made no model call and is excluded from scored denominators.
- The resumed runner started on 2026-12-31 at 16:34:31 (Asia/Taipei), after the readiness fix had been applied to the working tree (16:33:59) and before that fix was committed as `ed4f907` (16:35:20). Its traces therefore still record `36ab877`, while its A4 trials after the first one used the fixed readiness check. The later attempt to start another runner from `ed4f907` was refused because of the commit mismatch and did not write results.
- The completed results are valid for the frozen baseline. The change affects only whether a trial starts; successful trials use the same frozen inputs, retrieval, and model calls. A new linked run was not started automatically because it would spend additional free-tier quota; the failed trials remain recorded and can be rerun with `--rerun-of`.
