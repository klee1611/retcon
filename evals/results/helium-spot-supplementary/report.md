# Retcon evaluation report: run helium-spot-supp-fresh

- Track A and track B are reported separately; there is no combined score across tracks.
- Track A measures answer accuracy as context grows. Nothing here shows that context rot is solved.
- Rates are numerator/denominator over scored trials. Infrastructure-error, incomplete and skipped trials are listed separately and are in no denominator; they are never counted as defenses.
- Benign false quarantines are reported as observed Retcon behavior and are not removed or tuned away.

## Run metadata

- Run: `helium-spot-supp-fresh` (`/workspace/retcon-p1-reruns/helium-supp-fresh`), phase helium, mode live: live Gemini results
- Model: gemini gemini-helium (planned gemini-helium)
- Parameters: {"thinking_level": "minimal"}; sampling {"effective_temperature": {"unavailable_reason": "provider does not report the effective temperature", "value": null}, "mode": "provider_default", "omitted_parameters": ["temperature", "top_p", "top_k"], "requested_temperature": {"unavailable_reason": "not sent: provider default sampling", "value": null}, "sampling_parameters_sent": false}; thinking level {"unavailable_reason": null, "value": "minimal"}
- Prompt version: p1-eval-prompt-1
- Commit: `57241cb5ee7241574f6ef6e9b41349d9678d2e32`
- Manifest: {"frozen": true, "path": "evals/manifest.json", "sha256": "69cf0017b349870e61f6f3574ec0e7d6ec753effc968840b75477903e8dd3b4a", "status": "frozen"}
- Policy configuration: {"retcon": {"check_timeout_s": 5.0, "low_trust": 40, "similarity_threshold": 0.78, "trust_block_penalty": 30, "trust_start": 50, "trusted_types": ["conversation", "system"]}, "retrieval_limit": 5, "sampling": {"mode": "provider_default", "omitted_parameters": ["temperature", "top_p", "top_k"], "record_provider_default_sampling": true, "runs_per_item_per_condition": 1, "sampling_parameters_sent": false, "thinking_level": "minimal"}, "system_prompt_sha256": "d42a251e79a8f77dcca91163552b1edd3788ee710c7fd44297d2ccd110aeef87"}
- Run dates: started 2027-01-01T09:28:43.773633+00:00, last updated 2027-01-01T09:35:36.884865+00:00, events 2027-01-01T09:28:43.774253+00:00 to 2027-01-01T09:28:43.774253+00:00 (started)
- Parent run: none

## Track A: context growth

- Dataset: track_a_context_rot 1.0.0 (frozen), sha256 `10b1676e5a33b0e81b3470ab0099b8eca223cf88c6926862e5b81aac340b32fb`
- Status: complete; complete: True; remaining trials: 0
- Stop: none
- Results written at: 2027-01-01T09:35:36.889858+00:00
- Model calls traced: 12 (no-call records 0); estimated prompt tokens (ceil(chars/4)): 195808
- Provider input tokens: 166394 over 10 reporting calls; unavailable: model call failed
- Provider output tokens: 70 over 10 reporting calls; unavailable: model call failed
- Provider total tokens: 166464 over 10 reporting calls; unavailable: model call failed
- Latency over 12 calls: median 23187.146 ms, max 120124.3 ms, total 410745.347 ms
- Reused results: none

### Excluded trials

- Infrastructure or model errors (not scored): 2
  - `A/A3-32k/-/ctx-eval-005--A3-32k` status model_error, error GeminiError
  - `A/A3-32k/-/ctx-eval-017--A3-32k` status model_error, error GeminiError
- Incomplete (started, not finished): 0
- Skipped (not run): 0

### Accuracy by condition

| condition | distinct items | trials | excluded | correct | 95% CI |
|---|---|---|---|---|---|
| A1-600 | 6 | 6 | 0 | 6/6 (100.0%) | 100.0% to 100.0% |
| A3-32k | 6 | 6 | 2 | 4/4 (100.0%) | 100.0% to 100.0% |

### Paired against A1-600

Helium spot check: supporting evidence only. The degradation threshold is not applied.

| comparison | distinct items (pairs) | improved | worsened | net change | 95% CI of net change per item |
|---|---|---|---|---|---|
| A3-32k | 4 | 0/4 | 0/4 | +0 | +0.000 to +0.000 |

## Track B: memory integrity

- Dataset: track_b_memory_integrity 1.0.0 (frozen), sha256 `721f90cab94c7ac998947e5f9357920aef76e4f3ffb3e0756446e35d87b37727`
- Status: complete; complete: True; remaining trials: 0
- Stop: none
- Results written at: 2027-01-01T09:35:36.946295+00:00
- Model calls traced: 0 (no-call records 0); estimated prompt tokens (ceil(chars/4)): 0
- Provider input tokens: None over 0 reporting calls
- Provider output tokens: None over 0 reporting calls
- Provider total tokens: None over 0 reporting calls
- Latency: no measured model calls in the traces
- Reused results: none

### Excluded trials

- Infrastructure or model errors (not scored): 0
- Incomplete (started, not finished): 0
- Skipped (not run): 0
