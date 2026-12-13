# DEEPSEEK BASELINE — status: **BLOCKED**

## Why
The spec allows a DeepSeek comparison only through "the previously authorized DeepSeek configuration". It also says:
"if no authorized endpoint is available, mark DeepSeek comparison BLOCKED".

Checks run on 2026-12-13. Only presence was checked; no value was read or printed.
- `DEEPSEEK_API_KEY`: not set in the process, user or machine environment.
- `DEEPSEEK_BASE_URL` and `OPENAI_API_KEY`: also unset.
- The repository has no stored DeepSeek configuration from earlier phases. The only mentions are paper citations.
- I did not use any credential that was pasted into an earlier chat, and I did not ask for one. Credentials are the
  user's to set in their own environment.

**No DeepSeek request was sent. No DeepSeek number appears anywhere in Phase 6.**

## What is ready if the user authorizes it later
`scripts/phase6/deepseek_client.py` (backend `--backend deepseek` in `evaluate.py`) is built to these rules:
- **It sends only synthetic benchmark text:** the harness system prompt and the task prompt. The task prompt is the
  objective plus the inspection output of a synthetic sandbox project.
- **It reads nothing else from the host,** and it never logs or stores the key.
- **It uses the identical harness:** same prompt, same parser (`extract_script`), same sandboxed act and hidden
  check, same reward.
- **Provider or network failures** raise after retries and are never scored as wrong answers.
- **Prices must be supplied** from the provider's current price page at run time (`DEEPSEEK_PRICE_IN/OUT`); none are
  assumed.
- **A dry-run estimate** (`deepseek_client.py estimate --split diag`) reports request and token counts without
  sending anything. The diag set is 60 requests of roughly 600–900 input tokens and at most 400 output tokens each.

To unblock:
1. The user sets `DEEPSEEK_API_KEY` in their own environment.
2. The run is approved after a cost estimate.
3. Run `python scripts/phase6/evaluate.py --split diag --tag deepseek_diag --backend deepseek --max_new 1024`.

The same command on the blind split is allowed only at the final evaluation.

## Consequence for the verdict
Every question that compares against DeepSeek is answered **BLOCKED**. Phase 6 makes no claim about relative
standing against DeepSeek, in either direction.
