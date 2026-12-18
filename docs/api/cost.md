# Cost and usage

`max_tokens` and `max_cost_usd` on `Agent` stop further recovery attempts once a run is over
budget. They are checked after a failure, before the next attempt — an agent that burns budget
but never raises runs to completion. See `Agent`'s docstring.

Token counts come from `record_usage` (injected into your callable, or `triage.get_usage_recorder()`)
and are reported automatically by `LLMClassifier` and `SystemOneClassifier`. Cost in USD comes from
the price table below.

## Usage

::: triage.usage.Usage

## UsageMeter

::: triage.usage.UsageMeter

## lookup_cost

::: triage.pricing.lookup_cost

## Price table

`triage.pricing.PRICE_TABLE` maps a model-ID **prefix** to `(input, output)` USD per token. The
longest matching prefix wins, so a dated ID such as `claude-haiku-4-5-20251001` resolves to
`claude-haiku-4-5`.

| Prefix | Input per million tokens | Output per million tokens |
|---|---|---|
| `claude-fable-5`, `claude-mythos-5` | $10 | $50 |
| `claude-opus-5`, `claude-opus-4` | $5 | $25 |
| `claude-sonnet-5`, `claude-sonnet-4` | $3 | $15 |
| `claude-haiku-4-5`, `claude-haiku-4` | $1 | $5 |
| `jev-1.`, `jev-latest`, `jev-preview` | $0.042 | free |

The Jev rate is TypeSafe's published price, checked 2026-12-14 against their pricing pages. It was
not checked against a live response or an invoice. The Anthropic rates are from 2026-06-24.

A model that is not in the table costs `0.0` and logs one warning per model, so `max_cost_usd`
silently does nothing for it. Add your own entry to enable it:

```python
from triage.pricing import PRICE_TABLE

PRICE_TABLE["my-gateway-model"] = (0.000001, 0.000005)  # input, output per token
```

Local servers (Ollama, `laya-serve`) are not in the table, so they count as free.
