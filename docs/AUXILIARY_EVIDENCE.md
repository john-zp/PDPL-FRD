# M2, M3 and M4 reproducibility

M1 is the text-only Canonical Paper-Spec PDPL in Protocol A. M2 and M3 use its
method specification with a **jointly trained additive classification side head**.
The shared encoder, semantic branch and classifier remain trainable. This is not
representation concatenation, and only training the side-head parameters is not
the reported method. M4 is a separate direct zero-shot predictor.

## M2: exact deterministic statistical features

`pdpl_frd/auxiliary/heads.py::build_review_signal_features` is byte-preserved from
the sealed auxiliary training implementation. Its two statistical function bodies
were themselves checked against a specific historical implementation. This
limited feature-function equivalence does not give the Legacy model Canonical
identity. The inherited function docstring uses the historical phrase
“stand-ins”; **M2 is statistical evidence and is not LLM evidence**.

For each input, `s = str(text)`, and tokens are
`re.findall(r"[\w']+|[^\w\s]", s.lower(), flags=re.UNICODE)`.
Let `n = max(1, len(tokens))`, `c = max(1, len(s))`. Output is float32, with the
following exact order and no fitted normalization:

| Index | Name | Exact definition |
|---:|---|---|
| 0 | capped token count | `min(n / 256, 1)` |
| 1 | exclamation character rate | number of `!` characters / `c` |
| 2 | question character rate | number of `?` characters / `c` |
| 3 | uppercase character rate | count of characters satisfying Python `isupper()` / `c` |
| 4 | lower token type-token ratio | distinct lower-case tokens / `n` |
| 5 | absolute-term token rate | tokens in the absolute-term list / `n` |
| 6 | hedge-term token rate | tokens in the hedge list / `n` |
| 7 | received substring indicator | 1 if any lower-case token contains `received`, otherwise 0 |

Absolute terms: `perfect`, `best`, `worst`, `amazing`, `miracle`, `everyone`,
`always`, `never`, `guaranteed`.

Hedges: `maybe`, `almost`, `slightly`, `somewhat`, `probably`, `decent`, `expected`.

These lists are English and are applied unchanged to both original-language
datasets. There is no Bengali translation or dataset-specific lexical expansion.
Punctuation is tokenized by the stated expression. An empty/whitespace-only text
has feature 0 equal to `1/256`, other features zero. The input pipeline supplies
empty strings for missing text as documented in data preparation; the extractor
itself stringifies its argument. M2 validity is always one.

## M3: exact Flash dimensions

`prompts/m3_schema.json` and `prompts/m3_cue_system.txt` are the exact frozen role
bytes. Cue JSON key order on the wire need not match the array order; the reader
uses this fixed array order:

| Index | Cue | Meaning |
|---:|---|---|
| 0 | `deception_likelihood` | text-only subjective evidence of fabrication/misrepresentation |
| 1 | `genericness` | genericness and lack of concrete detail |
| 2 | `experiential_specificity` | identifiable first-hand detail; larger is more specific, not more deceptive |
| 3 | `promotional_tone` | promotional/persuasive language rather than positive sentiment alone |
| 4 | `template_repetition` | formulaic repetition within this review only |
| 5 | `internal_inconsistency` | incompatible claims within the review, without external fact checking |

All six values are finite JSON numbers in `[0,1]`; booleans, strings, extra keys,
duplicate keys and nonfinite literals are rejected. No clipping, JSON repair,
markdown extraction or coercion is performed. Exact decimal validation precedes
conversion to Python float and little-endian numpy float32. There is no fitted
normalization. These are numerical auxiliary evidence, not labels, rationales,
hard negatives or calibrated ground-truth probabilities.

## Classification side head

`AuxiliaryLogitHead` has `d -> 16 -> 1` topology, biased linear layers, exact GELU,
and scalar output. `d=8` for M2 (161 parameters) and `d=6` for M3 (129 parameters).
Construction uses float32 on CPU inside a forked CPU RNG seeded with the run seed
(42, 2024 or 2025). The hidden weight uses the PyTorch Linear default uniform
initialization, hidden bias is zero, output weight and bias are zero. The outer
CPU RNG is restored; construction does not touch CUDA RNG. Thus the initial
augmented classification logit equals the core logit exactly.

`ell_aug = ell_core + cue_valid * W2 GELU(W1 cue + b1) + cue_valid * b2`.

Implementation uses a hard `torch.where` gate rather than treating validity as
an additional feature. Invalid M3 evidence contributes exactly zero and gets no
head gradient. Augmented observed-label CE backpropagates into the core and the
head, which is included in the same AdamW optimizer. Mining, SVD construction,
preference credibility and reward calibration consume only the core paths.
Joint training may nevertheless indirectly change later core representations,
projectors and candidates.

The full original `AuxiliaryEngine` and `build_model` syntax trees are preserved
in `pdpl_frd/auxiliary/engine.py`. Five rounds of 200 updates use the same budget,
optimizer and checkpoint rule as M1; there is no auxiliary-specific warm-up.

## Flash generator and first-pass identity

Provider: DeepSeek. Endpoint family: Responses API. Requested model ID: `deepseek-flash`.
The documented mapping at the archived formal generation identity was
`DeepSeek-V4.1-Flash`. Returned API identities were recorded independently.
There is **no immutable provider snapshot guarantee**. The reproducibility
object is the sealed first-pass response cache, not bitwise-reproducible hosted
regeneration. Original-language exact text is the sole user payload field.

The full effective configuration is
`configs/auxiliary/flash_effective_request_config.json`: temperature 0,
reasoning effort `none`, no tools, no history, no retrieval, and separate cue /
zero-shot roles with output limits 256 / 64. `seed`, `top_p`, `store`,
`previous_response_id`, `conversation`, `metadata`, `user`, `truncation`, and the
provider `text.format.strict` field were omitted. JSON Schema was used on the
wire, with strict exact-key/range client acceptance. These are the actual accepted
provider semantics, rather than unsupported parameters claimed from HTTP 200.
`specification.render_payload` renders this exact request offline and has no
network sender. User-template files are documentation; the code sends compact
JSON `{ "review_text": <exact text> }` with no extra metadata.

An exact-text/role/model/prompt/schema/config cache key is defined in
`specification.request_key`. Identical raw text bytes may reuse one response
within the same role and configuration. Role changes and even one whitespace
change produce distinct keys. Completed responses cannot be replaced, repaired
or regenerated for consistency. Uncertain transport must not be blindly retried.
Body response ID plus immutable client UUID bind each accepted response; header
request IDs are optional. Provider/model mismatches stop a queue.

## Missing outputs and M4

A terminal missing/invalid cue has six local `0.5` values and `cue_valid=0`;
these are pre-registered placeholders, not provider outputs or schema-valid
responses. The corresponding M4 missing-output placeholder is probability 0.5.
`specification.failure_placeholder` preserves these distinctions. The reported
train/validation cache had one terminal uncertain cue transport failure; the
associated row does not contribute an auxiliary increment.

M4 uses its own exact prompt/schema and reads the independently generated
`fake_review_probability`, with no sigmoid, calibration, or combination of M3
cues. Each dataset has one **shared zero-shot prediction**. There are no M4 seeds
or seed standard deviations. `evaluation.zero_shot.score_domain_analysis`
applies the validation-only exact-breakpoint threshold rule directly to scores;
final test uses that already-bound threshold.

## Available and withheld artifacts

This repository includes source, prompt/schema bytes, config and cache identity
hashes. It does not redistribute raw review text, provider raw request/response
payloads, trained weights or numerical per-review auxiliary artifacts without
an established redistribution permission. The strict read-only original-cache
reader is included at `auxiliary/cue_cache.py`, so an authorized holder can verify
and consume the original artifact package; the package itself is not embedded.
Without that cache, exact M3/M4 rerun inputs are unavailable from the public
repository alone. Regenerating hosted outputs would be a new realization and
must never be represented as reproducing the paper's first-pass values.

Example commands after external data/snapshot acquisition:

```bash
python scripts/train_auxiliary.py --prepared local_data/amazon42A/manifest.json --snapshot local_models/e2da8e2f811d1448a5b465c236feacd80ffbac7b --method M2 --replicate replicate_1 --output runs/amazon42A_M2_r1
python scripts/train_auxiliary.py --prepared local_data/amazon42A/manifest.json --snapshot local_models/e2da8e2f811d1448a5b465c236feacd80ffbac7b --method M3 --replicate replicate_1 --cue-cache-root local_artifacts/original_flash_cache --output runs/amazon42A_M3_r1
```

Run the two repetitions independently and compare the recorded artifacts. These
commands are real full training paths, not part of the CPU release test suite.
