# Reproduction entry points

Use [canonical/README.md](../canonical/README.md) for the executed source index, dependency versions, parameter files and extension entry points. Use [data/README.md](../data/README.md) for acquisition and exact split reconstruction.

The public core adapters in `scripts/` remain available for their documented inputs. They expose the preserved scientific functions in `pdpl_frd/`:

- `prepare_masks.py`: observed-label masks and training/validation views.
- `train_protocol_a.py`: supervised CE (`a1`), trajectory-matched CE-replay (`a2`), and PDPL M1 (`a3`).
- `train_protocol_b.py`: supervised CE (`b1`), PDPL M1 (`b2`), and PDPL-WGM (`revised_v1`, an unchanged source identifier).
- `train_auxiliary.py`: the original two-dataset Protocol A M2/M3 public adapter; see the executed extension sources for Ott/DIFrauD.
- `compare_replicates.py`: engineering repeat checks.
- `evaluate.py`: explicit export/evaluation with validation-selected checkpoint and threshold bindings.

Run an entry point with `--help` to inspect its required local paths. Do not replace missing masks, cue-cache identities, replay trajectories or checkpoint bindings with arbitrary inputs. Extension snapshots retain their execution interfaces; a preserved server path is not a portable input package.

The CPU preparation requirements at repository root describe the earlier public packaging environment. The executed environment records under `canonical/` take precedence when reproducing the extension. Installation does not run training or contact a model API.

The three training seeds define reported sample SD. A second run of the same seed is an engineering reproducibility check, not an additional independent observation. M4 is shared; Few-shot varies its fixed example set, not trained weights. Held-out tests follow frozen checkpoint and validation-threshold selection.

Historical results and hosted response caches are not distributed in this checkout. The supporting PDF preserves the completed comparisons; no new inference or metric computation is needed to read it. Fresh API generation is new evidence and may differ because `deepseek-flash` is a dynamic service alias.
