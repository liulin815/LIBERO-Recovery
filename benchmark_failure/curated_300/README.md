---
license: Apache License 2.0
---

# LIBERO-Recovery Curated 300

This subset contains **300 original snapshots** from
[LIBERO_Recovery_FailureScenes](https://www.modelscope.cn/datasets/ataier/LIBERO_Recovery_FailureScenes).
Each recovery level has 75 scenes. All BDDL and simulator state files are
included in this checkout.

| Level | Recovery type | Spatial | Object | Goal | LIBERO-10 | LIBERO-90 | Total |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [L1](L1/) | Action Retry | 1 | 51 | 7 | 4 | 12 | 75 |
| [L2](L2/) | Action Adaptation | 20 | 10 | 15 | 11 | 19 | 75 |
| [L3](L3/) | Object State Recovery | 18 | 10 | 10 | 7 | 30 | 75 |
| [L4](L4/) | Environmental Recovery | 15 | 15 | 15 | 15 | 15 | 75 |
| **Total** | | **54** | **86** | **47** | **37** | **76** | **300** |

## Find a scene

- [Selection index](index/selection.jsonl) lists the 300 scene IDs, levels,
  tasks, steps and file paths. Resolve `scene_dir`, `bddl_file` and
  `sim_state_file` from the root of the Git repository.
- [Scene annotations](annotations/scenes/) and
  [episode annotations](annotations/episodes/) provide the original labels.
  The source fields `original_scene_dir` and `npz_path` refer to the upstream
  data. Raw rollout videos and NPZ files are external.
- [L4 provenance](index/injection_provenance.jsonl) describes the injected
  obstructions. The 75 L4 snapshots retain their original contact states,
  including possible overlaps between objects.

## Evaluate

Follow the [repository setup and loader notes](../../README.md#curated-300)
and configure the launcher. Run from the repository root.

```bash
SCENES="$PWD/benchmark_failure/curated_300"

# Evaluate all 300 snapshots
bash examples/LIBERO/eval_files/eval_libero_custom_scene.sh \
  --scene_dir "$SCENES" --num_scenes 0

# Alternatively, evaluate the 75 L4 snapshots only
bash examples/LIBERO/eval_files/eval_libero_custom_scene.sh \
  --scene_dir "$SCENES/L4" --num_scenes 0
```

Use `--num_scenes 0` for all scenes under the chosen directory. The launcher
otherwise samples 30 scenes by default.
