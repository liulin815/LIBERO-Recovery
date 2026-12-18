# LIBERO-Recovery-300

An unofficial subset of [LIBERO_Recovery_FailureScenes](https://www.modelscope.cn/datasets/ataier/LIBERO_Recovery_FailureScenes) for evaluating robot policies on failure recovery. We selected **300 of 4,803 scenes**, covering **91 tasks** and **287 episodes**. Each recovery level has 75 scenes. The original suite and level labels are preserved.

## Scene counts

| Suite | L1 | L2 | L3 | L4 | Total |
| --- | ---: | ---: | ---: | ---: | ---: |
| LIBERO-10 | 4 | 11 | 7 | 15 | 37 |
| LIBERO-90 | 12 | 19 | 30 | 15 | 76 |
| LIBERO-Goal | 7 | 15 | 10 | 15 | 47 |
| LIBERO-Object | 51 | 10 | 10 | 15 | 86 |
| LIBERO-Spatial | 1 | 20 | 18 | 15 | 54 |
| **Total** | **75** | **75** | **75** | **75** | **300** |

## Use the scenes

Start with [selection.jsonl](benchmark_failure/index/selection.jsonl). Each row gives the scene ID, suite (`source`), level, and paths to the BDDL definition and simulator state. Resolve these paths from this repository's root. Each `<stem>.bddl` pairs with `<stem>_sim_state.npy` in the same episode folder.

Follow the [upstream evaluation setup](https://github.com/liulin815/LIBERO-Recovery) and point the launcher at a suite folder, for example `--scene_dir /path/to/LIBERO-Recovery-300/benchmark_failure/scenes/libero_spatial`. Keep this subset separate from the full dataset to avoid mixing scenes during evaluation.

All 75 L4 scenes use the original injected states (`l4i_step_*`) without collision repairs. The scene files have been checked for completeness. Successful simulation replay of all 300 original pairs has not been verified.

## Release notes

The subset includes scene and episode annotations. Raw rollout NPZ files are external. An L4 scene's source snapshot may fall outside this subset. The indices cover this selection only, and `vlm_model` retains the model name with local directory paths removed.

A separate visualization archive, `vis_300_all.zip`, is planned for GitHub Releases.

## Attribution

Please credit the [original LIBERO-Recovery project](https://github.com/liulin815/LIBERO-Recovery) and [source dataset](https://www.modelscope.cn/datasets/ataier/LIBERO_Recovery_FailureScenes). See [NOTICE](NOTICE) for the changes made to this subset and [LICENSE](LICENSE) for the Apache License 2.0.
