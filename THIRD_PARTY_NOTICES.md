# Third-party code, data and weights

This repository does not redistribute third-party environments, simulators, datasets or model weights.
`setup_third_party.sh` fetches the code below at the versions with which the reported runs were made; datasets and
encoder weights are downloaded from their own sources.

## Fetched by `setup_third_party.sh`

| Component | Source | Version | Licence |
|---|---|---|---|
| Block Pushing and Cube environments (`third_party_envs/envs`: `__init__.py`, `assets`, `block_pushing`, `cube`), unmodified | https://github.com/gaoyuezhou/patch_policy | commit `55ccb4f705d465560e332ff6bd14d9d6c9b26cea` | MIT, Copyright (c) 2024 Zichen Jeff Cui |
| LIBERO (task definitions, assets, environments) | https://github.com/Lifelong-Robot-Learning/LIBERO | commit `8f1084e3132a39270c3a13ebe37270a43ece2a01` | MIT, Copyright (c) 2023 Lifelong Robot Learning |
| MuJoCo 3.2.7 and robosuite 1.4.1 (`third_party_sim_ref`) | PyPI | as named | Apache-2.0 (MuJoCo), MIT (robosuite) |

The environments in `third_party_envs/envs` build on OGBench (Cube; MIT) and on the Block Pushing environment of
Implicit Behavioral Cloning (Apache-2.0); their own notices are inside the fetched files.

## Files of this repository that derive from third-party code

| File | Derived from |
|---|---|
| `src/inference/pusht_env.py` | `envs/pusht.py` of the reference Patch Policy code (MIT), which states that it is adapted from Implicit Behavioral Cloning (Apache-2.0). A shortened copy of the class `PushTEnv` and of its drawing helpers. Removed: the keypoint observation mode (`PymunkKeypointManager`, `PushTKeypointsEnv`, `farthest_point_sampling`), teleoperation and on-screen rendering, the overlay that marks the last action on the frame (switched off in the reference's evaluation environment), the classes `Normalizer` and `PushWrapper` (the role of the wrapper is taken by `src/inference/pusht_env_wrapper.py`) and helpers that nothing called. The frame rendering is moved from `_render_frame()` into `render()`. The physics, the reset, the coverage computation and the rendered frame are the same as in the reference; the other differences are formatting. |
| `src/utils/ema.py` | `models/diffusion_policy/diffusion_ema.py` of the reference Patch Policy code (MIT). Changes: a plain class in place of an `nn.Module` with buffers (decay and step counter are Python numbers), and the default of `power` is 0.75 in place of 2/3. |
| `scripts/measurements/measure_resources.py` | The functions `count_parameters` and `format_params`, and the structure of the timing loop, follow `resources_test.py` of the reference Patch Policy code (MIT). |

Licence notice of the reference Patch Policy code, reproduced as its licence requires:

```
MIT License

Copyright (c) 2024 Zichen Jeff Cui

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## Data and weights (downloaded separately, not part of this repository)

| Item | Source | Licence |
|---|---|---|
| Demonstration datasets of Push-T, Block Pushing, Cube and LIBERO-Goal, as prepared by the reference Patch Policy code | Hugging Face dataset `gaoyuezhou/patch-policy-datasets` | See the dataset card; the LIBERO datasets are released under CC BY 4.0. |
| DINOv2 ViT-S/14 weights (`vit_small_patch14_dinov2.lvd142m`) | Downloaded by `timm` from the Hugging Face Hub on first use | Apache-2.0 |

`assets/architecture.png` shows one frame of the Cube demonstrations of that dataset and maps computed from it.

## Baseline numbers

The paper compares with scores published for Patch Policy (Zhou et al.); these are quoted from that paper and were
not re-run. No baseline code is included here.
