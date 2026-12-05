# Third-party assets, citations and release status

Download the third-party assets from their upstream sources and follow their applicable terms, including any non-commercial and attribution restrictions. Obtain any additional permissions required for your intended use. This training-generator package contains code and configuration, and uses separately downloaded source assets. Zindi will publish the licence for any released competition dataset with that release.

| Component | Upstream source | Published terms / qualification |
|---|---|---|
| Habitat-Lab 0.3.3 | https://github.com/facebookresearch/habitat-lab/tree/v0.3.3 | MIT source code |
| Habitat-Sim 0.3.3 | https://github.com/facebookresearch/habitat-sim/tree/v0.3.3 | MIT source code; assets have separate terms |
| Habitat v0.3.x benchmark assets | https://huggingface.co/datasets/ai-habitat/hab3_bench_assets | Dataset card: CC BY-NC 4.0; HSSD-derived scene components require their source terms to be considered |
| Habitat Humanoids | https://huggingface.co/datasets/ai-habitat/habitat_humanoids | Dataset card: CC BY-NC-SA 4.0; SMPL-X/motion provenance also needs review |
| Habitat Spot + Arm | https://huggingface.co/datasets/ai-habitat/hab_spot_arm | Custom LICENSE.txt: Boston Dynamics source assets, all rights reserved; upstream notes permission to redistribute with attribution. Do not assume this grants this competition equivalent rights |
| Habitat YCB | https://huggingface.co/datasets/ai-habitat/ycb | Dataset card: CC BY 4.0; includes original YCB attribution |

Exact asset paths, pinned repository revisions and SHA-256 hashes are recorded in `simulator/asset_lock.json`. Fetch assets from upstream and observe their terms. Changes in an upstream license card do not retroactively establish permission for a cached asset revision.

Research citation: Puig et al., *Habitat 3.0: A Co-Habitat for Humans, Avatars and Robots* (2023), https://arxiv.org/abs/2310.13724. Cite Habitat 1.0/2.0 and the upstream scene, body-model and object resources where applicable. Check the published challenge terms for permissions covering use of this kit and any competition data.
