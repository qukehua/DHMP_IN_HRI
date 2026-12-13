# A²Fusion: Agent-Aware Diffusion for Stochastic Human Motion Prediction

The only supported architecture is the independent diffusion cascade with
relation-aware joint-pair attention and joint-specific interaction gates.
Dataset loaders will be released after paper acceptance; the core model
and synthetic tests do not require the private loaders.

## Setup

```bash
python -m venv .venv
# Activate the environment using the command for your shell.
python -m pip install -r requirements-test.txt
python -m pytest tests -q
```

GPU training requires a CUDA-compatible PyTorch build and the authors'
dataset loaders. The synthetic tests do not establish benchmark accuracy.

## Datasets

- [HARPER](https://intelligolabs.github.io/HARPER/)
- [CHICO](https://github.com/AlessioSam/CHICO-PoseForecasting)
- [CoMaD](https://github.com/portal-cornell/comad)
- [3DPW](https://virtualhumans.mpi-inf.mpg.de/3DPW/)
- [CMU Mocap](http://mocap.cs.cmu.edu/)

## Training

All six configurations explicitly select `model_variant: cascade` and
`interaction_mode: joint_pair`. No architecture flags are necessary.

```bash
python main.py --cfg harper3d_30hz --mode train
python main.py --cfg harper3d_120hz --mode train
python main.py --cfg chico --mode train
python main.py --cfg comad --mode train
python main.py --cfg 3dpw --mode train
python main.py --cfg cmu_mocap --mode train
```

Stage I samples a human-only coarse future using an independent x0-prediction
diffusion chain (8 DDIM steps by default). Stage II diffuses the residual
between the target and sampled coarse future, using an independent noise draw,
timestep and epsilon-prediction objective. Training uses detached coarse
rollouts from fresh noise, not ground-truth future conditioning. At inference
the sampled residual is added to the coarse future before IDCT. Both losses
are optimized together. The default coarse loss weight is 1.0.

Joint-pair attention uses distance histories, bone adjacency and agent
membership (adapted from [JRTransformer](https://arxiv.org/abs/2308.04808)).
The refinement branch uses an additional sigmoid gate per human joint to
scale interaction features; its global cue is also modulated by the mean
gate. Missing partners have zero interaction conditions.

## Evaluation and visualization

```bash
python main.py --cfg chico --mode eval --ckpt ./results/chico_joint_pair_cascade/models/best_ema.pt --save_joint_pair_attention
python main.py --cfg harper3d_30hz --mode pred --vis_row 3 --vis_col 10 --ckpt ./results/harper3d_30hz_joint_pair_cascade/models/best_ema.pt
```

Default training run directories use the suffix `_joint_pair_cascade`;
CoMaD's 11+10 layout additionally uses `_11x10`. The default CoMaD layout
predicts 11 human markers and observes 10 robot points. Use verified indices
for any other layout. Each dataset has its own checkpoint and skeletal links.
The attention archive uses axes [observation, head, human_joint, partner_joint].
`model.joint_gate_values(mod)` exposes pre-injection gates.

The previous single-chain model and its ST cross-attention path have been
removed from the current source. Old checkpoints are incompatible; retrain
and rerun metrics before reporting results. The previous code remains in Git
history. The default sampling cost is 8 coarse + 100 residual DDIM steps.

## Acknowledgment

Project structure is borrowed from [TransFusion](https://github.com/sibotian96/TransFusion).
