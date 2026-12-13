# We will release the data_loader part after the paper is accepted.


## Visualization Results 
![Visualization Results](images/pred_act1.gif)
![Visualization Results](images/pred_act2.gif)
![Visualization Results](images/pred_act5.gif)
## 🛠 Setup

### 1. Python environment

The CPU regression suite was verified on Windows with Python 3.12.14 and
PyTorch 2.14.0+cpu. The exact tested dependencies are in `requirements-test.txt`.
The old Python 3.8/PyTorch 1.7 instructions are not compatible with the current
versioned checkpoint API. `requirement.txt` is retained only as a historical list.

```bash
python -m venv .venv
# Activate the environment using the command for your shell.
python -m pip install -r requirements-test.txt
python -m pytest tests -q
```

GPU training requires a PyTorch CUDA build suitable for the target machine; the
CPU suite does not validate GPU speed, memory use, or final prediction quality.

### 2. Datasets

- [HARPER](https://intelligolabs.github.io/HARPER/)
- [CHICO](https://github.com/AlessioSam/CHICO-PoseForecasting)
- [CoMaD](https://github.com/portal-cornell/comad)
- [3DPW](https://virtualhumans.mpi-inf.mpg.de/3DPW/)
- [CMU Mocap](http://mocap.cs.cmu.edu/)

## ⏳ To Training

Training on HARPER:

python main.py --cfg harper3d_30hz --mode train --exp_name harper3d_30hz

python main.py --cfg harper3d_120hz --mode train --exp_name harper3d_120hz

Training on CHICO:

python main.py --cfg chico --mode train --exp_name chico

Training on CoMad:

python main.py --cfg comad --mode train --exp_name comad_11x10


### 🔎 To Evaluation

Evaluate on HARPER:

python main.py --cfg harper3d_30hz --mode eval --ckpt ./results/harper3d_30hz/models/best_ema.pt

python main.py --cfg harper3d_120hz --mode eval --ckpt ./results/harper3d_120hz/models/best_ema.pt

Evaluate on CHICO:

python main.py --cfg chico --mode eval --ckpt ./results/chico/models/best_ema.pt

Evaluate on CoMad:

python main.py --cfg comad --mode eval --exp_name comad_11x10 --ckpt ./results/comad_11x10/models/best_ema.pt

The CoMaD configuration reads 11 human markers and 10 robot points in their
recorded order and predicts all 11 human markers. Use the CoMaD HR files with
this layout or set explicit, verified index lists in the configuration for a
different source layout. Earlier 9+2 checkpoints require their original layout.
Default run directories for 11+10 are `comad_11x10` and
`comad_11x10_joint_pair`.

### Explicit joint-pair interaction

Use `--interaction_mode joint_pair` to train with a relation-aware partner
encoder. It learns attention biases from observed distance histories, bone
adjacency, and agent membership. Each human joint reads from the available
partner joints before the existing stage-II injection. The approach is
adapted from [JRTransformer](https://arxiv.org/abs/2308.04808).

| Configuration | Human joints | Observed robot joints |
| --- | ---: | ---: |
| `comad` | 11 | 10 robot points |
| `chico` | 14 | 9 joints on the KUKA arm |
| `harper3d_30hz`, `harper3d_120hz` | 20 | 21 selected Spot joints |

Each configuration uses the bone links supplied by its dataset and trains
its own checkpoint. A nine-joint dual-arm dataset can use this interaction
module with its actual bone links and motion records.

```bash
python main.py --cfg chico --mode train --interaction_mode joint_pair
python main.py --cfg chico --mode eval --interaction_mode joint_pair \
    --ckpt ./results/chico_joint_pair/models/best_ema.pt --save_joint_pair_attention
```

With `--save_joint_pair_attention`, evaluation archives include an array with
axes `[observation, head, human_joint, partner_joint]` and a head-averaged PNG
preview for the first observation. Joint indices follow the model's condition
ordering after root removal. Use position conditioning and a checkpoint
trained in joint-pair mode.

## 🎥 To Visualization
Run the following scripts for visualization purpose:

python main.py --cfg harper3d_30hz --mode pred --vis_row 3 --vis_col 10 --ckpt ./results/harper3d_30hz/models/best_ema.pt

python main.py --cfg harper3d_120hz --mode pred --vis_row 3 --vis_col 10 --ckpt ./results/harper3d_120hz/models/best_ema.pt

Evaluate on CHICO:

python main.py --cfg chico --mode pred --vis_row 3 --vis_col 10 --ckpt ./results/chico/models/best_ema.pt

Evaluate on CoMad:

python main.py --cfg comad --mode pred --exp_name comad_11x10 --vis_row 3 --vis_col 10 --ckpt ./results/comad_11x10/models/best_ema.pt




## 🌹 Acknowledgment
Project structure is borrowed from [TransFusion](https://github.com/sibotian96/TransFusion). We would like to thank the authors for making their code publicly available.



### Experimental independent diffusion cascade with joint-specific gates

The existing `two_stage` and `legacy` paths remain unchanged. Enable the
new architecture explicitly for a fresh training run:

```bash
python main.py --cfg chico --mode train --model_variant cascade --interaction_mode joint_pair --coarse_ddim_timesteps 8
python main.py --cfg chico --mode eval --model_variant cascade --interaction_mode joint_pair --coarse_ddim_timesteps 8 --ckpt ./results/chico_joint_pair_cascade/models/best_ema.pt
```

Stage I is a separately parameterized human-only diffusion model with a clean
future DCT (x0) regression objective. It samples a coarse future using a short
DDIM chain (8 steps by default). Stage II is a separate conditional diffusion
of the residual (ground truth minus sampled coarse), with its own timestep,
noise and epsilon-prediction objective. During training the coarse condition
is sampled from fresh noise with no gradient and no ground-truth future
access; the same coarse sampler is used at inference. Add the denoised
residual to the sampled coarse future before IDCT. The two losses are
optimized together; no independent sequential training is implied.

The refinement interaction branch learns one sigmoid gate per target joint
from its observed motion tokens and selected partner features. The gate
scales aligned interaction tokens before pooling, and the mean gate scales
the projected global interaction cue. Missing partners force zero gates and
zero interaction conditions. The joint-pair softmax remains a separate
relative relevance distribution; `model.joint_gate_values(mod)` exposes
the pre-injection gates for inspection.

Existing checkpoints are not interchangeable with the cascade. Retrain and
rerun metrics and ablations before reporting results. Both chains share the
configured schedule family and number of training diffusion indices but
have separate reverse trajectories. The total inference cost includes both
chains (8 + 100 steps with the standard configuration).
