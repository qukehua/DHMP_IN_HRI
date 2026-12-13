"""Two independent diffusion chains: human-only coarse motion and interaction residual."""
from torch import nn
from models.condition_two_stage import MotionTransformerTwoStage


class MotionDiffusionCascade(nn.Module):
    is_cascade = True

    def __init__(self, input_feats, cond_feats, num_layers, stage1_num_layers,
                 interaction_mode="joint_pair", **kwargs):
        super().__init__()
        if interaction_mode != "joint_pair":
            raise ValueError("Cascade requires joint_pair interaction.")
        first = 2 if stage1_num_layers is None else stage1_num_layers
        if not 0 < first < num_layers:
            raise ValueError("Cascade requires at least one block in each independent denoiser.")
        self.num_layers = num_layers
        self.stage1_num_layers = first
        self.input_feats = input_feats
        human_kwargs = {k: v for k, v in kwargs.items()
                        if k not in ("idct_obs", "relation_agent_sizes", "relation_bone_edges")}
        # Separate parameters and separate output heads. Stage I predicts clean DCT.
        self.coarse = MotionTransformerTwoStage(
            input_feats=input_feats, cond_feats=input_feats, num_layers=first,
            stage1_num_layers=first, **human_kwargs)
        # Stage II predicts noise in the residual DCT, conditioned on sampled coarse
        # motion and on observations. Both observation conditions enter its first block.
        self.refiner = MotionTransformerTwoStage(
            input_feats=input_feats, cond_feats=cond_feats, num_layers=num_layers-first,
            stage1_num_layers=0, interaction_mode=interaction_mode,
            joint_gate=True, coarse_condition=True, **kwargs)

    @property
    def joint_pair_interaction(self):
        return self.refiner.joint_pair_interaction

    def joint_pair_attention(self, mod):
        return self.refiner.joint_pair_attention(mod)

    def joint_gate_values(self, mod):
        return self.refiner.joint_gate_values(mod)

    def predict_coarse(self, x, t, mod):
        human = None if mod is None else mod[..., :self.input_feats]
        return self.coarse(x, t, mod=human)

    def predict_residual_noise(self, x, t, mod, coarse):
        return self.refiner(x, t, mod=mod, coarse=coarse)

    def forward(self, x, t, mod=None, *, stage, coarse=None):
        if stage == "coarse":
            return self.predict_coarse(x, t, mod)
        if stage == "refinement":
            return self.predict_residual_noise(x, t, mod, coarse)
        raise ValueError("Unknown cascade stage.")
