"""Topology and distance biases for human-to-partner attention.

Inspired by the distance, bone adjacency and same-agent indicators in
JRTransformer (https://arxiv.org/abs/2308.04808).
"""

import torch
from torch import nn


class JointPairInteraction(nn.Module):
    def __init__(self, idct_obs, agent_sizes, bone_edges, dim, num_heads, dropout):
        super().__init__()
        self.human_joints = agent_sizes[0]
        self.joint_count = sum(agent_sizes)
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5

        agent_ids = torch.repeat_interleave(torch.arange(len(agent_sizes)), torch.tensor(agent_sizes))
        same_agent = agent_ids[:, None] == agent_ids[None, :]
        bones = torch.zeros_like(same_agent)
        for first, second in bone_edges:
            if not (0 <= first < self.joint_count and 0 <= second < self.joint_count):
                raise ValueError(f"Bone edge {(first, second)} is outside the condition skeleton.")
            if not same_agent[first, second]:
                raise ValueError(f"Bone edge {(first, second)} crosses agent boundaries.")
            bones[first, second] = bones[second, first] = True
        self.register_buffer("same_agent", same_agent, persistent=False)
        self.register_buffer("static_relations", torch.stack((bones, same_agent), dim=-1), persistent=False)
        self.register_buffer("idct_obs", idct_obs.detach().clone(), persistent=False)

        frames = idct_obs.shape[0]
        self.joint_history = nn.Linear(frames, 1, bias=False)
        self.relation_bias = nn.Sequential(nn.Linear(frames + 2, 64), nn.SiLU(), nn.Linear(64, num_heads))
        self.history_norm = nn.LayerNorm(dim)
        self.query = nn.Linear(dim, dim)
        self.key = nn.Linear(dim, dim)
        self.value = nn.Linear(dim, dim)
        self.output = nn.Linear(dim, dim, bias=False)
        self.attention_dropout = nn.Dropout(dropout)

    def _scores(self, query, context):
        query = self.query(query).unflatten(-1, (self.num_heads, self.head_dim)).transpose(1, 2)
        key = self.key(context).unflatten(-1, (self.num_heads, self.head_dim)).transpose(1, 2)
        return (query @ key.transpose(-1, -2)) * self.scale

    @staticmethod
    def _masked_attention(logits, valid):
        # Finite fill followed by masking also gives zero for fully masked rows.
        logits = logits.masked_fill(~valid, torch.finfo(logits.dtype).min)
        return logits.softmax(dim=-1).masked_fill(~valid, 0)

    def attention_weights(self, observed_dct, human_tokens, partner_tokens):
        """Return [B, heads, J_h, J_partner] and partner presence per window."""
        positions = (self.idct_obs.to(observed_dct) @ observed_dct).unflatten(-1, (self.joint_count, 3))
        if positions.dtype in (torch.float16, torch.bfloat16):
            positions = positions.float()
        distance_history = torch.cdist(positions, positions, compute_mode="donot_use_mm_for_euclid_dist")
        distance_history = distance_history.permute(0, 2, 3, 1).to(observed_dct)
        topology = self.static_relations.to(distance_history).expand(observed_dct.shape[0], -1, -1, -1)
        bias = self.relation_bias(torch.cat((distance_history, topology), dim=-1)).permute(0, 3, 1, 2)

        # Missing CoMaD entities are represented by all-zero channels. Check the
        # entire agent so a zero coordinate on an observed joint stays valid.
        has_signal = observed_dct.unflatten(-1, (self.joint_count, 3)).ne(0).any(dim=(1, 3))
        has_signal[:, :self.human_joints] = True
        present = (self.same_agent & has_signal[:, None, :]).any(dim=-1)

        joint_tokens = torch.cat((human_tokens, partner_tokens), dim=2)
        history = self.joint_history(joint_tokens.permute(0, 2, 3, 1)).squeeze(-1)
        # Use the within-agent blocks before scoring cross-agent pairs. Bone
        # adjacency and same-agent membership are constant in the cross block.
        within_mask = self.same_agent & present[:, None, :]
        within = self._masked_attention(self._scores(history, history) + bias, within_mask[:, None])
        history = self.history_norm(history + within.mean(dim=1) @ history)

        human, partner = history.split((self.human_joints, self.joint_count - self.human_joints), dim=1)
        cross_bias = bias[:, :, :self.human_joints, self.human_joints:]
        partner_present = present[:, self.human_joints:]
        weights = self._masked_attention(self._scores(human, partner) + cross_bias, partner_present[:, None, None])
        return weights, partner_present.any(dim=-1)

    def forward(self, observed_dct, human_tokens, partner_tokens):
        weights, has_partner = self.attention_weights(observed_dct, human_tokens, partner_tokens)
        values = self.value(partner_tokens).unflatten(-1, (self.num_heads, self.head_dim))
        # Apply each history-level weight to the entire partner DCT trajectory.
        values = values.permute(0, 3, 2, 1, 4).flatten(-2)
        selected = self.attention_dropout(weights) @ values
        selected = selected.unflatten(-1, (partner_tokens.shape[1], self.head_dim))
        selected = selected.permute(0, 3, 2, 1, 4).flatten(-2)
        return self.output(selected), has_partner
