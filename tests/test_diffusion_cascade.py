import torch
from models.cascade import MotionDiffusionCascade
from models.diffusion import Diffusion


def build():
    model = MotionDiffusionCascade(
        input_feats=6, cond_feats=12, human_cond_joint_num=2,
        num_frames=3, cond_frames=2, latent_dim=16, ff_size=32,
        num_heads=2, num_layers=3, stage1_num_layers=1, dropout=0.0,
        idct_obs=torch.eye(2), relation_agent_sizes=(2, 2),
        relation_bone_edges=((0, 1), (2, 3)))
    diffusion = Diffusion(noise_steps=8, motion_size=(3, 6), device="cpu",
                          ddim_timesteps=3, scheduler="Cosine", coarse_ddim_timesteps=2)
    return model, diffusion


def test_coarse_independent_of_partner_and_refinement_gradients():
    torch.manual_seed(7)
    model, diffusion = build()
    model.eval()
    mod = torch.randn(2, 2, 12)
    altered = mod.clone()
    altered[..., 6:] += 10
    initial = torch.randn(2, 3, 6)
    assert torch.equal(diffusion.sample_coarse(model, mod, initial),
                       diffusion.sample_coarse(model, altered, initial))
    model.train()
    total, coarse, refine = diffusion.cascade_losses(model, torch.randn_like(initial), mod)
    assert all(torch.isfinite(v) for v in (total, coarse, refine))
    refine.backward(retain_graph=True)
    assert all(p.grad is None for p in model.coarse.parameters())
    assert any(p.grad is not None for p in model.refiner.parameters())
    coarse.backward()
    assert any(p.grad is not None for p in model.coarse.parameters())


def test_joint_gate_mask_and_suppression():
    model, _ = build()
    model.eval()
    mod = torch.randn(2, 2, 12)
    mod[1, :, 6:] = 0
    refiner = model.refiner
    gate = model.joint_gate_values(mod)
    assert gate.shape == (2, 2)
    assert torch.all((gate >= 0) & (gate <= 1))
    assert torch.equal(gate[1], torch.zeros_like(gate[1]))
    human, _, _ = refiner.encode_human_condition(mod)
    tokens, glob = refiner.encode_interaction_condition(mod, human)
    assert torch.count_nonzero(tokens[1]) == torch.count_nonzero(glob[1]) == 0
    with torch.no_grad():
        refiner.interaction_gate[-1].bias.fill_(-1000)
    tokens, glob = refiner.encode_interaction_condition(mod, human)
    assert torch.count_nonzero(tokens) == torch.count_nonzero(glob) == 0


def test_independent_ddim_chains_repeatable_with_fixed_noise():
    model, diffusion = build()
    mod = torch.randn(2, 2, 12)
    noise = (torch.randn(2, 3, 6), torch.randn(2, 3, 6))
    opts = {"sample_num": 2}
    result = diffusion.sample_ddim(model, None, mod, opts, noise=noise)
    repeat = diffusion.sample_ddim(model, None, mod, opts, noise=noise)
    assert result.shape == noise[0].shape
    assert torch.isfinite(result).all()
    assert torch.equal(result, repeat)

def test_all_dataset_configs_explicitly_select_cascade():
    from pathlib import Path
    import yaml
    config_dir = Path(__file__).resolve().parents[1] / "cfg"
    for path in sorted(config_dir.glob("*.yml")):
        cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
        assert cfg["model_variant"] == "cascade", path
        assert cfg["interaction_mode"] == "joint_pair", path
        assert 0 < cfg["stage1_num_layers"] < cfg["num_layers"], path
        assert cfg["coarse_ddim_timesteps"] == 8, path
        assert cfg["coarse_loss_weight"] == 1.0, path


def test_backbone_only_exposes_cascade_paths():
    from pathlib import Path
    from models.denoiser import CascadeDenoiser
    model, _ = build()
    assert isinstance(model.coarse, CascadeDenoiser)
    assert isinstance(model.refiner, CascadeDenoiser)
    assert model.coarse.joint_pair_interaction is None
    assert model.refiner.interaction_gate is not None
    assert not hasattr(model.refiner, "_legacy_interaction")
    assert not (Path(__file__).resolve().parents[1] / "models" / "default.py").exists()
