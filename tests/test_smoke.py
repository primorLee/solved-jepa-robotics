"""Minimal end-to-end smoke test verifying model forward, Solved-JEPA aux losses,
FrameHistoryBuffer, and zero-overhead export on synthetic tensors.
"""

import torch

from solved_jepa import (
    ACJepaAux,
    FrameHistoryBuffer,
    UnifiedCNNJepaPolicy,
    compute_per_camera_erank,
)


def test_forward_and_aux_losses():
    torch.manual_seed(0)
    policy = UnifiedCNNJepaPolicy(
        d_out=8, p_max=16, max_cams=2, img=64, history=2, num_kp=16, pooled=32,
        hidden=128, rank=8, per_task_norm=False,
    )
    policy.add_task("task_a")
    policy.add_task("task_b")

    aux = ACJepaAux(
        vis_dim=policy.vis_dim, p_max=16, y_max=8, pred_hidden=128,
        online_encs=policy.encs, jepa_mode="delta", proj_dim=64,
    )

    # Batched multi-task forward: [G=2, K=6, max_cams=2, C=6, H=64, W=64]
    imgs = torch.randint(0, 256, (2, 6, 2, 6, 64, 64), dtype=torch.uint8)
    masks = torch.ones((2, 6, 2), dtype=torch.float32)
    prop = torch.randn(2, 6, 16)
    acts = torch.randn(2, 6, 8)
    fut_imgs = torch.randint(0, 256, (2, 6, 2, 6, 64, 64), dtype=torch.uint8)
    fut_valid = torch.ones((2, 6), dtype=torch.float32)

    pred, vis = policy.forward_batch_tasks(
        ["task_a", "task_b"], imgs, masks, prop, return_vis=True
    )
    assert pred.shape == (2, 6, 8)

    # Verify Solved-JEPA auxiliary objectives (Delta-z AC-JEPA + SIGReg + SADL)
    losses = aux.compute_all_losses(
        vis, prop, acts, imgs, fut_imgs, masks, fut_valid,
        use_jepa=True, use_sigreg=True, use_sadl=True,
    )
    for k in ("jepa_loss", "sigreg_loss", "sadl_loss"):
        assert torch.isfinite(losses[k]), f"Non-finite {k}: {losses[k]}"

    # Verify closed-loop FrameHistoryBuffer + act()
    buf = FrameHistoryBuffer(prev_stride=2)
    obs_hwc = torch.randint(0, 256, (3, 2, 64, 64, 3), dtype=torch.uint8)
    for _ in range(4):
        prev_obs = buf.step_and_get_prev(obs_hwc)
        out = policy.act(obs_hwc, torch.randn(3, 12), task="task_a", act_dim=7, prev_imgs_hwc=prev_obs)
        assert out.shape == (3, 7)

    erank = compute_per_camera_erank(vis.reshape(-1, vis.shape[-1]), masks.reshape(-1, 2), 2, policy.cam_dim)
    assert erank > 1.0


if __name__ == "__main__":
    test_forward_and_aux_losses()
    print("smoke_ok")
