from isaacgymenvs.utils.torch_jit_utils import *
import torch
import os
import numpy as np

def batch_linear_interpolate_poses(
    pose1: torch.Tensor,
    pose2: torch.Tensor,
    max_trans_step: float,
    max_rot_step: float,
):
    """Batch interpolate between poses with limits on translation/rotation steps.

    Args:
        pose1: Starting poses of shape [B, 7]
        pose2: Target poses of shape [B, 7]
        max_trans_step: Maximum translation step between consecutive poses
        max_rot_step: Maximum rotation step (in radians) between consecutive poses

    Returns:
        interp_poses: Interpolated poses of shape [B, T_max, 7]
        timesteps: Actual lengths of each sequence in the batch [B]
    """
    B = pose1.shape[0]
    device = pose1.device

    p1, q1 = pose1[:, :3], pose1[:, 3:]  # [B, 3], [B, 4]
    p2, q2 = pose2[:, :3], pose2[:, 3:]  # [B, 3], [B, 4]

    # Number of steps needed per pose pair, max of translation/rotation steps
    delta_p = p2 - p1  # [B, 3]
    trans_dist = torch.norm(delta_p, dim=1)  # [B]
    n_trans = torch.ceil(trans_dist / max_trans_step).long().clamp(min=1)  # [B]

    theta = quat_diff_rad(q1, q2)  # [B]
    n_rot = torch.ceil(theta / max_rot_step).long().clamp(min=1)  # [B]

    n = torch.maximum(n_trans, n_rot)  # [B]
    T_max = n.max().item()
    timesteps = n  # [B]

    # Mask out steps beyond each pair's required length
    step_idx = torch.arange(T_max + 1, device=device).expand(B, -1)  # [B, T_max+1]
    valid_mask = step_idx <= n.unsqueeze(1)  # [B, T_max+1]

    t = step_idx.float() / n.unsqueeze(1).clamp(min=1)  # [B, T_max+1]
    t = t * valid_mask.float()

    # Interpolate positions (LERP) [B, T_max+1, 3]
    interp_p = p1.unsqueeze(1) + t.unsqueeze(-1) * delta_p.unsqueeze(1)

    # Vectorized SLERP
    interp_q = slerp(
        q1.unsqueeze(1).repeat(1,T_max+1,1),
        q2.unsqueeze(1).repeat(1,T_max+1,1),
        t.unsqueeze(-1)
    ) # [B, T_max+1, 4]

    # Combine into poses [B, T_max+1, 7]
    interp_poses = torch.cat([interp_p, interp_q], dim=-1)

    return interp_poses, timesteps


def load_object_point_clouds(object_files, asset_root):
    ret = []
    for fn in object_files:
        substrs = fn.split('/')
        assert len(substrs)==3, f"Filename should be ObjDatasetName/urdf/xxx.urdf, got {fn}"
        pc_fn = os.path.join(substrs[0], 'pointclouds', substrs[-1].replace('.urdf','.npy'))
        pc = np.load(os.path.join(asset_root, pc_fn))
        ret.append(pc)
    return ret

@torch.jit.script
def transform_points(quat, pt_input):
    quat_con = quat_conjugate(quat)
    pt_new = quat_mul(quat_mul(quat, pt_input), quat_con)
    if len(pt_new.size()) == 3:
        return pt_new[:,:,:3]
    elif len(pt_new.size()) == 2:
        return pt_new[:,:3]

def farthest_point_sample(xyz, npoint, device, init=None):
    """FPS: pick npoint samples from [B, N, 3], returning [B, npoint] indices."""
    B, N, C = xyz.size()
    centroids = torch.zeros(B, npoint, dtype=torch.long).to(device)
    distance = torch.ones(B, N).to(device) * 1e10
    if init is not None:
        farthest = torch.tensor(init).long().reshape(B).to(device)
    else:
        farthest = torch.randint(0, N, (B,), dtype=torch.long).to(device)
    batch_indices = torch.arange(B, dtype=torch.long).to(device)
    for i in range(npoint):
        centroids[:, i] = farthest
        centroid = xyz[batch_indices, farthest, :].view(B, 1, C)
        dist = torch.sum((xyz - centroid) ** 2, -1)
        mask = dist < distance
        distance[mask] = dist[mask]
        farthest = torch.max(distance, -1)[1]
    return centroids
