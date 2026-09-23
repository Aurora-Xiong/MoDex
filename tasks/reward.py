import torch

def _single_step_success(
    object_pos,          # [E, O, 3]
    object_init_states,  # [E, O, 13]
    table_heights,       # [E]
    palm_pos,            # [E, 3]
    fingertip_pos,       # [E, F, 3]
    num_objects_per_env,
):
    object_delta_z = object_pos[..., 2] - object_init_states[..., 2]  # [E,O]
    lifted = object_delta_z > 0.1  # [E,O]

    min_keypoint_z = torch.min(fingertip_pos[:, :, 2], dim=-1).values  # [E]
    min_keypoint_z = torch.min(min_keypoint_z, palm_pos[:, 2])          # [E]
    hit = min_keypoint_z < table_heights  # [E] bool

    return lifted, hit


def _terminalize(reset_buf, progress_buf, successes, current_successes,
                 has_hit_table, hit, max_episode_length):

    resets = reset_buf.clone()
    resets = torch.where(
        progress_buf >= max_episode_length, torch.ones_like(resets), resets
    )
    progress_buf = torch.where(resets > 0, torch.zeros_like(progress_buf), progress_buf)

    hit = hit | has_hit_table.bool()
    hit = torch.where(resets > 0, torch.zeros_like(hit), hit)
    return resets, progress_buf, hit


def binary_reward(
    reset_buf,
    progress_buf,
    successes,
    current_successes,
    has_hit_table,
    max_episode_length,
    object_pos,
    object_init_states,
    table_heights,
    palm_pos,
    fingertip_pos,
    num_objects_per_env,
    **kwargs,
):
    """Binary reward: 1 iff all objects are lifted >0.1m without a table hit."""
    lifted, hit = _single_step_success(
        object_pos, object_init_states, table_heights,
        palm_pos, fingertip_pos, num_objects_per_env,
    )
    resets, progress_buf, hit = _terminalize(
        reset_buf, progress_buf, successes, current_successes,
        has_hit_table, hit, max_episode_length,
    )

    strict = torch.where(
        (lifted.sum(dim=1) == num_objects_per_env) & (~hit),
        torch.ones_like(successes),
        torch.zeros_like(successes),
    )  # strict measure {0,1}

    current_successes = torch.where(resets > 0, strict, current_successes)
    return strict, resets, progress_buf, strict, current_successes, hit, {}


def curriculum_reward(
    reset_buf,
    progress_buf,
    successes,
    current_successes,
    has_hit_table,
    max_episode_length,
    object_pos,
    object_init_states,
    table_heights,
    palm_pos,
    fingertip_pos,
    num_objects_per_env,
    **kwargs,
):
    """Graded terminal reward: number of lifted objects (0 on table hit).

    Success is still reported strictly (all objects lifted and no table hit).
    """
    lifted, hit = _single_step_success(
        object_pos, object_init_states, table_heights,
        palm_pos, fingertip_pos, num_objects_per_env,
    )
    resets, progress_buf, hit = _terminalize(
        reset_buf, progress_buf, successes, current_successes,
        has_hit_table, hit, max_episode_length,
    )

    num_lifted = lifted.sum(dim=1).float()  # [E] in {0,1,2}

    reward = torch.where(hit, torch.zeros_like(num_lifted), num_lifted)

    truth = torch.where(
        (num_lifted == num_objects_per_env) & (~hit),
        torch.ones_like(successes),
        torch.zeros_like(successes),
    )
    current_successes = torch.where(resets > 0, truth, current_successes)
    return reward, resets, progress_buf, truth, current_successes, hit, {}


REWARD_DICT = {
    "binary_reward": binary_reward,
    "curriculum_reward": curriculum_reward,
}
