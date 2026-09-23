'''Multi-object dexterous grasping environment (single-step residual RL).'''
import os, sys, re, pickle
import yaml
import random
import torch
import numpy as np
from torch.nn import functional as F

from isaacgym import gymtorch
from isaacgym import gymapi

from isaacgymenvs.utils.torch_jit_utils import *
from isaacgymenvs.tasks.base.vec_task import VecTask
from .reward import REWARD_DICT
from .utils import batch_linear_interpolate_poses, load_object_point_clouds, transform_points
import math
from scipy.spatial.transform import Rotation
from copy import deepcopy
import json

class MultiGrasp(VecTask):
    def __init__(
        self,
        cfg,
        rl_device,
        sim_device,
        graphics_device_id,
        headless,
        virtual_screen_capture,
        force_render,
    ):
        self.init_configs(cfg)

        # precomputed stable rotations / resting heights per object
        self.stable_rotations = None
        self.stable_zs = None
        # per-env sampled object names, shape num_envs * num_objects_per_env
        self.all_obj_nameidx_table = []
        self.all_object_indices = []
        self.object_name_list = []

        super().__init__(
            self.cfg,
            rl_device,
            sim_device,
            graphics_device_id,
            headless,
            virtual_screen_capture,
            force_render,
        )
        print("num obs: {}, num actions: {}".format(self.num_obs, self.num_acts))

        # aim the viewer camera at the geometric center of the env array;
        # offsets are configurable via task.env.render
        if self.viewer != None:
            origins = [self.gym.get_env_origin(e) for e in self.envs]
            cx = sum(o.x for o in origins) / len(origins)
            cy = sum(o.y for o in origins) / len(origins)
            pos_off = self.render_cfg.get("viewer_cam_pos_offset", [0.5, -8.0, 4.0])
            tgt_off = self.render_cfg.get("viewer_cam_target_offset", [0.5, 0.0, 0.3])
            cam_pos = gymapi.Vec3(cx + pos_off[0], cy + pos_off[1], pos_off[2])
            cam_target = gymapi.Vec3(cx + tgt_off[0], cy + tgt_off[1], tgt_off[2])
            self.gym.viewer_camera_look_at(self.viewer, None, cam_pos, cam_target)

        # get gym GPU state tensors
        actor_root_state_tensor = self.gym.acquire_actor_root_state_tensor(self.sim)
        dof_state_tensor = self.gym.acquire_dof_state_tensor(self.sim)
        rigid_body_tensor = self.gym.acquire_rigid_body_state_tensor(self.sim)
        _net_cf_tensor = self.gym.acquire_net_contact_force_tensor(self.sim)
        self.net_cf_tensor = gymtorch.wrap_tensor(_net_cf_tensor).view(self.num_envs, -1, 3)

        self.gym.refresh_actor_root_state_tensor(self.sim)
        self.gym.refresh_dof_state_tensor(self.sim)
        self.gym.refresh_rigid_body_state_tensor(self.sim)
        self.gym.refresh_jacobian_tensors(self.sim)

        _jacobian = self.gym.acquire_jacobian_tensor(self.sim, "robot")
        jacobian = gymtorch.wrap_tensor(_jacobian)
        # jacobian entries corresponding to eef
        self.j_eef = jacobian[:, self.arm_eef_index, :, :self.num_arm_dofs]


        self.dof_state = gymtorch.wrap_tensor(dof_state_tensor)
        self.robot_dof_state = self.dof_state.view(self.num_envs, -1, 2)[
            :, : self.num_robot_dofs
        ]
        self.robot_dof_pos = self.robot_dof_state[..., 0]
        self.robot_dof_vel = self.robot_dof_state[..., 1]

        self.rigid_body_states = gymtorch.wrap_tensor(rigid_body_tensor).view(
            self.num_envs, -1, 13
        )
        self.num_bodies = self.rigid_body_states.shape[1]
        self.root_state_tensor = gymtorch.wrap_tensor(actor_root_state_tensor).view(-1, 13)

        self.num_dofs = self.gym.get_sim_dof_count(self.sim) // self.num_envs
        self.prev_targets = torch.zeros(
            (self.num_envs, self.num_dofs), dtype=torch.float, device=self.device
        )
        self.cur_targets = torch.zeros(
            (self.num_envs, self.num_dofs), dtype=torch.float, device=self.device
        )

        self.successes = torch.zeros(self.num_envs, dtype=torch.float, device=self.device)
        self.current_successes = torch.zeros(self.num_envs, dtype=torch.float, device=self.device)
        self.has_hit_table = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.total_successes = 0
        self.total_resets = 0

        if self.use_sequential_grasp:
            self.grasp_phase = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
            if self.phase1_lift_height_range is not None:
                self.phase1_lift_height_buf = torch.full(
                    (self.num_envs,), float(self.phase1_lift_height),
                    dtype=torch.float, device=self.device)
            self.phase2_start_t = torch.full(
                (self.num_envs,), self.max_episode_length + 1, dtype=torch.long, device=self.device
            )
            self.phase1_frozen_hand_pos = torch.zeros(
                (self.num_envs, self.num_active_hand_dofs), dtype=torch.float, device=self.device
            )

        if self.arm_controller == "qpos" and not self.use_relative_control:
            self.no_op_action = unscale(
                self.robot_dof_default_pos.clone().unsqueeze(0).repeat(self.num_envs, 1)[:, self.arm_dof_indices],
                self.robot_dof_lower_limits[self.arm_dof_indices],
                self.robot_dof_upper_limits[self.arm_dof_indices],
            )
            self.no_op_action = torch.cat([
                self.no_op_action,
                torch.zeros((self.num_envs, self.hand_dof_start_idx - self.num_arm_dofs), dtype=torch.float, device=self.device)
            ], dim=-1)
        elif self.arm_controller == "pose":
            self.no_op_action = self.rigid_body_states.view(-1, 13)[self.eef_idx, 0:7].clone()
        else:
            self.no_op_action = torch.zeros(
                (self.num_envs, self.hand_dof_start_idx), dtype=torch.float, device=self.device
            )
        
        self.no_op_action = torch.cat([
            self.no_op_action,
            unscale(
                self.robot_dof_default_pos.clone().unsqueeze(0).repeat(self.num_envs, 1)[:, self.active_hand_dof_indices],
                self.robot_dof_lower_limits[self.active_hand_dof_indices],
                self.robot_dof_upper_limits[self.active_hand_dof_indices],
            )
        ], dim=-1)
        self.delta_action_scale = to_torch(self.cfg["env"]["deltaActionScale"], dtype=torch.float, device=self.device)


    def init_configs(self, cfg):
        self.cfg = cfg
        self.reward_type = self.cfg["env"]["rewardType"]
        self.reward_function = REWARD_DICT[self.reward_type]

        self.randomize = self.cfg["task"]["randomize"]
        self.randomization_params = self.cfg["task"]["randomization_params"]
        self.aggregate_mode = self.cfg["env"]["aggregateMode"]
        self.debug_vis = self.cfg["env"]["enableDebugVis"]

        self.use_relative_control = self.cfg["env"]["useRelativeControl"]
        self.arm_controller = self.cfg["env"]["armController"]
        self.act_max_ang_vel_arm = self.cfg["env"]["actionsMaxAngVelArm"]
        self.act_max_ang_vel_hand = self.cfg["env"]["actionsMaxAngVelHand"]
        self.max_episode_length = self.cfg["env"]["episodeLength"]
        self.random_episode_length = self.cfg["env"]["randomEpisodeLength"]
        self.reset_time = -1
        assert self.arm_controller in ["qpos", "worlddpose", "eedpose", "pose"]

        self.hand_name = self.cfg["hand_config"]["name"]
        self.hand_specific_cfg = self.cfg["hand_config"]
        self.palm_offset = self.hand_specific_cfg["palm_offset"]

        self.objectCombinations = self.cfg["env"]["objectCombinations"]
        self.stableRotations = self.cfg["env"]["stableRotations"]
        self.stableRotationsFile = self.cfg["env"]["stableRotationsFile"]
        self.single_init_pose_obs = self.cfg["env"]["single_init_pose_obs"]
        self.num_objects_per_env = self.cfg["env"]["num_objects_per_env"]

        # ── grasp reference frame ─────────────────────────────────────────────
        # graspFrame: "auto"     backward compat: useCentroidFrame=True -> centroid, else world
        #             "centroid" MoDex: anchor at the midpoint of the two objects
        #             "obj0"     DemoGrasp-style single-object anchor (obj0)
        #             "world"    no object-centric normalization
        _frame = str(self.cfg["env"].get("graspFrame", "auto")).lower()
        if _frame == "auto":
            _frame = "centroid" if self.cfg["env"].get("useCentroidFrame", False) else "world"
        assert _frame in ("centroid", "obj0", "world"), f"unknown graspFrame: {_frame}"
        self.grasp_frame = _frame
        self.use_object_frame = (_frame != "world")
        print(f"[graspFrame] mode = {self.grasp_frame}")

        self.num_obs_dict = self.hand_specific_cfg["num_obs_dict"]
        self.obs_type = self.cfg["env"]["observationType"]
        # per-object obs entries are repeated num_objects_per_env times
        if self.single_init_pose_obs:
            self.obj_obs_keys = ["objpcl"]
        else:
            self.obj_obs_keys = ["objinitpose", "objpcl"]

        total_obs = 0
        for key, dim in self.num_obs_dict.items():
            if key in self.obs_type:
                obs_dim = self.num_obs_dict[key]
                if key in self.obj_obs_keys:
                    obs_dim *= self.num_objects_per_env
                total_obs += obs_dim
        if self.use_object_frame:
            total_obs += 3  # absolute centroid position
        self.cfg["env"]["numObservations"] = total_obs

        self.cfg["env"]["numStates"] = 0
        self.cfg["env"]["numActions"] = self.hand_specific_cfg["numActions"]

        self.render_cfg = self.cfg["env"]["render"]

        # whole-scene (viewer) video recording config
        self.record_scene_video = self.render_cfg.get("record_scene_video", False)
        self.record_scene_dir = self.render_cfg.get("record_scene_dir", "") or "videos"
        self.record_scene_rounds = int(self.render_cfg.get("record_scene_rounds", 1))
        self.record_scene_fps = int(self.render_cfg.get("record_scene_fps", 30))
        self.record_scene_resolution = [int(x) for x in self.render_cfg.get("record_scene_resolution", [1920, 1080])]
        # capture one frame every N physics substeps
        self.record_scene_substep_every = max(1, int(self.render_cfg.get("record_scene_substep_every", 2)))
        self.record_scene_table_color = list(self.render_cfg.get("record_scene_table_color", [0.62, 0.50, 0.32]))
        self.record_scene_table_size = list(self.render_cfg.get("record_scene_table_size", [0.9, 0.9]))
        self.record_scene_colorize_objects = self.render_cfg.get("record_scene_colorize_objects", True)
        self.record_scene_object_colors = [list(c) for c in self.render_cfg.get(
            "record_scene_object_colors",
            [[0.85, 0.32, 0.28], [0.30, 0.55, 0.80], [0.95, 0.75, 0.25],
             [0.40, 0.70, 0.45], [0.70, 0.45, 0.75], [0.90, 0.55, 0.30]],
        )]
        # robot color override for recording; [] = keep asset materials
        self.record_scene_robot_color = list(self.render_cfg.get("record_scene_robot_color", []))
        # capture state, toggled by the runner at round start/end
        self._scene_capture_active = False
        self._scene_frame_dir = None
        self._scene_frame_idx = 0

        # point clouds
        self.enable_pcl = self.cfg["env"]["enablePointCloud"]
        self.points_per_object = self.cfg["env"]["pointsPerObject"]

        # sequential two-phase grasping
        self.use_sequential_grasp = self.cfg["env"].get("useSequentialGrasp", False)
        self.phase1_lift_height = self.cfg["env"].get("phase1LiftHeight", 0.08)
        self.phase1_lift_height_range = self.cfg["env"].get("phase1LiftHeightRange", None)


    def set_viewer(self):
        """Override base class: create the viewer at a higher resolution so scene
        recordings (write_viewer_image_to_file) are sharper."""
        self.enable_viewer_sync = True
        self.viewer = None
        if self.headless == False:
            cam_props = gymapi.CameraProperties()
            res = getattr(self, "record_scene_resolution", [1920, 1080])
            cam_props.width = int(res[0])
            cam_props.height = int(res[1])
            self.viewer = self.gym.create_viewer(self.sim, cam_props)
            self.gym.subscribe_viewer_keyboard_event(self.viewer, gymapi.KEY_ESCAPE, "QUIT")
            self.gym.subscribe_viewer_keyboard_event(self.viewer, gymapi.KEY_V, "toggle_viewer_sync")
            self.gym.subscribe_viewer_keyboard_event(self.viewer, gymapi.KEY_R, "record_frames")

    def create_sim(self):
        self.dt = self.cfg["sim"]["dt"]
        self.decimation = self.cfg["sim"]["decimation"]
        self.up_axis_idx = 2 if self.cfg["sim"]["up_axis"] == "z" else 1

        self.sim = super().create_sim(
            self.device_id,
            self.graphics_device_id,
            self.physics_engine,
            self.sim_params,
        )
        if self.cfg["env"]["enableRobotTableCollision"]:
            self._create_ground_plane()

        self._create_envs(
            self.num_envs, self.cfg["env"]["envSpacing"], int(np.sqrt(self.num_envs))
        )

        # if randomizing, apply once immediately on startup before the first sim step
        if self.randomize:
            self.apply_randomizations(self.randomization_params)

    def _create_ground_plane(self):
        plane_params = gymapi.PlaneParams()
        plane_params.normal = gymapi.Vec3(0.0, 0.0, 1.0)
        self.gym.add_ground(self.sim, plane_params)

    def _create_envs(self, num_envs, spacing, num_per_row):

        lower = gymapi.Vec3(-spacing, -spacing, 0.0)
        upper = gymapi.Vec3(spacing, spacing, spacing)

        self.asset_root = self.cfg["env"]["asset"]["assetRoot"]
        self.robot_asset_file = self.hand_specific_cfg["robotAssetFile"]

        robot_asset, robot_dof_props, robot_start_pose = self._prepare_robot_asset(
            self.asset_root, self.robot_asset_file
        )

        if self.use_sequential_grasp:
            # Phase 1/2 finger assignment.
            # If the hand yaml defines seq_grasp_phase1_keywords / seq_grasp_phase2_keywords,
            # use those (supports any hand naming convention).
            # Otherwise fall back to shadow-style "TH"/"FF" vs "MF"/"RF"/"LF" keywords.
            if "seq_grasp_phase1_keywords" in self.hand_specific_cfg:
                p1_kw = self.hand_specific_cfg["seq_grasp_phase1_keywords"]
                p2_kw = self.hand_specific_cfg["seq_grasp_phase2_keywords"]
                self.phase1_hand_local_idx = [
                    i for i, name in enumerate(self.active_hand_dof_names)
                    if any(kw in name for kw in p1_kw)
                ]
                self.phase2_hand_local_idx = [
                    i for i, name in enumerate(self.active_hand_dof_names)
                    if any(kw in name for kw in p2_kw)
                ]
            else:
                # Default: shadow-style keyword matching
                self.phase1_hand_local_idx = [
                    i for i, name in enumerate(self.active_hand_dof_names)
                    if "TH" in name or "FF" in name
                ]
                self.phase2_hand_local_idx = [
                    i for i, name in enumerate(self.active_hand_dof_names)
                    if "MF" in name or "RF" in name or "LF" in name
                ]
            print(f"[SeqGrasp] Phase1 fingers: {[self.active_hand_dof_names[i] for i in self.phase1_hand_local_idx]}")
            print(f"[SeqGrasp] Phase2 fingers: {[self.active_hand_dof_names[i] for i in self.phase2_hand_local_idx]}")
            # Guard against silent mis-splits (e.g. shadow-style fallback matching
            # nothing on a hand with different joint naming): every active hand dof
            # must belong to exactly one phase.
            p1, p2 = set(self.phase1_hand_local_idx), set(self.phase2_hand_local_idx)
            assert p1 and p2 and not (p1 & p2) and len(p1) + len(p2) == len(self.active_hand_dof_names), (
                f"[SeqGrasp] Bad phase split for hand '{self.hand_specific_cfg['name']}': "
                f"phase1={sorted(p1)}, phase2={sorted(p2)}, "
                f"num_active_hand_dofs={len(self.active_hand_dof_names)} "
                f"({self.active_hand_dof_names}). Define seq_grasp_phase1_keywords / "
                f"seq_grasp_phase2_keywords in the hand yaml so the two phases are "
                f"non-empty, disjoint, and cover all active hand dofs."
            )

        self.num_object_shapes = 0
        self.num_object_bodies = 0

        # load objects
        self.multi_object = self.cfg["env"]["asset"]["multiObject"]

        if self.multi_object:
            object_assets = []
            object_asset_dir = self.cfg["env"]["asset"]["multiObjectList"].split('/')[0] + '/urdf/'
            with open(os.path.join(self.asset_root, self.cfg["env"]["asset"]["multiObjectList"]), 'r') as f:
                object_asset_fn_list = sorted(yaml.safe_load(f))
            self.object_fns = [os.path.join(object_asset_dir, fn) for fn in object_asset_fn_list]
            for fn in self.object_fns:
                object_asset, _ = self._prepare_object_asset(self.asset_root, fn)
                object_assets.append(object_asset)
        else:
            object_urdf = self.cfg["env"]["asset"]["objectAssetFile"]
            self.object_names = [object_urdf]
            object_asset, _ = self._prepare_object_asset(self.asset_root, object_urdf)
            self.object_fns = [object_urdf]

        # object point clouds (used for the objpcl observation)
        if self.enable_pcl:
            self.object_pcls = load_object_point_clouds(self.object_fns, self.asset_root)
            self.all_obj_pcl_buf = torch.zeros((num_envs, self.num_objects_per_env, self.points_per_object, 3), device=self.device, dtype=torch.float)

        # stable rotations and resting heights for object initialization
        self.load_stable_rotations(self.object_pcls)

        table_asset, table_start_poses, mat_asset, mat_start_pose, wall_asset, wall_start_pose,\
             wooden_table_asset, wooden_table_start_pose = self._prepare_table_asset()

        if self.render_cfg["appearance_realistic"]:
            self.wall_indices, self.mat_indices, self.wooden_table_indices = [], [], []

        self.envs = []
        self.eef_idx =  []
        self.robot_indices = []
        self.table_indices = []
        self.robot_start_states = []
        self.table_start_pos, self.mat_start_pos = [], []

        for i in range(len(self.object_fns)):
            print("object asset fn: ", self.object_fns[i % len(self.object_fns)])

        self.robot_handle_list = []
        for i in range(num_envs):
            env_ptr = self.gym.create_env(self.sim, lower, upper, num_per_row)

            # aggregate size
            max_agg_bodies = self.num_robot_bodies + self.num_object_bodies * self.num_objects_per_env + 1 # robot + object + table
            max_agg_shapes = self.num_robot_shapes + self.num_object_shapes * self.num_objects_per_env + 1
            if self.render_cfg["appearance_realistic"]:
                # add mat and wall bodies
                max_agg_bodies += 3
                max_agg_shapes += 3
            if self.aggregate_mode > 0:
               self.gym.begin_aggregate(env_ptr, max_agg_bodies, max_agg_shapes, True)

            # create robot actor
            robot_actor = self.gym.create_actor(
                env_ptr, robot_asset, robot_start_pose, "robot", i, -1 if self.cfg["env"]["enableSelfCollision"] else 1, 1 # seg id=1
            )

            self.robot_handle_list.append(robot_actor)

            # optional robot recoloring for scene recording
            if getattr(self, "record_scene_video", False) and len(self.record_scene_robot_color) == 3:
                rcol = gymapi.Vec3(*self.record_scene_robot_color)
                for b in range(self.gym.get_actor_rigid_body_count(env_ptr, robot_actor)):
                    self.gym.set_rigid_body_color(env_ptr, robot_actor, b, gymapi.MESH_VISUAL, rcol)

            self.robot_start_states.append(
                [robot_start_pose.p.x,robot_start_pose.p.y,robot_start_pose.p.z,
                robot_start_pose.r.x,robot_start_pose.r.y,robot_start_pose.r.z,
                robot_start_pose.r.w,0,0,0,0,0,0,])
            self.gym.set_actor_dof_properties(env_ptr, robot_actor, robot_dof_props)
            robot_idx = self.gym.get_actor_index(
                env_ptr, robot_actor, gymapi.DOMAIN_SIM
            )

            self.robot_indices.append(robot_idx)

            # add objects
            if self.multi_object:

                # Build object-pair splits. "training" pairs exclude adjacent asset
                # indices (incl. the wrap-around pair); "testing" pairs are the
                # complement. Kept verbatim: pair order feeds the per-env sampling.
                # ===================================================================
                default_valid_pairs = []  # all combinations
                training_valid_pairs = [] # non-adjacent combinations
                testing_valid_pairs = []  # adjacent combinations

                for itt in range( len(object_assets) ):
                    for jtt in range( len(object_assets) ):
                        default_valid_pairs.append((itt, jtt))
                        if abs(itt - jtt) != 1:
                            # wrap-around neighbours (0, N-1) / (N-1, 0) also count as adjacent
                            if not ((itt == 0 and jtt == len(object_assets) - 1) or (itt == len(object_assets) - 1 and jtt == 0)):
                                training_valid_pairs.append((itt, jtt))
                            else:
                                testing_valid_pairs.append((itt, jtt))
                        else:
                            testing_valid_pairs.append((itt, jtt))

                default_valid_pairs.sort()
                training_valid_pairs.sort()
                testing_valid_pairs.sort()

                default_count = len(object_assets) * len(object_assets)
                training_count = len(object_assets) * (len(object_assets) - 2)
                testing_count = len(object_assets) * 2
                if( len(object_assets) == 2):
                    training_count = 2
                    testing_count = 2

                assert len(default_valid_pairs) == default_count
                assert len(training_valid_pairs) == training_count
                assert len(testing_valid_pairs) == testing_count

                def seed_to_pair(seed):
                    if (self.objectCombinations == "training"):
                        index = seed % training_count
                        return training_valid_pairs[index]
                    elif (self.objectCombinations == "testing"):
                        index = seed % testing_count
                        return testing_valid_pairs[index]
                    elif (self.objectCombinations == "default"):
                        index = seed % default_count
                        return default_valid_pairs[index]
                    elif (self.objectCombinations == "random"):
                        return seed_to_tuple(seed)
                    else:
                        print("seed_to_pair: unknown objectCombinations mode!")

                def seed_to_tuple(seed):
                    # Used when num_objects_per_env >= 3: deterministically sample
                    # num_objects_per_env distinct object asset indices per env.
                    num_assets = len(object_assets)
                    K = self.num_objects_per_env

                    g = torch.Generator(device="cpu")
                    g.manual_seed(int(seed))

                    perm = torch.randperm(num_assets, generator=g)
                    indices = perm[:K]

                    return tuple(indices.tolist())

            if self.num_objects_per_env == 2:
                obj_choice = seed_to_pair(i)
            else:
                obj_choice = seed_to_tuple(i)
            self.all_obj_nameidx_table.append([])
            self.all_object_indices.append([])
            for obj_i in range(self.num_objects_per_env):
                load_object_idx = obj_choice[obj_i]
                object_asset = object_assets[load_object_idx]

                full_path = self.object_fns[load_object_idx]
                obj_name = os.path.splitext(os.path.basename(full_path))[0]
                # all_obj_nameidx_table[i][j]: name of object j in env i
                self.all_obj_nameidx_table[i].append(obj_name)

                object_handle = self.gym.create_actor(
                    env_ptr, object_asset, gymapi.Transform(), f"object_{obj_i}", i, -1, 2  # seg id=2
                )
                object_idx = self.gym.get_actor_index(
                    env_ptr, object_handle, gymapi.DOMAIN_SIM
                )

                self.all_object_indices[i].append(object_idx)

                if self.enable_pcl:
                    self.all_obj_pcl_buf[i, obj_i] = to_torch(self.object_pcls[load_object_idx], dtype=torch.float32, device=self.device)

                object_rb_props = self.gym.get_actor_rigid_shape_properties(env_ptr, object_handle)
                for j in range(len(object_rb_props)):
                    object_rb_props[j].friction = self.cfg["env"]["objectFriction"]
                self.gym.set_actor_rigid_shape_properties(env_ptr, object_handle, object_rb_props)

                # Colorize objects (cycling palette) for nicer recordings
                if getattr(self, "record_scene_video", False) and self.record_scene_colorize_objects \
                        and len(self.record_scene_object_colors) > 0:
                    pal = self.record_scene_object_colors
                    col = gymapi.Vec3(*pal[(i * self.num_objects_per_env + obj_i) % len(pal)])
                    for b in range(self.gym.get_actor_rigid_body_count(env_ptr, object_handle)):
                        self.gym.set_rigid_body_color(env_ptr, object_handle, b, gymapi.MESH_VISUAL, col)

            # add table
            table_handle = self.gym.create_actor(
                env_ptr, table_asset, table_start_poses[i], "table", i, -1, 0
            )
            table_idx = self.gym.get_actor_index(
                env_ptr, table_handle, gymapi.DOMAIN_SIM
            )
            self.table_indices.append(table_idx)
            self.table_start_pos.append([table_start_poses[i].p.x, table_start_poses[i].p.y, table_start_poses[i].p.z])

            if (not self.cfg["env"]["enableRobotTableCollision"]) and i<self.num_envs//2:
                assert not self.cfg["env"]["enableSelfCollision"] # robot collision filter should not be 0
                props = self.gym.get_actor_rigid_shape_properties(env_ptr, table_handle)
                props[0].filter = 1
                self.gym.set_actor_rigid_shape_properties(env_ptr, table_handle, props)

            # add other visual parts (mat, wall, wooden table)
            if self.render_cfg["appearance_realistic"]:
                mat_handle = self.gym.create_actor(
                    env_ptr, mat_asset, mat_start_pose, "mat", i, -1, 0
                )
                mat_idx = self.gym.get_actor_index(
                    env_ptr, mat_handle, gymapi.DOMAIN_SIM
                )
                self.mat_indices.append(mat_idx)
                self.mat_start_pos.append([mat_start_pose.p.x, mat_start_pose.p.y, mat_start_pose.p.z])
                wall_handle = self.gym.create_actor(
                    env_ptr, wall_asset, wall_start_pose, "wall", i, -1, 0
                )
                wall_idx = self.gym.get_actor_index(
                    env_ptr, wall_handle, gymapi.DOMAIN_SIM
                )
                self.wall_indices.append(wall_idx)
                wooden_table_handle = self.gym.create_actor(
                    env_ptr, wooden_table_asset, wooden_table_start_pose, "wooden_table", i, -1, 0
                )
                wooden_table_idx = self.gym.get_actor_index(
                    env_ptr, wooden_table_handle, gymapi.DOMAIN_SIM
                )
                self.wooden_table_indices.append(wooden_table_idx)

                if getattr(self, "record_scene_video", False):
                    # For recording: paint mat and table box in a uniform table color
                    tcol = gymapi.Vec3(*self.record_scene_table_color)
                    self.gym.set_rigid_body_color(env_ptr, mat_handle, 0, gymapi.MESH_VISUAL, tcol)
                    self.gym.set_rigid_body_color(env_ptr, table_handle, 0, gymapi.MESH_VISUAL, tcol)

                if (not self.cfg["env"]["enableRobotTableCollision"]) and i<self.num_envs//2:
                    assert not self.cfg["env"]["enableSelfCollision"] # robot collision filter should not be 0
                    props = self.gym.get_actor_rigid_shape_properties(env_ptr, mat_handle)
                    props[0].filter = 1
                    self.gym.set_actor_rigid_shape_properties(env_ptr, mat_handle, props)
                    props = self.gym.get_actor_rigid_shape_properties(env_ptr, wooden_table_handle)
                    props[0].filter = 1
                    self.gym.set_actor_rigid_shape_properties(env_ptr, wooden_table_handle, props)

            if self.aggregate_mode > 0:
                self.gym.end_aggregate(env_ptr)

            self.envs.append(env_ptr)
            eef_idx = self.gym.find_actor_rigid_body_index(
                env_ptr, robot_actor, self.hand_specific_cfg["eef_link"], gymapi.DOMAIN_SIM
            )
            self.eef_idx.append(eef_idx)

        self.robot_start_states = to_torch(
            self.robot_start_states, device=self.device
        ).view(num_envs, 13)

        self.object_init_states = to_torch(
            self.object_init_states, device=self.device
        ).view(num_envs, self.num_objects_per_env, 13)

        self.fingertip_handles = to_torch(
            self.fingertip_handles, dtype=torch.long, device=self.device
        )
        self.palm_handle = to_torch(
            self.palm_handle, dtype=torch.long, device=self.device
        )
        self.robot_indices = to_torch(
            self.robot_indices, dtype=torch.long, device=self.device
        )

        self.all_object_indices = to_torch(
            self.all_object_indices, dtype=torch.long, device=self.device
        )
        self.table_indices = to_torch(
            self.table_indices, dtype=torch.long, device=self.device
        )
        self.eef_idx = to_torch(self.eef_idx, dtype=torch.long, device=self.device)

        # max range (m) of per-object position offsets at reset
        if self.num_objects_per_env < 3:
            self.object_reset_max_range = 0.075
        else:
            self.object_reset_max_range = 0.15
        if not (self.cfg["env"]["objectResetPositionMaxRange"] == 0.075) and not (self.cfg["env"]["objectResetPositionMaxRange"] == 0.15):
            self.object_reset_max_range = self.cfg["env"]["objectResetPositionMaxRange"]

        # max range (m) of the object cluster center offset at reset
        self.object_cluster_max_range = 0.0
        if not (self.cfg["env"]["ClusterMaxRange"] == 0.0):
            self.object_cluster_max_range = self.cfg["env"]["ClusterMaxRange"]

        print(f"object reset max_range: {self.object_reset_max_range}")
        print(f"object cluster max_range: {self.object_cluster_max_range}")

        # minimum inter-object separation for sequential grasping
        self.seq_grasp_min_separation = self.cfg["env"].get("seqGraspMinSeparation", 0.0)

        self.reset_random_rot = self.cfg["env"]["resetRandomRot"]
        self.table_height_range = to_torch(self.cfg["env"]["tableHeightRange"], dtype=torch.float, device=self.device)
        self.ee_safe_workspace = to_torch(self.cfg["env"]["eeSafeWorkspace"], dtype=torch.float, device=self.device)

        self.reset_dof_pos_noise = self.cfg["env"]["resetDofPosRandomInterval"]

        self.reset_hand_dof_pos_full_range = self.cfg["env"]["resetHandDofPosFullRange"]
        self.table_start_pos = to_torch(
            self.table_start_pos, dtype=torch.float, device=self.device
        )

        if self.render_cfg["appearance_realistic"]:
            self.wall_indices = to_torch(
                self.wall_indices, dtype=torch.long, device=self.device
            )
            self.mat_indices = to_torch(
                self.mat_indices, dtype=torch.long, device=self.device
            )
            self.wooden_table_indices = to_torch(
                self.wooden_table_indices, dtype=torch.long, device=self.device
            )
            self.mat_start_pos = to_torch(
                self.mat_start_pos, dtype=torch.float, device=self.device
            )

        # load tracking reference
        with open(self.cfg["env"]["trackingReferenceFile"], "rb") as f:
            self.tracking_reference = pickle.load(f)
        for key in self.tracking_reference:
            self.tracking_reference[key] = to_torch(
                self.tracking_reference[key], dtype=torch.float, device=self.device
            ).unsqueeze(0).repeat(self.num_envs, 1, 1)
        self.T_ref = self.tracking_reference["wrist_initobj_pos"].shape[1]
        # stage-specific reference for sequential grasping: phase 2 may use its own
        # trajectory. When unset (default), phase 2 reuses phase 1's trajectory,
        # which is exactly the original behavior.
        _p2_file = str(self.cfg["env"].get("trackingReferenceFilePhase2", "") or "")
        if _p2_file:
            with open(_p2_file, "rb") as f:
                self.tracking_reference_p2 = pickle.load(f)
            for key in self.tracking_reference_p2:
                self.tracking_reference_p2[key] = to_torch(
                    self.tracking_reference_p2[key], dtype=torch.float, device=self.device
                ).unsqueeze(0).repeat(self.num_envs, 1, 1)
            assert self.tracking_reference_p2["wrist_initobj_pos"].shape[1] == self.T_ref, (
                f"phase-2 reference T={self.tracking_reference_p2['wrist_initobj_pos'].shape[1]} "
                f"!= phase-1 T={self.T_ref}")
            assert self.tracking_reference_p2["hand_qpos"].shape[2] == self.tracking_reference["hand_qpos"].shape[2], \
                "phase-2 reference hand dof count != phase-1"
            print(f"[SeqGrasp] phase-2 stage-specific reference: {_p2_file}")
        else:
            self.tracking_reference_p2 = self.tracking_reference
        self.T_ref_start_lifting = self.cfg["env"]["trackingReferenceLiftTimestep"]
        self.randomize_tracking_reference = self.cfg["env"]["randomizeTrackingReference"]
        self.randomize_tracking_reference_range = to_torch(self.cfg["env"]["randomizeTrackingReferenceRange"], dtype=torch.float, device=self.device)
        self.randomize_grasp_pose = self.cfg["env"]["randomizeGraspPose"]
        self.randomize_grasp_pose_range = self.cfg["env"]["randomizeGraspPoseRange"]
        # initialize reaching plan
        self.reaching_plan_ee = torch.zeros(
            (self.num_envs, self.max_episode_length, 7),
            dtype=torch.float32, device=self.device
        )
        self.reaching_plan_timesteps = torch.zeros(
            self.num_envs, dtype=torch.long, device=self.device
        )

        if self.use_sequential_grasp:
            self.phase2_reaching_plan_ee = torch.zeros(
                (self.num_envs, self.max_episode_length, 7), dtype=torch.float32, device=self.device
            )
            self.phase2_reaching_plan_timesteps = torch.zeros(
                self.num_envs, dtype=torch.long, device=self.device
            )
            self.phase2_tracking_reference = deepcopy(self.tracking_reference_p2)
            # Default open position for MF/RF/LF (used to freeze in phase 1)
            self.open_hand_pos_p2 = self.robot_dof_default_pos[self.active_hand_dof_indices][self.phase2_hand_local_idx].clone()

    # Build stable_rotations and stable_zs tables (resting heights computed from
    # point clouds under each stable rotation).
    def load_stable_rotations(self, object_pcls):
        if (self.stableRotations == "training" and self.stableRotationsFile == "NONE"):
            json_path = "assets/stable_rotations/rotations_training.json"
        elif (self.stableRotations == "testing" and self.stableRotationsFile == "NONE"):
            json_path = "assets/stable_rotations/rotations_testing.json"
        elif (self.stableRotations == "default" and self.stableRotationsFile == "NONE"):
            json_path = "assets/stable_rotations/rotations_filtered.json"
        elif (self.stableRotations == "manual" and self.stableRotationsFile != "NONE"):
            json_path = self.stableRotationsFile
        elif (self.stableRotations == "random" and self.stableRotationsFile == "NONE"):
            self.stable_rotations = {}
        else:
            print("load_stable_rotations: invalid stableRotations config!")
            exit(0)

        if self.stableRotations == "random":
            print("generating random stable_rotations")
            for i, pointcloud in enumerate(object_pcls):
                full_path = self.object_fns[i]
                obj_name = os.path.splitext(os.path.basename(full_path))[0]
                # 10 random rotations per object, orthonormalized via SVD
                N = 10
                random_rotations = torch.randn((N, 3, 3), dtype=torch.float32, device=self.device)
                u, _, v = torch.svd(random_rotations)
                stable_rotations = torch.matmul(u, v.transpose(-2, -1))

                # flip last column where det < 0 to get proper rotations
                det = torch.det(stable_rotations)
                neg_det_mask = det < 0
                if neg_det_mask.any():
                    stable_rotations[neg_det_mask, :, -1] *= -1

                self.stable_rotations[obj_name] = stable_rotations
        else:
            print("stable rotations file: ", json_path)
            with open(json_path, 'r') as f:
                stable_rotations_dict = json.load(f)
            self.stable_rotations = {
                obj_name: torch.tensor(rot_list, dtype=torch.float32, device=self.device)
                for obj_name, rot_list in stable_rotations_dict.items()
            }

        self.stable_zs = {}
        for i, pointcloud in enumerate(object_pcls):
            full_path = self.object_fns[i]
            obj_name = os.path.splitext(os.path.basename(full_path))[0]
            self.object_name_list.append(obj_name)

            # stable_rotations[obj_name]: (N, 3, 3)
            rotations = self.stable_rotations[obj_name]
            N = rotations.shape[0]

            if isinstance(pointcloud, np.ndarray):
                pointcloud_tensor = torch.tensor(pointcloud, dtype=torch.float32, device=self.device)
            else:
                pointcloud_tensor = pointcloud.to(self.device).float()
            points_expanded = pointcloud_tensor.unsqueeze(0).expand(N, -1, -1)

            rotated_points = torch.matmul(
                rotations,
                points_expanded.transpose(-1, -2)
            ).transpose(-1, -2)

            # resting height per rotation = -(lowest z of the rotated point cloud)
            min_z_values = rotated_points[..., 2].min(dim=1)[0]
            self.stable_zs[obj_name] = -min_z_values

        self.object_name_list.sort()

    def _prepare_robot_asset(self, asset_root, asset_file):
        # load robot asset
        asset_options = gymapi.AssetOptions()
        asset_options.flip_visual_attachments = False
        asset_options.fix_base_link = True
        asset_options.disable_gravity = True
        asset_options.collapse_fixed_joints = False
        asset_options.thickness = 0.001
        asset_options.angular_damping = 0.01
        if self.cfg["env"]["useRobotVhacd"]:
            asset_options.vhacd_enabled = True
            asset_options.vhacd_params = gymapi.VhacdParams()
            asset_options.vhacd_params.resolution = 300000
        if self.physics_engine == gymapi.SIM_PHYSX:
            asset_options.use_physx_armature = True
        # drive_mode: 0: none, 1: position, 2: velocity, 3: force
        asset_options.default_dof_drive_mode = 0

        
        print("Loading robot asset: ", asset_root, asset_file)
        robot_asset = self.gym.load_asset(self.sim, asset_root, asset_file, asset_options)

        self.hand_rigid_body_names = self.gym.get_asset_rigid_body_names(robot_asset)

        # get asset info
        self.num_robot_bodies = self.gym.get_asset_rigid_body_count(robot_asset)
        self.num_robot_shapes = self.gym.get_asset_rigid_shape_count(robot_asset)
        self.num_robot_dofs = self.gym.get_asset_dof_count(robot_asset)
        print("num_robot_bodies: ", self.num_robot_bodies)
        print("num_robot_shapes: ", self.num_robot_shapes)
        print("num_robot_dofs: ", self.num_robot_dofs)

        self.palm = self.hand_specific_cfg["palm_link"] #"palm_lower"
        self.fingertips = self.hand_specific_cfg["fingertips_link"]
        self.num_fingers = len(self.fingertips)
        self.num_arm_dofs = self.hand_specific_cfg["num_arm_dofs"]
        self.robot_dof_names = []
        for i in range(self.num_robot_dofs):
            joint_name = self.gym.get_asset_dof_name(robot_asset, i)
            self.robot_dof_names.append(joint_name)
        
        self.palm_handle = self.gym.find_asset_rigid_body_index(robot_asset, self.palm)
        self.fingertip_handles = [
            self.gym.find_asset_rigid_body_index(robot_asset, fingertip)
            for fingertip in self.fingertips
        ]
        if -1 in self.fingertip_handles or self.palm_handle==-1:
            raise Exception("Fingertip names or palm name not found!")
        self.arm_dof_names = self.hand_specific_cfg["arm_dof_names"]
        self.arm_dof_indices = [
            self.gym.find_asset_dof_index(robot_asset, name)
            for name in self.arm_dof_names
        ]
        self.hand_dof_names = []
        for name in self.robot_dof_names:
            if name not in self.arm_dof_names:
                self.hand_dof_names.append(name)
        self.hand_dof_indices = [
            self.gym.find_asset_dof_index(robot_asset, name)
            for name in self.hand_dof_names
        ]
        self.robot_dof_indices = self.arm_dof_indices + self.hand_dof_indices
        self.robot_dof_indices = to_torch(
            self.robot_dof_indices, dtype=torch.long, device=self.device
        )
        self.hand_dof_start_idx = 7  # len(self.arm_dof_indices)

        # process tendon (mimic) joints
        if "passive_joints" in self.hand_specific_cfg:
            self.have_passive_joints = True
            self.passive_hand_dof_indices, self.mimic_parent_dof_indices, self.mimic_multipliers = [],[],[]
            for k, v in self.hand_specific_cfg["passive_joints"].items():
                self.passive_hand_dof_indices.append(self.gym.find_asset_dof_index(robot_asset, k))
                self.mimic_parent_dof_indices.append(self.gym.find_asset_dof_index(robot_asset, v["mimic"]))
                self.mimic_multipliers.append(v["multiplier"])
            print("Passive joints:", self.hand_specific_cfg["passive_joints"])
            self.active_hand_dof_indices = []
            for i in self.hand_dof_indices:
                if i not in self.passive_hand_dof_indices:
                    self.active_hand_dof_indices.append(i)
            self.mimic_multipliers = to_torch(self.mimic_multipliers, device=self.device)
        else:
            self.have_passive_joints = False
            self.active_hand_dof_indices = self.hand_dof_indices

        self.active_robot_dof_indices = self.arm_dof_indices + self.active_hand_dof_indices
        self.active_robot_dof_indices = to_torch(
            self.active_robot_dof_indices, dtype=torch.long, device=self.device
        )
        self.active_robot_dof_names = [self.robot_dof_names[i] for i in self.active_robot_dof_indices]
        print("Active dof names:", self.active_robot_dof_names)
        self.active_hand_dof_names = [self.robot_dof_names[i] for i in self.active_hand_dof_indices]
        print("Active hand dof names:", self.active_hand_dof_names)
        print("Hand dof names:", self.hand_dof_names)

        # count dofs
        assert self.arm_dof_indices == [i for i in range(self.num_arm_dofs)]
        assert self.num_arm_dofs == len(self.arm_dof_indices)
        self.num_hand_dofs = len(self.hand_dof_indices)
        self.num_active_hand_dofs = len(self.active_hand_dof_indices)
        self.num_passive_hand_dofs = len(self.passive_hand_dof_indices) if self.have_passive_joints else 0
        assert self.num_arm_dofs+self.num_hand_dofs==self.num_robot_dofs

        # get eef index
        robot_link_dict = self.gym.get_asset_rigid_body_dict(robot_asset)
        self.arm_eef_index = robot_link_dict[self.hand_specific_cfg["eef_link"]]

        # dof properties
        self.default_dof_pos = np.array(self.hand_specific_cfg["default_dof_pos"], dtype=np.float32)
        assert self.num_robot_dofs == len(self.default_dof_pos)
        robot_dof_props = self.gym.get_asset_dof_properties(robot_asset)
        self.robot_dof_lower_limits = []
        self.robot_dof_upper_limits = []
        self.robot_dof_default_pos = []
        self.robot_dof_default_vel = []

        for i in range(self.num_robot_dofs):
            self.robot_dof_lower_limits.append(robot_dof_props["lower"][i])
            self.robot_dof_upper_limits.append(robot_dof_props["upper"][i])
            self.robot_dof_default_pos.append(self.default_dof_pos[i])
            self.robot_dof_default_vel.append(0.0)
        
            # large kp, kd to simulate position control
            if i in self.arm_dof_indices:
                robot_dof_props["driveMode"][i] = 1
                robot_dof_props["stiffness"][i] = 16000 * self.cfg["env"]["pdParamScale"]
                robot_dof_props["damping"][i] = 600 * self.cfg["env"]["pdParamScale"]
                robot_dof_props["friction"][i] = 0.01
                robot_dof_props["armature"][i] = 0.001
            elif i in self.hand_dof_indices:
                robot_dof_props["driveMode"][i] = 1
                robot_dof_props["stiffness"][i] = 600 * self.cfg["env"]["pdParamScale"]
                robot_dof_props["damping"][i] = 20 * self.cfg["env"]["pdParamScale"]
                robot_dof_props["friction"][i] = 0.01
                robot_dof_props["armature"][i] = 0.001

        self.robot_dof_lower_limits = to_torch(self.robot_dof_lower_limits, device=self.device)
        self.robot_dof_upper_limits = to_torch(self.robot_dof_upper_limits, device=self.device)
        self.robot_dof_default_pos = to_torch(self.robot_dof_default_pos, device=self.device)
        self.active_robot_dof_default_pos = self.robot_dof_default_pos[:self.num_arm_dofs + self.num_active_hand_dofs]
        self.robot_dof_default_vel = to_torch(self.robot_dof_default_vel, device=self.device)

        robot_start_pose = gymapi.Transform()
        robot_start_pose.p = gymapi.Vec3(0, 0, 0)
        robot_start_pose.r = gymapi.Quat.from_euler_zyx(0, 0, 0)
        return robot_asset, robot_dof_props, robot_start_pose

    def _prepare_object_asset(self, asset_root, asset_file):
        # load object asset
        asset_options = gymapi.AssetOptions()
        asset_options.flip_visual_attachments = False
        asset_options.fix_base_link = False
        asset_options.disable_gravity = False
        asset_options.collapse_fixed_joints = True
        asset_options.thickness = 0.001
        asset_options.angular_damping = 0.01
        
        if self.cfg["env"]["useObjectVhacd"]:
            asset_options.vhacd_enabled = True
            asset_options.vhacd_params = gymapi.VhacdParams()
            asset_options.vhacd_params.resolution = 300000

        if self.physics_engine == gymapi.SIM_PHYSX:
            asset_options.use_physx_armature = True

        # drive_mode: 0: none, 1: position, 2: velocity, 3: force
        asset_options.default_dof_drive_mode = 0

        object_asset = self.gym.load_asset(
            self.sim, asset_root, asset_file, asset_options
        )

        # get object asset info
        self.num_object_bodies = max(self.num_object_bodies, self.gym.get_asset_rigid_body_count(object_asset))
        self.num_object_shapes = max(self.num_object_shapes, self.gym.get_asset_rigid_shape_count(object_asset))
        self.num_object_dofs = self.gym.get_asset_dof_count(object_asset)

        object_dof_props = self.gym.get_asset_dof_properties(object_asset)
        self.object_dof_lower_limits = []
        self.object_dof_upper_limits = []
        for i in range(self.num_object_dofs):
            self.object_dof_lower_limits.append(object_dof_props["lower"][i])
            self.object_dof_upper_limits.append(object_dof_props["upper"][i])

        self.object_dof_lower_limits = to_torch(
            self.object_dof_lower_limits, device=self.device
        )
        self.object_dof_upper_limits = to_torch(
            self.object_dof_upper_limits, device=self.device
        )
        
        self.object_init_states = to_torch([0.,0.,0.1, 0.,0.,0.,1., 0.,0.,0.,0.,0.,0.], dtype=torch.float, device=self.device).repeat(self.num_envs, self.num_objects_per_env, 1)

        return object_asset, object_dof_props
    
    def _prepare_table_asset(self):
        self.table_thickness = 0.3
        self.table_heights = to_torch(self.cfg["env"]["tableHeightRange"][0], dtype=torch.float, device=self.device).repeat(self.num_envs)
        asset_options = gymapi.AssetOptions()
        asset_options.fix_base_link = True
        
        if self.render_cfg['appearance_realistic']:
            mat_thickness = 0.003
            mat_dims = gymapi.Vec3(0.6, 0.8, mat_thickness)
            if getattr(self, "record_scene_video", False):
                # For recording: the mat acts as the only visible tabletop; resize it
                # (thickness and table height unchanged)
                mat_dims = gymapi.Vec3(
                    self.record_scene_table_size[0], self.record_scene_table_size[1], mat_thickness
                )
            table_dims = gymapi.Vec3(0.9, 0.8, self.table_thickness)
            table_start_pose = gymapi.Transform()
            table_start_pose.p = gymapi.Vec3(0.51, -0.075, self.table_heights[0] - mat_thickness - self.table_thickness/2)
            table_start_poses = [table_start_pose] * self.num_envs
            table_asset = self.gym.create_box(
                self.sim, table_dims.x, table_dims.y, table_dims.z, asset_options
            )

            mat_start_pose = gymapi.Transform()
            mat_start_pose.p = gymapi.Vec3(0.51, -0.075, self.table_heights[0] - mat_thickness/2)
            mat_asset = self.gym.create_box(
                self.sim, mat_dims.x, mat_dims.y, mat_dims.z, asset_options
            )

            wall_dims = gymapi.Vec3(0.1, 2, 1.5)
            wall_start_pose = gymapi.Transform()
            wall_start_pose.p = gymapi.Vec3(-0.5, -0.075, 0.75)
            if getattr(self, "record_scene_video", False):
                # For recording: move the wall underground so it is invisible
                # (actor and wall_indices are kept, other logic unaffected)
                wall_start_pose.p = gymapi.Vec3(-0.5, -0.075, -100.0)
            wall_asset = self.gym.create_box(
                self.sim, wall_dims.x, wall_dims.y, wall_dims.z, asset_options
            )

            wooden_table_dims = gymapi.Vec3(0.9, 1.5, 0.004)
            wooden_table_start_pose = gymapi.Transform()
            wooden_table_start_pose.p = gymapi.Vec3(0.51, -0.075, 0.002)
            if getattr(self, "record_scene_video", False):
                # For recording: hide the wooden board underground, keep only the mat
                wooden_table_start_pose.p = gymapi.Vec3(0.51, -0.075, -100.0)
            wooden_table_asset = self.gym.create_box(
                self.sim, wooden_table_dims.x, wooden_table_dims.y, wooden_table_dims.z, asset_options
            )

            return table_asset, table_start_poses, mat_asset, mat_start_pose, wall_asset, wall_start_pose, \
                wooden_table_asset, wooden_table_start_pose

        else:
            table_dims = gymapi.Vec3(1, 1, self.table_thickness)
            table_start_pose = gymapi.Transform()
            table_start_pose.p = gymapi.Vec3(0.6, 0, self.table_heights[0] - self.table_thickness/2)
            table_start_poses = [table_start_pose] * self.num_envs
            table_asset = self.gym.create_box(
                self.sim, table_dims.x, table_dims.y, table_dims.z, asset_options
            )
            return table_asset, table_start_poses, None, None, None, None, None, None

    def reset_idx(self, env_ids, object_init_pose=None, **kwargs):
        ## randomization can happen only at reset time, since it can reset actor positions on GPU
        if self.randomize:
            self.apply_randomizations(self.randomization_params)

        ## reset table heights
        if not self.render_cfg["appearance_realistic"]:
            self.table_heights[env_ids] = torch_rand_float(
                self.table_height_range[0], self.table_height_range[1], (len(env_ids),1), device=self.device
            ).view(-1)
            self.root_state_tensor[self.table_indices[env_ids], 2] = self.table_heights[env_ids] - self.table_thickness/2

        ## reset objects: sample a stable rotation and resting height per object
        # proposal_rot_idx: which stable rotation is picked per (env, object)
        proposal_rot_idx = torch.zeros(len(env_ids), self.num_objects_per_env, 1, dtype=torch.long, device=self.device)
        # proposal_rot: the picked 3x3 rotation per (env, object)
        proposal_rot = torch.zeros(len(env_ids), self.num_objects_per_env, 3, 3, dtype=torch.float32, device=self.device)
        # stable_zs: resting height per (env, object)
        stable_zs = torch.zeros(len(env_ids), self.num_objects_per_env, 1, dtype=torch.float32, device=self.device)

        for env_idx in range( len(env_ids)):
            for obj_idx in range( self.num_objects_per_env):
                obj_name = self.all_obj_nameidx_table[env_idx][obj_idx]
                n_rots = len(self.stable_rotations[obj_name])
                proposal_rot_idx = torch.randint(0, n_rots, (1,), device=self.device)
                proposal_rot[env_idx][obj_idx] = ( self.stable_rotations[obj_name] )[ proposal_rot_idx ]
                stable_zs[env_idx][obj_idx] = ( self.stable_zs[obj_name] )[ proposal_rot_idx ]

        # sample per-object xy offsets
        # num_objects_per_env <= 2: object_reset_max_range = 0.075
        # num_objects_per_env >= 3: object_reset_max_range = 0.15
        proposals_xyz = torch.rand([len(env_ids), self.num_objects_per_env, 3], device=self.device) * self.object_reset_max_range -  (self.object_reset_max_range / 2)

        # seqGraspMinSeparation > 0: enforce XY distance >= min_sep between the two
        # objects (independent of useSequentialGrasp)
        if self.seq_grasp_min_separation > 0.0 and self.num_objects_per_env == 2:
            min_sep = self.seq_grasp_min_separation
            p0 = proposals_xyz[:, 0, :2]  # (N, 2)
            p1 = proposals_xyz[:, 1, :2]  # (N, 2)
            diff = p1 - p0                 # (N, 2)
            dist = diff.norm(dim=-1, keepdim=True).clamp(min=1e-6)  # (N, 1)
            too_close = (dist < min_sep).squeeze(-1)  # (N,)
            if too_close.any():
                direction = diff / dist  # unit vector (N, 2)
                # push both objects apart symmetrically by (min_sep - dist) / 2 each
                push = (min_sep - dist).clamp(min=0.0) / 2.0  # (N, 1)
                proposals_xyz[:, 0, :2] -= push * direction
                proposals_xyz[:, 1, :2] += push * direction

        # final z = stable_z + table height
        proposals_xyz[..., 2] = self.table_heights[env_ids].unsqueeze(1) + stable_zs.squeeze(-1)

        # random rotation about z, as quaternion (len(env_ids), num_objects_per_env, 4)
        random_z_rot = torch.rand([len(env_ids), self.num_objects_per_env], device=self.device) * 2 * torch.pi

        # cluster_offset: random xy offset of the whole object cluster per env
        cluster_offset = torch.rand([len(env_ids), 2], device=self.device) * self.object_cluster_max_range - ( self.object_cluster_max_range / 2)

        half = random_z_rot * 0.5

        z_quat = torch.zeros(len(env_ids), self.num_objects_per_env, 4, device=self.device)
        z_quat[..., 2] = torch.sin(half)
        z_quat[..., 3] = torch.cos(half)

        # proposal_rot: [len(env_ids), num_objects_per_env, 3, 3]
        quat_stable = matrix_to_quaternion(proposal_rot)

        # combine random z rotation with the stable rotation
        quat = quat_mul(z_quat, quat_stable)

        # add table offset
        table_xyz = self.root_state_tensor[self.table_indices[env_ids], 0:3]
        table_xyz_expanded = table_xyz.unsqueeze(1)  # [len(env_ids), 1, 3]

        for obj_idx in range(self.num_objects_per_env):
            obj_indices = self.all_object_indices[env_ids, obj_idx]  # [len(env_ids)]

            self.root_state_tensor[obj_indices, 0:3] = proposals_xyz[:, obj_idx, :] + table_xyz_expanded[:, 0, :]

            self.root_state_tensor[obj_indices, 0] += cluster_offset[:, 0]
            self.root_state_tensor[obj_indices, 1] += cluster_offset[:, 1]

            self.root_state_tensor[obj_indices, 3:7] = quat[:, obj_idx, :]

            self.root_state_tensor[obj_indices, 7:] = 0

        oo_penalty = torch.zeros(len(env_ids), 1, dtype=torch.float32, device=self.device)
        oo_penalty = self.oo_penalty()

        oo_penalty = torch.zeros(len(env_ids), 1, dtype=torch.float32, device=self.device)
        oo_penalty = self.oo_penalty()

        # resample object placements until no object-object penetration
        OO_THRESH = 0.001
        MAX_RESAMPLE_ITERS = 100

        bad_mask = oo_penalty > OO_THRESH

        env_ids = env_ids.to(self.device)
        env_ids_copy = env_ids.clone()
        # env_ids_cur: envs whose placement is still in penetration
        env_ids_cur = env_ids_copy[bad_mask]
        num = len(env_ids_cur)

        for it in range(MAX_RESAMPLE_ITERS):

            if num == 0:
                break

            # resample the cluster offset only for the offending envs, [num, 2]
            cluster_offset = torch.rand([num, 2], device=self.device) * self.object_cluster_max_range - ( self.object_cluster_max_range / 2)

            for obj_id in range(self.num_objects_per_env):

                # rotation index & stable z per offending env
                proposals_rot = []
                stable_zs = []

                for env_id in env_ids_cur.tolist():
                    obj_name = self.all_obj_nameidx_table[env_id][obj_id]

                    n_rots = len(self.stable_rotations[obj_name])
                    idx = torch.randint(0, n_rots, (1,), device=self.device)

                    proposals_rot.append(self.stable_rotations[obj_name][idx])
                    stable_zs.append(self.stable_zs[obj_name][idx])

                proposals_rot = torch.stack(proposals_rot, dim=0)      # [num,3,3]
                stable_zs = torch.stack(stable_zs, dim=0).squeeze(-1)  # [num]

                # xyz
                proposals_xyz = torch.rand([num, 3], device=self.device) * self.object_reset_max_range - (self.object_reset_max_range / 2)

                proposals_xyz[:, 2] = self.table_heights[env_ids_cur] + stable_zs

                # random z rotation
                random_z = torch.rand(num, device=self.device) * 2 * torch.pi
                half = 0.5 * random_z

                z_quat = torch.zeros(num, 4, device=self.device)
                z_quat[:, 2] = torch.sin(half)
                z_quat[:, 3] = torch.cos(half)

                quat_stable = matrix_to_quaternion(proposals_rot)
                quat_stable = quat_stable.view(-1, 4)
                z_quat = z_quat.view(-1, 4)
                quat = quat_mul(z_quat, quat_stable)

                # write back
                table_xyz = self.root_state_tensor[
                    self.table_indices[env_ids_cur], 0:3
                ]

                obj_indices = self.all_object_indices[env_ids_cur, obj_id]

                self.root_state_tensor[obj_indices, 0:3] = proposals_xyz + table_xyz

                self.root_state_tensor[obj_indices, 0] += cluster_offset[:, 0]
                self.root_state_tensor[obj_indices, 0] += cluster_offset[:, 1]

                self.root_state_tensor[obj_indices, 3:7] = quat
                self.root_state_tensor[obj_indices, 7:] = 0


            # recompute oo_penalty over all envs
            oo_penalty = self.oo_penalty()            # [num_envs]
            bad_mask = oo_penalty > OO_THRESH         # [num_envs]

            env_ids_cur = env_ids_copy[bad_mask]
            num = env_ids_cur.numel()

        if it == MAX_RESAMPLE_ITERS:
            print(f"reached max resample iterations, envs still in penetration: {num}")

        object_init_indices = self.all_object_indices[env_ids].view(-1)
        table_object_indices = torch.cat(
            [
                self.table_indices[env_ids],
                object_init_indices
            ],
            dim=0
        ).to(torch.int32)

        self.gym.set_actor_root_state_tensor_indexed(
            self.sim,
            gymtorch.unwrap_tensor(self.root_state_tensor),
            gymtorch.unwrap_tensor(table_object_indices),
            len(table_object_indices),
        )

        ## reset robot
        delta_max = self.robot_dof_upper_limits - self.robot_dof_default_pos
        delta_min = self.robot_dof_lower_limits - self.robot_dof_default_pos
        rand_delta = delta_min + (delta_max - delta_min) * 0.5 * (
            torch_rand_float(-1.0,1.0,(len(env_ids),self.num_robot_dofs),device=self.device) + 1.0
        )
        pos = self.robot_dof_default_pos + self.reset_dof_pos_noise * rand_delta

        if self.reset_hand_dof_pos_full_range:
            pos[:, self.hand_dof_start_idx:] = self.robot_dof_default_pos[self.hand_dof_start_idx:] + \
                rand_delta[:, self.hand_dof_start_idx:]
        self.robot_dof_pos[env_ids, :] = pos
        self.robot_dof_vel[env_ids, :] = self.robot_dof_default_vel
        self.prev_targets[env_ids, : self.num_robot_dofs] = pos.clone()
        self.cur_targets[env_ids, : self.num_robot_dofs] = pos.clone()

        robot_indices = self.robot_indices[env_ids].to(torch.int32)
        self.gym.set_dof_position_target_tensor_indexed(
            self.sim,
            gymtorch.unwrap_tensor(self.prev_targets),
            gymtorch.unwrap_tensor(robot_indices),
            len(env_ids),
        )
        self.gym.set_dof_state_tensor_indexed(
            self.sim,
            gymtorch.unwrap_tensor(self.robot_dof_state),
            gymtorch.unwrap_tensor(robot_indices),
            len(env_ids),
        )

        if self.random_episode_length:
            self.progress_buf[env_ids] = torch.randint(0, 10, (len(env_ids),), device=self.device)
        else:
            self.progress_buf[env_ids] = 0
        self.reset_buf[env_ids] = 0
        self.successes[env_ids] = 0
        self.has_hit_table[env_ids] = 0

        self.actions = torch.zeros((self.num_envs, self.num_actions), dtype=torch.float, device=self.device)
        if not self.random_episode_length:
            ## let object fall for 2 seconds
            ts = int(2/self.dt)
            for t in range(ts):
                self.gym.simulate(self.sim)
                if self.device == 'cpu':
                    self.gym.fetch_results(self.sim, True)

        self.gym.refresh_dof_state_tensor(self.sim)
        self.gym.refresh_actor_root_state_tensor(self.sim)
        self.gym.refresh_rigid_body_state_tensor(self.sim)
        self.gym.refresh_jacobian_tensors(self.sim)

        flat_indices = self.all_object_indices[env_ids].view(-1)
        self.object_init_states[env_ids] = self.root_state_tensor[flat_indices].clone().view(len(env_ids), self.num_objects_per_env, 13)

        # compute anchor for object-centric frame modes (must be before compute_observations)
        if self.use_object_frame:
            if self.grasp_frame == "obj0":
                # DemoGrasp style: anchor on the first object (natural for single-object methods)
                self.obj_centroid = self.object_init_states[:, 0, 0:3].clone()  # [N, 3]
            else:
                self.obj_centroid = self.object_init_states[:, :, 0:3].mean(dim=1)  # [N, 3]

        if self.use_sequential_grasp:
            self.grasp_phase[env_ids] = 0
            if hasattr(self, "_p1_dwell_counter"):
                self._p1_dwell_counter[env_ids] = 0
            if getattr(self, "phase1_lift_height_range", None) is not None:
                _lo, _hi = self.phase1_lift_height_range
                self.phase1_lift_height_buf[env_ids] = (
                    torch.rand(len(env_ids), device=self.device) * (float(_hi) - float(_lo)) + float(_lo))
            self.phase2_start_t[env_ids] = self.max_episode_length + 1

        self.compute_observations()
        self.obs_dict["obs"] = self.obs_buf.to(self.rl_device)
        self.obs_dict["obs"] = torch.clamp(self.obs_buf, -self.clip_obs, self.clip_obs).to(self.rl_device)

        flat_indices = self.all_object_indices[env_ids].view(-1)
        self.object_init_states[env_ids] = self.root_state_tensor[flat_indices].clone().view(len(env_ids), self.num_objects_per_env, 13)

        self.cur_ee_targets = self.rigid_body_states.view(-1, 13)[self.eef_idx, 0:7].clone()

        self.generate_reaching_plan_idx(env_ids)
        if self.obs_type == "eefpose+objinitpose+pcfeat":
            self.obs_objinitpose = self.obs_dict["obs"][:, 7:14]
            self.obs_eefpose = self.obs_dict["obs"][:, 0:7]

        return self.obs_dict

    def oo_penalty(self):
        num_envs = self.num_envs
        K = self.num_objects_per_env
        P = self.points_per_object
        device = self.device

        # world-frame point clouds of all objects, [N, K*P, 3]
        pcl_all = self.transform_obj_pcl_2_world()

        # reshape to [N, K, P, 3]
        pcl = pcl_all.view(num_envs, K, P, 3)

        penalty = torch.zeros(num_envs, device=device)

        # accumulate penetration over all object pairs (i, j)
        for i in range(K):
            pcl_i = pcl[:, i]  # [N,P,3]

            aabb_i_min = pcl_i.min(dim=1).values
            aabb_i_max = pcl_i.max(dim=1).values

            for j in range(K):
                if i == j:
                    continue

                pcl_j = pcl[:, j]  # [N,P,3]

                d1 = pcl_j - aabb_i_min.unsqueeze(1)
                d2 = aabb_i_max.unsqueeze(1) - pcl_j

                inside = torch.minimum(d1, d2)
                pen_ji = torch.relu(inside.min(dim=-1).values)  # [N,P]

                penalty += pen_ji.mean(dim=1)

        return penalty


    # at the beginning of each episode, interpolate between initial ee pose and the first tracking target
    def generate_reaching_plan_idx(self, env_ids, actions=None):
        # Split actions for sequential grasp (phase1 + phase2 plans).
        # numActions == act_dim_single + 6  (exp3): Phase2 wrist controlled by extra 6D
        act_dim_single = 6 + self.num_active_hand_dofs  # e.g. 24 for shadow
        actions_p2 = None          # legacy [B, >0] tensor passed to _setup_sequential_phase2_plan
        actions_p2_wrist6 = None   # [B, 6] exp3: Phase2 wrist perturbation (xyz[0:3] + euler[3:6])
        actions_for_p2hand = None  # [B, act_dim_single] exp3: src for Phase2 hand DOFs
        _phase1_hand_only_mode = False  # exp2: policy only outputs phase1 finger dims

        if self.use_sequential_grasp and actions is not None:
            num_actions = self.cfg["env"]["numActions"]
            phase1_hand_dim = 6 + len(self.phase1_hand_local_idx)
            if num_actions == act_dim_single + 6:
                # Exp3: first act_dim_single dims → Phase1, next 6 → Phase2 wrist perturbation
                actions_p2_wrist6 = actions[:, act_dim_single:act_dim_single + 6]
                actions_for_p2hand = actions[:, :act_dim_single]
                actions = actions[:, :act_dim_single]
            elif num_actions > act_dim_single:
                # Legacy (original 25D degenerate) or any other surplus: peel off p2 suffix
                actions_p2 = actions[:, act_dim_single:]
                actions = actions[:, :act_dim_single]
            elif num_actions == phase1_hand_dim:
                # Legacy: policy only encodes 6D wrist + Phase1 hand DOFs (TH+FF)
                _phase1_hand_only_mode = True

        def get_random_value(interval:slice):
            if actions is not None:
                assert actions.shape[-1] >= interval.stop, f"action shape: {actions.shape}, interval: {interval}"
                return actions[env_ids, interval].to(self.device)
            else:
                return torch_rand_float(-1, 1, (self.num_envs, interval.stop-interval.start), device=self.device)
            
        if not self.randomize_tracking_reference:
            self.current_tracking_reference = self.tracking_reference
        else:
            self.current_tracking_reference = deepcopy(self.tracking_reference)
            # Randomize the wrist reference trajectory in the init-object frame by
            # left-multiplying a random transformation.
            rand_N_3 = get_random_value(slice(3,6))
            rand_quat = quat_from_euler_xyz(
                rand_N_3[:, 0] * self.randomize_tracking_reference_range[3],
                rand_N_3[:, 1] * self.randomize_tracking_reference_range[4],
                rand_N_3[:, 2] * self.randomize_tracking_reference_range[5]
            ).unsqueeze(1).expand(-1, self.T_ref, -1)
            self.current_tracking_reference["wrist_quat"] = quat_mul(rand_quat, self.current_tracking_reference["wrist_quat"])
            self.current_tracking_reference["wrist_initobj_pos"] = quat_apply(rand_quat, self.current_tracking_reference["wrist_initobj_pos"])            
            # sample xyz offset
            rand_N_3 = get_random_value(slice(0,3))
            self.current_tracking_reference["wrist_initobj_pos"] += \
                (rand_N_3 * self.randomize_tracking_reference_range[0:3]).unsqueeze(1).expand(-1, self.T_ref, -1)
            # keep the lifting motion same to the demo
            self.current_tracking_reference["wrist_initobj_pos"][:, self.T_ref_start_lifting:, 0:3] = \
                self.tracking_reference["wrist_initobj_pos"][:, self.T_ref_start_lifting:, 0:3] \
                - self.tracking_reference["wrist_initobj_pos"][:, self.T_ref_start_lifting-1:self.T_ref_start_lifting, 0:3] \
                + self.current_tracking_reference["wrist_initobj_pos"][:, self.T_ref_start_lifting-1: self.T_ref_start_lifting, 0:3]
            # modify grasping pose
            if self.randomize_grasp_pose:
                if _phase1_hand_only_mode:
                    # Legacy: policy controls only Phase1 fingers (TH+FF); MF/RF/LF stay at demo
                    p1_local = torch.tensor(self.phase1_hand_local_idx, device=self.device, dtype=torch.long)
                    rand_N_p1 = get_random_value(slice(6, 6 + len(self.phase1_hand_local_idx)))
                    rand_grasp_pose = self.current_tracking_reference["hand_qpos"][:, self.T_ref_start_lifting - 1].clone()
                    rand_grasp_pose[:, p1_local] = (rand_grasp_pose[:, p1_local] +
                                                    rand_N_p1 * self.randomize_grasp_pose_range)
                else:
                    rand_N_hand = get_random_value(slice(6, 6 + self.num_active_hand_dofs))
                    rand_grasp_pose = (self.current_tracking_reference["hand_qpos"][:, self.T_ref_start_lifting - 1] +
                                       rand_N_hand * self.randomize_grasp_pose_range)
                rand_grasp_pose = torch.clamp(
                    rand_grasp_pose,
                    self.robot_dof_lower_limits[self.active_hand_dof_indices],
                    self.robot_dof_upper_limits[self.active_hand_dof_indices]
                ) # (num_envs, dim)
                hand_ref_seq = self.current_tracking_reference["hand_qpos"] # (num_envs, T_ref, dim)
                hand_ref_seq_t0 = hand_ref_seq[:, 0].unsqueeze(1).repeat(1, self.T_ref_start_lifting-1, 1)
                fraction = (rand_grasp_pose - hand_ref_seq[:, 0]) /\
                    (hand_ref_seq[:, self.T_ref_start_lifting-1] - hand_ref_seq[:, 0] + 1e-6) # (num_envs, dim): (q_grasp' - q0) / (q_grasp - q0)
                self.current_tracking_reference["hand_qpos"][:, 0:self.T_ref_start_lifting-1] = \
                    hand_ref_seq_t0 + \
                    (hand_ref_seq[:, 0:self.T_ref_start_lifting-1] - hand_ref_seq_t0) * \
                    fraction.unsqueeze(1).repeat(1, self.T_ref_start_lifting-1, 1) # pregrasp interpolation: q'(t) = q0 + (q(t)-q0)*fraction 
                self.current_tracking_reference["hand_qpos"][:, self.T_ref_start_lifting-1:] = \
                    rand_grasp_pose.unsqueeze(1).repeat(1, self.T_ref - self.T_ref_start_lifting + 1, 1) # grasp and lift: keep the grasp pose
                self.current_tracking_reference["hand_qpos"] = torch.clamp(
                    self.current_tracking_reference["hand_qpos"],
                    self.robot_dof_lower_limits[self.active_hand_dof_indices],
                    self.robot_dof_upper_limits[self.active_hand_dof_indices]
                )

        wrist_pose = self.rigid_body_states.view(-1, 13)[self.eef_idx[env_ids], 0:7] # [B, 7]
        if self.use_object_frame:
            anchor_pos = self.obj_centroid[env_ids]
        else:
            anchor_pos = self.object_init_states[env_ids, 0, 0:3]
        wrist_pose_target = torch.cat([
            self.current_tracking_reference["wrist_initobj_pos"][env_ids, 0] + anchor_pos,
            self.current_tracking_reference["wrist_quat"][env_ids, 0]
        ], dim=-1) # [B, 7]

        reaching_plan_ee, reaching_plan_timesteps = batch_linear_interpolate_poses(
            wrist_pose, wrist_pose_target, 
            max_trans_step=0.04 * self.cfg["env"]["interpolationStepScale"], 
            max_rot_step=0.1 * self.cfg["env"]["interpolationStepScale"]
        ) # [B, T, 7]
        reaching_plan_ee = reaching_plan_ee[:, 1:min(self.max_episode_length, reaching_plan_ee.shape[1])] # drop first pose, cap to episode length
        reaching_plan_timesteps -= 1
        self.reaching_plan_ee[env_ids, :reaching_plan_ee.shape[1]] = reaching_plan_ee
        self.reaching_plan_timesteps[env_ids] = reaching_plan_timesteps

        if self.use_sequential_grasp:
            self._setup_sequential_phase2_plan(env_ids, actions_p2,
                                               actions_p2_wrist6=actions_p2_wrist6,
                                               actions_for_p2hand=actions_for_p2hand)

    def _setup_sequential_phase2_plan(self, env_ids, actions_p2=None,
                                      actions_p2_wrist6=None, actions_for_p2hand=None):
        """Build Phase 2 (MF/RF/LF → obj1) reference plan; mirrors generate_reaching_plan_idx logic.

        actions_p2:       [B, >0] legacy (original 25D surplus), or None for random.
        actions_p2_wrist6:[B, 6] exp3: Phase2 wrist perturbation [xyz(0:3), euler(3:6)].
        actions_for_p2hand:[B, act_dim_single] exp3: Phase1 action vector; Phase2 hand DOFs
                            (MF+RF+LF) are taken from positions 6+phase2_hand_local_idx.
        """
        def get_rv(interval: slice):
            if actions_p2_wrist6 is not None:
                # Exp3: 6D wrist action vector [xyz(0:3), euler(3:6)] used for wrist perturbation
                return actions_p2_wrist6[env_ids, interval].to(self.device)
            elif actions_p2 is not None:
                return actions_p2[env_ids, interval].to(self.device)
            return torch_rand_float(-1, 1, (self.num_envs, interval.stop - interval.start), device=self.device)

        self.phase2_tracking_reference = deepcopy(self.tracking_reference_p2)

        if self.randomize_tracking_reference:
            rand_N_3 = get_rv(slice(3, 6))
            rand_quat = quat_from_euler_xyz(
                rand_N_3[:, 0] * self.randomize_tracking_reference_range[3],
                rand_N_3[:, 1] * self.randomize_tracking_reference_range[4],
                rand_N_3[:, 2] * self.randomize_tracking_reference_range[5],
            ).unsqueeze(1).expand(-1, self.T_ref, -1)
            self.phase2_tracking_reference["wrist_quat"] = quat_mul(rand_quat, self.phase2_tracking_reference["wrist_quat"])
            self.phase2_tracking_reference["wrist_initobj_pos"] = quat_apply(rand_quat, self.phase2_tracking_reference["wrist_initobj_pos"])
            rand_N_3 = get_rv(slice(0, 3))
            self.phase2_tracking_reference["wrist_initobj_pos"] += (
                rand_N_3 * self.randomize_tracking_reference_range[0:3]
            ).unsqueeze(1).expand(-1, self.T_ref, -1)
            self.phase2_tracking_reference["wrist_initobj_pos"][:, self.T_ref_start_lifting:, 0:3] = (
                self.tracking_reference_p2["wrist_initobj_pos"][:, self.T_ref_start_lifting:, 0:3]
                - self.tracking_reference_p2["wrist_initobj_pos"][:, self.T_ref_start_lifting - 1:self.T_ref_start_lifting, 0:3]
                + self.phase2_tracking_reference["wrist_initobj_pos"][:, self.T_ref_start_lifting - 1:self.T_ref_start_lifting, 0:3]
            )
            if self.randomize_grasp_pose:
                if actions_for_p2hand is not None:
                    # Exp3: MF/RF/LF DOFs taken from Phase1 action vector at positions 6+phase2_hand_local_idx
                    p2_local = torch.tensor(self.phase2_hand_local_idx, device=self.device, dtype=torch.long)
                    hand_src_idx = [6 + i for i in self.phase2_hand_local_idx]
                    rand_N_p2 = actions_for_p2hand[env_ids][:, hand_src_idx].to(self.device)
                    rand_grasp_pose = self.phase2_tracking_reference["hand_qpos"][:, self.T_ref_start_lifting - 1].clone()
                    rand_grasp_pose[:, p2_local] = (rand_grasp_pose[:, p2_local] +
                                                    rand_N_p2 * self.randomize_grasp_pose_range)
                else:
                    rand_N_hand = get_rv(slice(6, 6 + self.num_active_hand_dofs))
                    rand_grasp_pose = (self.phase2_tracking_reference["hand_qpos"][:, self.T_ref_start_lifting - 1] +
                                       rand_N_hand * self.randomize_grasp_pose_range)
                rand_grasp_pose = torch.clamp(
                    rand_grasp_pose,
                    self.robot_dof_lower_limits[self.active_hand_dof_indices],
                    self.robot_dof_upper_limits[self.active_hand_dof_indices],
                )
                hand_ref = self.phase2_tracking_reference["hand_qpos"]
                hand_ref_t0 = hand_ref[:, 0].unsqueeze(1).repeat(1, self.T_ref_start_lifting - 1, 1)
                fraction = (rand_grasp_pose - hand_ref[:, 0]) / (
                    hand_ref[:, self.T_ref_start_lifting - 1] - hand_ref[:, 0] + 1e-6
                )
                self.phase2_tracking_reference["hand_qpos"][:, 0:self.T_ref_start_lifting - 1] = (
                    hand_ref_t0 + (hand_ref[:, 0:self.T_ref_start_lifting - 1] - hand_ref_t0)
                    * fraction.unsqueeze(1).repeat(1, self.T_ref_start_lifting - 1, 1)
                )
                self.phase2_tracking_reference["hand_qpos"][:, self.T_ref_start_lifting - 1:] = (
                    rand_grasp_pose.unsqueeze(1).repeat(1, self.T_ref - self.T_ref_start_lifting + 1, 1)
                )
                self.phase2_tracking_reference["hand_qpos"] = torch.clamp(
                    self.phase2_tracking_reference["hand_qpos"],
                    self.robot_dof_lower_limits[self.active_hand_dof_indices],
                    self.robot_dof_upper_limits[self.active_hand_dof_indices],
                )

        wrist_pose = self.rigid_body_states.view(-1, 13)[self.eef_idx[env_ids], 0:7]
        target_obj1_pos = self.object_init_states[env_ids, 1, 0:3]
        wrist_pose_target = torch.cat([
            self.phase2_tracking_reference["wrist_initobj_pos"][env_ids, 0] + target_obj1_pos,
            self.phase2_tracking_reference["wrist_quat"][env_ids, 0],
        ], dim=-1)
        reaching_plan_ee, reaching_plan_timesteps = batch_linear_interpolate_poses(
            wrist_pose, wrist_pose_target,
            max_trans_step=0.04 * self.cfg["env"]["interpolationStepScale"],
            max_rot_step=0.1 * self.cfg["env"]["interpolationStepScale"],
        )
        reaching_plan_ee = reaching_plan_ee[:, 1:min(self.max_episode_length, reaching_plan_ee.shape[1])]
        reaching_plan_timesteps -= 1
        self.phase2_reaching_plan_ee[env_ids, :reaching_plan_ee.shape[1]] = reaching_plan_ee
        self.phase2_reaching_plan_timesteps[env_ids] = reaching_plan_timesteps

    # planning-based: compute reference action for reaching + tracking
    def _rebuild_phase2_reaching(self, env_ids):
        """Rebuild the phase-2 reaching interpolation from the current wrist pose at the
        phase switch (the plan generated at reset is stale by then). Supports a separate
        phase2InterpScale speed limit and phase2HoldSteps startup pause."""
        if len(env_ids) == 0:
            return
        scale = float(self.cfg["env"].get("phase2InterpScale",
                                          self.cfg["env"]["interpolationStepScale"]))
        hold = int(self.cfg["env"].get("phase2HoldSteps", 0))
        wrist_pose = self.rigid_body_states.view(-1, 13)[self.eef_idx[env_ids], 0:7]
        target_obj1_pos = self.object_init_states[env_ids, 1, 0:3]
        wrist_pose_target = torch.cat([
            self.phase2_tracking_reference["wrist_initobj_pos"][env_ids, 0] + target_obj1_pos,
            self.phase2_tracking_reference["wrist_quat"][env_ids, 0],
        ], dim=-1)
        # Start perturbation: first move smoothly to a randomly offset intermediate pose
        # (K-step linear interpolation), then head to the second object.
        pert = self.cfg["env"].get("phase2StartPerturbXYZ", None)
        n_pert = int(self.cfg["env"].get("phase2PerturbSteps", 4))
        seg1 = None
        start_pose = wrist_pose
        if pert is not None and n_pert > 0 and float(max(pert)) > 0:
            _p = torch.tensor([float(v) for v in pert], device=self.device)
            dp = (torch.rand((len(env_ids), 3), device=self.device) * 2.0 - 1.0) * _p
            a = torch.linspace(1.0 / n_pert, 1.0, n_pert, device=self.device)
            seg1 = torch.cat([
                wrist_pose[:, None, 0:3] + a[None, :, None] * dp[:, None, :],
                wrist_pose[:, None, 3:7].expand(-1, n_pert, -1),
            ], dim=-1)                                   # (B, K, 7) pure translation, orientation unchanged
            start_pose = torch.cat([wrist_pose[:, 0:3] + dp, wrist_pose[:, 3:7]], dim=-1)

        plan, ts = batch_linear_interpolate_poses(
            start_pose, wrist_pose_target,
            max_trans_step=0.04 * scale, max_rot_step=0.1 * scale,
        )
        plan = plan[:, 1:]
        ts = ts - 1
        if seg1 is not None:
            plan = torch.cat([seg1, plan], dim=1)
            ts = ts + n_pert
        if hold > 0:
            plan = torch.cat([wrist_pose.unsqueeze(1).repeat(1, hold, 1), plan], dim=1)
            ts = ts + hold
        buf_T = self.phase2_reaching_plan_ee.shape[1]
        L = min(plan.shape[1], buf_T)
        self.phase2_reaching_plan_ee[env_ids] = 0
        self.phase2_reaching_plan_ee[env_ids, :L] = plan[:, :L]
        self.phase2_reaching_plan_timesteps[env_ids] = ts.clamp(max=buf_T - 1)

    def compute_reference_actions(self):
        env_ids = torch.arange(self.num_envs, device=self.device)
        reaching_plan_timestep_ids = torch.minimum(self.progress_buf, self.reaching_plan_timesteps)
        wrist_pose_reaching_target = self.reaching_plan_ee[env_ids, reaching_plan_timestep_ids] * \
            (self.progress_buf < self.reaching_plan_timesteps).unsqueeze(-1).float()
        
        tracking_timestep_ids = (self.progress_buf - self.reaching_plan_timesteps).clamp(min=0, max=self.T_ref-1)
        if self.use_object_frame:
            anchor_pos = self.obj_centroid[env_ids]
        else:
            anchor_pos = self.object_init_states[env_ids, 0, 0:3]
        wrist_pose_tracking_target = torch.cat([
            self.current_tracking_reference["wrist_initobj_pos"][env_ids, tracking_timestep_ids] \
            + anchor_pos,
            self.current_tracking_reference["wrist_quat"][env_ids, tracking_timestep_ids]
        ], dim=-1) * (self.progress_buf >= self.reaching_plan_timesteps).unsqueeze(-1).float() # [B, 7]
        wrist_pose_target = wrist_pose_reaching_target + wrist_pose_tracking_target
        hand_qpos_target = self.current_tracking_reference["hand_qpos"][env_ids, tracking_timestep_ids]

        # ── Sequential grasp: phase-specific finger masking ───────────────────
        if self.use_sequential_grasp:
            p2_mask = (self.grasp_phase == 1)  # [N] bool

            # Phase 1: freeze MF/RF/LF at default open position
            p2_local = torch.tensor(self.phase2_hand_local_idx, device=self.device, dtype=torch.long)
            open_broadcast = self.open_hand_pos_p2.unsqueeze(0).expand(self.num_envs, -1)
            p1_expand = (~p2_mask).unsqueeze(-1).expand(self.num_envs, len(self.phase2_hand_local_idx))
            hand_qpos_target[:, p2_local] = torch.where(p1_expand, open_broadcast, hand_qpos_target[:, p2_local])

            # Phase 2: override wrist + hand with phase2 reference, freeze TH+FF
            if p2_mask.any():
                p2_elapsed = (self.progress_buf - self.phase2_start_t).clamp(min=0)
                p2_reaching_done = (p2_elapsed >= self.phase2_reaching_plan_timesteps)
                p2_reaching_ts = torch.minimum(p2_elapsed, self.phase2_reaching_plan_timesteps)
                p2_tracking_ts = (p2_elapsed - self.phase2_reaching_plan_timesteps).clamp(0, self.T_ref - 1)

                p2_wrist = (
                    self.phase2_reaching_plan_ee[env_ids, p2_reaching_ts]
                    * (~p2_reaching_done).unsqueeze(-1).float()
                    + torch.cat([
                        self.phase2_tracking_reference["wrist_initobj_pos"][env_ids, p2_tracking_ts]
                        + self.object_init_states[:, 1, 0:3],
                        self.phase2_tracking_reference["wrist_quat"][env_ids, p2_tracking_ts],
                    ], dim=-1) * p2_reaching_done.unsqueeze(-1).float()
                )
                p2_hand = self.phase2_tracking_reference["hand_qpos"][env_ids, p2_tracking_ts].clone()
                # Freeze TH+FF at saved phase1 final position
                p1_local = torch.tensor(self.phase1_hand_local_idx, device=self.device, dtype=torch.long)
                p2_hand[:, p1_local] = self.phase1_frozen_hand_pos[:, p1_local]

                wrist_pose_target = torch.where(p2_mask.unsqueeze(-1), p2_wrist, wrist_pose_target)
                hand_qpos_target = torch.where(p2_mask.unsqueeze(-1), p2_hand, hand_qpos_target)
            # Record the finger command issued this step: when freezing a grasp we must
            # reuse the command target, not the measured position, or the PD error
            # collapses to zero and grip force vanishes.
            self._last_hand_cmd = hand_qpos_target.clone()
        # ─────────────────────────────────────────────────────────────────────

        if self.cfg["env"]["limitControlError"]:
            hand_qpos_target = tensor_clamp(
                hand_qpos_target,
                self.robot_dof_pos[:, self.active_hand_dof_indices] - self.cfg["env"]["maxPDErrorHand"],
                self.robot_dof_pos[:, self.active_hand_dof_indices] + self.cfg["env"]["maxPDErrorHand"],
            )
            wrist_pose_target[:, 0:3] = tensor_clamp(
                wrist_pose_target[:, 0:3],
                self.rigid_body_states.view(-1, 13)[self.eef_idx, 0:3] - self.cfg["env"]["maxPDErrorEEPos"],
                self.rigid_body_states.view(-1, 13)[self.eef_idx, 0:3] + self.cfg["env"]["maxPDErrorEEPos"],
            )

        if self.arm_controller == "qpos" and not self.use_relative_control:
            arm_qpos_target = self.compute_arm_ik(
                action=wrist_pose_target, 
                is_delta_pose=False,
            ) + self.robot_dof_pos[:, self.arm_dof_indices]                
            qpos_target = torch.cat([arm_qpos_target, hand_qpos_target], dim=-1)
            action = unscale(
                qpos_target,
                self.robot_dof_lower_limits[self.active_robot_dof_indices],
                self.robot_dof_upper_limits[self.active_robot_dof_indices],
            )
        elif "pose" in self.arm_controller:
            # Allocate execution-format buffer: [7D wrist pose | num_active_hand_dofs hand DOFs]
            # Use fixed execution dim, NOT numActions (they may differ in ablation experiments).
            action = torch.zeros(
                (self.num_envs, self.hand_dof_start_idx + self.num_active_hand_dofs),
                dtype=torch.float, device=self.device,
            )
            wrist_pose = self.rigid_body_states.view(-1, 13)[self.eef_idx, 0:7]
            if self.arm_controller == "worlddpose":
                dquat = quat_mul(
                    wrist_pose_target[:, 3:],
                    quat_conjugate(wrist_pose[:, 3:])
                )
                dangle, daxis = quat_to_angle_axis(dquat)
                dangleaxis = dangle.unsqueeze(-1) * daxis
                action[:, :3] = wrist_pose_target[:, :3] - wrist_pose[:, :3] # set first-3 arm actions to dpos
                action[:, 3:6] = dangleaxis # set next-3 arm actions to dangleaxis
                action[:, 6] = 0.0
            elif self.arm_controller == "eedpose":
                dquat = quat_mul(
                    quat_conjugate(quat_unit(wrist_pose[:, 3:])), 
                    quat_unit(wrist_pose_target[:, 3:])
                )
                dangle, daxis = quat_to_angle_axis(quat_unit(dquat))
                dangle = torch.clamp(dangle, 0., 0.3) # ensure stability
                dangleaxis = dangle.unsqueeze(-1) * daxis
                action[:, :3] = quat_apply(
                    quat_conjugate(wrist_pose[:, 3:]), 
                    wrist_pose_target[:, :3] - wrist_pose[:, :3]
                ) # set first-3 arm actions to local dpos
                action[:, 3:6] = dangleaxis # set next-3 arm actions to local dangleaxis
                action[:, 6] = 0.0
            elif self.arm_controller == "pose":
                action[:, :7] = wrist_pose_target # absolute ee pose
            else:
                raise NotImplementedError
            action[:, self.hand_dof_start_idx:] = unscale(
                hand_qpos_target,
                self.robot_dof_lower_limits[self.active_hand_dof_indices],
                self.robot_dof_upper_limits[self.active_hand_dof_indices],
            )
        else:
            raise NotImplementedError
        return action

    def _write_scene_frame(self):
        """Dump the current viewer frame to PNG (reads this process's own framebuffer,
        compatible with multi-window / VNC setups)."""
        if self.viewer is None or self._scene_frame_dir is None:
            return
        fp = os.path.join(self._scene_frame_dir, f"frame_{self._scene_frame_idx:06d}.png")
        self.gym.write_viewer_image_to_file(self.viewer, fp)
        self._scene_frame_idx += 1

    def step(self, actions):
        # randomize actions
        if self.dr_randomizations.get('actions', None):
            actions = self.dr_randomizations['actions']['noise_lambda'](actions)

        action_tensor = torch.clamp(actions, -self.clip_actions, self.clip_actions)
        # apply actions
        self.pre_physics_step(action_tensor)

        # do linear interpolation to perform position control
        for t_ in range(self.decimation):
            target = self.prev_targets + (t_+1) / self.decimation * (self.cur_targets - self.prev_targets)
            
            self.gym.set_dof_position_target_tensor(
                self.sim, gymtorch.unwrap_tensor(target)
            )
            # step physics and render each frame
            if self.force_render:
                self.render()
                # Capture frames inside physics substeps for smooth near-realtime video
                if self._scene_capture_active and (t_ % self.record_scene_substep_every == 0):
                    self._write_scene_frame()
            self.gym.simulate(self.sim)
            if self.device == 'cpu':
                self.gym.fetch_results(self.sim, True)

        self.prev_targets[:, self.robot_dof_indices] = self.cur_targets[
            :, self.robot_dof_indices
        ]

        # compute observations, rewards, resets, ...
        self.post_physics_step()
        self.control_steps += 1

        # fill time out buffer: set to 1 if we reached the max episode length AND the reset buffer is 1. Timeout == 1 makes sense only if the reset buffer is 1.
        self.timeout_buf = (self.progress_buf >= self.max_episode_length - 1) & (self.reset_buf != 0)

        # randomize observations
        if self.dr_randomizations.get('observations', None):
            self.obs_buf = self.dr_randomizations['observations']['noise_lambda'](self.obs_buf)

        self.extras["time_outs"] = self.timeout_buf.to(self.rl_device)
        self.obs_dict["obs"] = self.obs_buf.to(self.rl_device)
        self.obs_dict["obs"] = torch.clamp(self.obs_buf, -self.clip_obs, self.clip_obs).to(self.rl_device)

        return self.obs_dict, self.rew_buf.to(self.rl_device), self.reset_buf.to(self.rl_device), self.extras

    def pre_physics_step(self, actions):
        self.actions = actions.clone().to(self.device)
        if self.use_relative_control:
            # last qpos + delta action
            self.cur_targets[:, self.active_hand_dof_indices] = \
                self.prev_targets[:, self.active_hand_dof_indices] + \
                    self.actions[:, self.hand_dof_start_idx:] * self.delta_action_scale[self.hand_dof_start_idx:]
        else:
            # [-1,1] action -> target qpos
            self.cur_targets[:, self.active_hand_dof_indices] = scale(
                self.actions[:, self.hand_dof_start_idx:],
                self.robot_dof_lower_limits[self.active_hand_dof_indices],
                self.robot_dof_upper_limits[self.active_hand_dof_indices],
            )
        # clip to satisfy max step size
        self.cur_targets[:, self.active_hand_dof_indices] = tensor_clamp(
            self.cur_targets[:, self.active_hand_dof_indices],
            self.prev_targets[:, self.active_hand_dof_indices]
            - self.act_max_ang_vel_hand * self.dt * self.decimation,
            self.prev_targets[:, self.active_hand_dof_indices]
            + self.act_max_ang_vel_hand * self.dt * self.decimation,
        )
        # set passive joints
        if self.have_passive_joints:
                self.cur_targets[:, self.passive_hand_dof_indices] = \
                    self.cur_targets[:, self.mimic_parent_dof_indices] * self.mimic_multipliers
        # clip to joint limits
        self.cur_targets[:, self.hand_dof_indices] = tensor_clamp(
            self.cur_targets[:, self.hand_dof_indices],
            self.robot_dof_lower_limits[self.hand_dof_indices],
            self.robot_dof_upper_limits[self.hand_dof_indices],
        )

        if self.arm_controller == "qpos":
            if self.use_relative_control:
                print("Warning: Currently, relative control for arm is implemented as direct qpos copy!!!")
                self.cur_targets[:, self.arm_dof_indices] = scale(
                    self.actions[:, :self.hand_dof_start_idx],
                    self.robot_dof_lower_limits[self.arm_dof_indices],
                    self.robot_dof_upper_limits[self.arm_dof_indices],
                )
            else:
                # [-1,1] action -> target qpos
                self.cur_targets[:, self.arm_dof_indices] = scale(
                    self.actions[:, :self.num_arm_dofs],
                    self.robot_dof_lower_limits[self.arm_dof_indices],
                    self.robot_dof_upper_limits[self.arm_dof_indices],
                )
            
            # clip to satisfy max step size
            self.cur_targets[:, self.arm_dof_indices] = tensor_clamp(
                self.cur_targets[:, self.arm_dof_indices],
                self.prev_targets[:, self.arm_dof_indices]
                - self.act_max_ang_vel_arm * self.dt * self.decimation,
                self.prev_targets[:, self.arm_dof_indices]
                + self.act_max_ang_vel_arm * self.dt * self.decimation,
            )
            # clip to joint limits
            self.cur_targets[:, self.arm_dof_indices] = tensor_clamp(
                self.cur_targets[:, self.arm_dof_indices],
                self.robot_dof_lower_limits[self.arm_dof_indices],
                self.robot_dof_upper_limits[self.arm_dof_indices],
            )
        elif "pose" in self.arm_controller:
            if self.arm_controller == "pose":
                # absolute pose control
                delta_arm_action = self.compute_arm_ik(self.actions[:, :7], is_delta_pose=False)
            else:
                # delta pose control
                delta_arm_action = self.compute_arm_ik(self.actions[:, :6] * self.delta_action_scale[:6], is_delta_pose=True, is_delta_pose_in_world=("world" in self.arm_controller))
            self.cur_targets[:, self.arm_dof_indices] = self.robot_dof_pos[:, self.arm_dof_indices] + delta_arm_action
            # clip to satisfy max step size
            self.cur_targets[:, self.arm_dof_indices] = tensor_clamp(
                self.cur_targets[:, self.arm_dof_indices],
                self.prev_targets[:, self.arm_dof_indices]
                - self.act_max_ang_vel_arm * self.dt * self.decimation,
                self.prev_targets[:, self.arm_dof_indices]
                + self.act_max_ang_vel_arm * self.dt * self.decimation,
            )
            # clip to joint limits
            self.cur_targets[:, self.arm_dof_indices] = tensor_clamp(
                self.cur_targets[:, self.arm_dof_indices],
                self.robot_dof_lower_limits[self.arm_dof_indices],
                self.robot_dof_upper_limits[self.arm_dof_indices],
            )


    def post_physics_step(self):
        if self.viewer and self.debug_vis:
            # draw axes to debug
            self.gym.clear_lines(self.viewer)
            self.gym.refresh_rigid_body_state_tensor(self.sim)
            object_state = self.root_state_tensor[self.all_object_indices, :]
            for i in range(self.num_envs):
                self._add_debug_lines(
                    self.envs[i], object_state[i, :3], object_state[i, 3:7]
                )

        self.progress_buf += 1
        self.randomize_buf += 1

        # ── Sequential grasp: phase 1 → 2 transition ─────────────────────────
        if self.use_sequential_grasp:
            obj0_z = self.root_state_tensor[self.all_object_indices[:, 0], 2]
            obj0_init_z = self.object_init_states[:, 0, 2]
            _thr = (self.phase1_lift_height_buf
                    if getattr(self, "phase1_lift_height_range", None) is not None
                    else self.phase1_lift_height)
            obj0_lifted = (obj0_z - obj0_init_z) > _thr
            _dwell = int(self.cfg["env"].get("phase1LiftDwell", 0))
            if _dwell > 0:
                if not hasattr(self, "_p1_dwell_counter"):
                    self._p1_dwell_counter = torch.zeros(
                        self.num_envs, dtype=torch.long, device=self.device)
                self._p1_dwell_counter = torch.where(
                    obj0_lifted & (self.grasp_phase == 0),
                    self._p1_dwell_counter + 1,
                    torch.zeros_like(self._p1_dwell_counter))
                transition = (self.grasp_phase == 0) & (self._p1_dwell_counter >= _dwell)
            else:
                transition = (self.grasp_phase == 0) & obj0_lifted
            if transition.any():
                frozen_src = getattr(self, "_last_hand_cmd", None)
                if frozen_src is None:
                    frozen_src = self.robot_dof_pos[:, self.active_hand_dof_indices]
                self.phase1_frozen_hand_pos[transition] = frozen_src[transition]
                self.phase2_start_t[transition] = self.progress_buf[transition]
                self.grasp_phase[transition] = 1
                self._rebuild_phase2_reaching(transition.nonzero(as_tuple=False).squeeze(-1))
        # ─────────────────────────────────────────────────────────────────────

        self.compute_observations()
        self.compute_reward()

    def compute_observations(self):
        self.gym.refresh_dof_state_tensor(self.sim)
        self.gym.refresh_actor_root_state_tensor(self.sim)
        self.gym.refresh_rigid_body_state_tensor(self.sim)
        self.gym.refresh_jacobian_tensors(self.sim)
        self.gym.refresh_net_contact_force_tensor(self.sim)

        all_obj_indices = self.all_object_indices.view(-1) # flatten to num_envs*num_per_env
        all_obj_states = self.root_state_tensor[all_obj_indices, :] # [num_envs*num_per_env, 13]
        self.object_pose = all_obj_states[:, 0:7].view(self.num_envs, self.num_objects_per_env, 7)
        self.object_pos = all_obj_states[:, 0:3].view(self.num_envs, self.num_objects_per_env, 3)
        self.object_rot = all_obj_states[:, 3:7].view(self.num_envs, self.num_objects_per_env, 4)
        self.object_linvel = all_obj_states[:, 7:10].view(self.num_envs, self.num_objects_per_env, 3)
        self.object_angvel = all_obj_states[:, 10:13].view(self.num_envs, self.num_objects_per_env, 3)

        self.palm_state = self.rigid_body_states[:, self.palm_handle][..., :13]
        self.palm_pos = self.palm_state[..., :3]
        self.palm_rot = self.palm_state[..., 3:7]
        self.palm_center_pos = self.palm_pos + quat_apply(
            self.palm_rot, to_torch(self.palm_offset, device=self.device).repeat(self.num_envs, 1)
        )
        self.fingertip_state = self.rigid_body_states[:, self.fingertip_handles][
            ..., :13
        ]
        self.fingertip_pos = self.fingertip_state[..., :3]
        self.fingertip_rot = self.fingertip_state[..., 3:7]

        self.compute_required_observations(self.obs_buf, self.obs_type, self.num_observations)

    # e.g. "eefpose+objinitpose+objpcl".
    def compute_required_observations(self, obs_buf, obs_type, num_obs):
        # obs_end tracks the current write position in obs_buf
        obs_end = 0

        if self.use_object_frame:
            obs_buf[:, obs_end: obs_end+3] = self.obj_centroid
            obs_end += 3

        if "armdof" in obs_type:
            obs_buf[:, obs_end: obs_end+self.num_arm_dofs] = unscale(
                self.robot_dof_pos[:, self.arm_dof_indices],
                self.robot_dof_lower_limits[self.arm_dof_indices],
                self.robot_dof_upper_limits[self.arm_dof_indices],
            )
            obs_end += self.num_arm_dofs

        if "handdof" in obs_type:
            obs_buf[:, obs_end: obs_end+self.num_active_hand_dofs] = unscale(
                self.robot_dof_pos[:, self.active_hand_dof_indices],
                self.robot_dof_lower_limits[self.active_hand_dof_indices],
                self.robot_dof_upper_limits[self.active_hand_dof_indices],
            )
            obs_end += self.num_active_hand_dofs
        
        if "handavgdof" in obs_type:
            obs_buf[:, obs_end: obs_end+self.num_active_hand_dofs] = unscale(
                self.get_averaged_active_hand_qpos(),
                self.robot_dof_lower_limits[self.active_hand_dof_indices],
                self.robot_dof_upper_limits[self.active_hand_dof_indices],
            )
            obs_end += self.num_active_hand_dofs
        
        if "fulldof" in obs_type:
            obs_buf[:, obs_end: obs_end+self.num_robot_dofs] = unscale(
                self.robot_dof_pos[:, self.robot_dof_indices],
                self.robot_dof_lower_limits[self.robot_dof_indices],
                self.robot_dof_upper_limits[self.robot_dof_indices],
            )
            obs_end += self.num_robot_dofs

        # if "dofvel" in obs_type:
        #     obs_buf[:, obs_end: obs_end+self.num_robot_dofs] = (
        #         self.vel_obs_scale * self.robot_dof_vel
        #     )
        #     obs_end += self.num_robot_dofs

        if "eefpose" in obs_type:
            eef_state = self.rigid_body_states.view(-1, 13)[self.eef_idx, 0:7].clone()
            if self.use_object_frame:
                eef_state[:, 0:3] = eef_state[:, 0:3] - self.obj_centroid
            obs_buf[:, obs_end: obs_end+7] = eef_state
            obs_end += 7

        if "objinitpose" in obs_type:
            # observe only the first object
            if self.single_init_pose_obs:
                dim = 7
                init_pose_single = self.object_init_states[:, 0, 0:7].clone()
                if self.use_object_frame:
                    init_pose_single[:, 0:3] = init_pose_single[:, 0:3] - self.obj_centroid
                obs_buf[:, obs_end: obs_end+dim] = init_pose_single
                obs_end += dim
            # observe all objects
            else:
                dim = 7 * self.num_objects_per_env
                init_pose = self.object_init_states[:, :, 0:7].clone()
                if self.use_object_frame:
                    init_pose[:, :, 0:3] = init_pose[:, :, 0:3] - self.obj_centroid.unsqueeze(1)
                obs_buf[:, obs_end: obs_end+dim] = init_pose.reshape(self.num_envs, -1)
                obs_end += dim

        if "objpcl" in obs_type: # object point cloud
            self.transformed_pcl = self.transform_obj_pcl_2_world()
            if self.use_object_frame:
                self.transformed_pcl = self.transformed_pcl - self.obj_centroid.unsqueeze(1)
            dim = self.points_per_object * 3 * self.num_objects_per_env
            obs_buf[:, obs_end: obs_end+dim] = self.transformed_pcl.reshape(self.num_envs, -1)
            obs_end += dim

        assert obs_end == num_obs

    # Return per-object point clouds transformed to world frame, [num_envs, K*Points, 3].
    def transform_obj_pcl_2_world(self):
        all_obj_indices = self.all_object_indices.view(-1) # flatten to num_envs*num_per_env
        all_obj_states = self.root_state_tensor[all_obj_indices, :] # [num_envs*num_per_env, 13]
        self.object_pose = all_obj_states[:, 0:7].view(self.num_envs, self.num_objects_per_env, 7)
        self.object_pos = all_obj_states[:, 0:3].view(self.num_envs, self.num_objects_per_env, 3)
        self.object_rot = all_obj_states[:, 3:7].view(self.num_envs, self.num_objects_per_env, 4)
        self.object_linvel = all_obj_states[:, 7:10].view(self.num_envs, self.num_objects_per_env, 3)
        self.object_angvel = all_obj_states[:, 10:13].view(self.num_envs, self.num_objects_per_env, 3)

        for obj_id in range(self.num_objects_per_env):
            o2w_pos = self.object_pos[:, obj_id, :].clone() # [num_envs, 3]
            o2w_pos = o2w_pos.unsqueeze(1) # [num_envs, 1, 3]
            o2w_quat = self.object_rot[:, obj_id, :].clone() # [num_envs, 4]
            o2w_quat = o2w_quat.unsqueeze(1) # [num_envs, 1, 4]

            append_pos = torch.zeros([self.num_envs, self.points_per_object, 1], device=self.device)
            pcl_obj = torch.cat([self.all_obj_pcl_buf[:, obj_id, :, :], append_pos], 2) # [num_envs, Points, 4]

            o2w_quat_expanded = o2w_quat.expand_as(pcl_obj) # [num_envs, Points, 4]
            pcl_obj_transformed = transform_points(o2w_quat_expanded, pcl_obj) # [num_envs, Points, 3]
            o2w_pos_expanded = o2w_pos.expand_as(pcl_obj_transformed) # [num_envs, Points, 3]
            pcl_obj_transformed = pcl_obj_transformed + o2w_pos_expanded # [num_envs, Points, 3]

            if obj_id == 0:
                pcl = pcl_obj_transformed
            else:
                pcl = torch.cat([pcl, pcl_obj_transformed], dim=1) # [num_envs, K*Points, 3]

        return pcl # [num_envs, K*Points, 3]

    def _add_debug_lines(self, env, pos, rot, line_len=0.2):
        posx = (
            (pos + quat_apply(rot, to_torch([1, 0, 0], device=self.device) * line_len))
            .cpu()
            .numpy()
        )
        posy = (
            (pos + quat_apply(rot, to_torch([0, 1, 0], device=self.device) * line_len))
            .cpu()
            .numpy()
        )
        posz = (
            (pos + quat_apply(rot, to_torch([0, 0, 1], device=self.device) * line_len))
            .cpu()
            .numpy()
        )

        p0 = pos.cpu().numpy()
        self.gym.add_lines(
            self.viewer,
            env,
            1,
            [p0[0], p0[1], p0[2], posx[0], posx[1], posx[2]],
            [0.85, 0.1, 0.1],
        )
        self.gym.add_lines(
            self.viewer,
            env,
            1,
            [p0[0], p0[1], p0[2], posy[0], posy[1], posy[2]],
            [0.1, 0.85, 0.1],
        )
        self.gym.add_lines(
            self.viewer,
            env,
            1,
            [p0[0], p0[1], p0[2], posz[0], posz[1], posz[2]],
            [0.1, 0.1, 0.85],
        )

    # convert (delta) target ee pose to delta joint angles of the arm
    def compute_arm_ik(self, action, is_delta_pose=True, is_delta_pose_in_world=True, reference_state=None):
        '''
        action: either 6-dim pos+angle-axis for delta pose, or 7-dim pos+quat for absolute target pose
        is_delta_pose: delta pose or absolute target pose?
        is_delta_pose_in_world: delta pose is in the world frame or in the current end-effector frame?
        reference_state: current end-effector state by default
        '''
        if reference_state is None:
            reference_state = self.rigid_body_states.view(-1, 13)[self.eef_idx, 0:7]

        # delta action: 3 dim delta position + 3 dim delta angle-axis
        if is_delta_pose:
            delta_action = action
            if is_delta_pose_in_world:
                # delta pose defined in the world frame
                pos_err = delta_action[:, 0:3]
                dtheta = torch.norm(delta_action[:, 3:6], dim=-1, keepdim=True)
                axis = delta_action[:, 3:6] / (dtheta + 1e-4)
                delta_quat = quat_from_angle_axis(dtheta.squeeze().view(-1), axis)
                orn_err = orientation_error(
                    quat_mul(delta_quat, reference_state[:, 3:7]),
                    reference_state[:, 3:7],
                )
            else:
                # delta pose defined in the end-effector frame
                pos_err = quat_apply(reference_state[:, 3:7], delta_action[:, 0:3])
                dtheta = torch.norm(delta_action[:, 3:6], dim=-1, keepdim=True)
                axis = delta_action[:, 3:6] / (dtheta + 1e-4)
                delta_quat = quat_from_angle_axis(dtheta.squeeze().view(-1), axis)
                orn_err = orientation_error(
                    quat_mul(reference_state[:, 3:7], delta_quat),
                    reference_state[:, 3:7],
                )
        # absolute target action: 3 dim position + 4 dim quat
        else:
            pos_err = action[:, 0:3] - reference_state[:, 0:3]
            orn_err = orientation_error(quat_unit(action[:, 3:7]), reference_state[:, 3:7])
        dpose = torch.cat([pos_err, orn_err], -1).unsqueeze(-1)
        u = self._control_ik(dpose) # the input dpose of _control_ik is always in the world (base) frame
        return u    
    
    def _control_ik(self, dpose):
        damping = 0.1
        # solve damped least squares
        j_eef_T = torch.transpose(self.j_eef, 1, 2)
        lmbda = torch.eye(6, device=self.device) * (damping**2)
        u = (j_eef_T @ torch.inverse(self.j_eef @ j_eef_T + lmbda) @ dpose).view(
            self.num_envs, self.num_arm_dofs
        )
        return u

    # compute the arm joint pos that can lift the end effector by delta_z
    def compute_lift_action(self, delta_z=0.03):
        delta_pose = torch.zeros((self.num_envs, 6), dtype=torch.float, device=self.device)
        delta_pose[:, 2] = delta_z
        delta_arm_qpos = self.compute_arm_ik(delta_pose, is_delta_pose=True, is_delta_pose_in_world=True)
        action = self.prev_targets[:, self.active_robot_dof_indices].clone()
        action[:, self.arm_dof_indices] += delta_arm_qpos
        return action

    # use weighted average of tendon joint groups to represent active joint pos
    def get_averaged_active_hand_qpos(self):
        qpos = self.robot_dof_pos.clone()
        weight = torch.zeros_like(qpos)
        weight[:, self.active_hand_dof_indices] = 1.0

        if self.have_passive_joints:
            for idx, p_idx, mul in zip(self.passive_hand_dof_indices, self.mimic_parent_dof_indices, self.mimic_multipliers):
                qpos[:, p_idx] += qpos[:, idx]
                weight[:, p_idx] += mul
        
        hand_qpos = qpos[:, self.active_hand_dof_indices] / weight[:, self.active_hand_dof_indices]
        hand_qpos = tensor_clamp(
            hand_qpos,
            self.robot_dof_lower_limits[self.active_hand_dof_indices],
            self.robot_dof_upper_limits[self.active_hand_dof_indices],
        )
        return hand_qpos

    def compute_reward(self):
        (
            self.rew_buf[:],
            self.reset_buf[:],
            self.progress_buf[:],
            self.successes[:],
            self.current_successes[:],
            self.has_hit_table[:],
            reward_info,
        ) = self.reward_function(
            reset_buf = self.reset_buf,
            progress_buf = self.progress_buf,
            successes = self.successes,
            current_successes = self.current_successes,
            has_hit_table = self.has_hit_table,
            max_episode_length = self.max_episode_length,
            table_heights = self.table_heights,
            object_pos = self.object_pos,
            object_init_states = self.object_init_states,
            num_objects_per_env = self.num_objects_per_env,
            palm_pos = self.palm_center_pos,
            fingertip_pos = self.fingertip_pos,
        )

        self.extras.update(reward_info)
        self.extras["successes"] = self.successes
        self.extras["current_successes"] = self.current_successes
        self.extras["has_hit_table"] = self.has_hit_table

@torch.jit.script
def orientation_error(desired, current):
    cc = quat_conjugate(current)
    q_r = quat_mul(desired, cc)
    return q_r[:, 0:3] * torch.sign(q_r[:, 3]).unsqueeze(-1)


def linear_interpolate_poses(
    pose1: torch.Tensor,  # Shape: [7] (x, y, z, qx, qy, qz, qw)
    pose2: torch.Tensor,  # Shape: [7]
    n_steps: int, # Number of interpolation steps
) -> torch.Tensor:
    # Split into position and quaternion
    p1, q1 = pose1[..., :3], pose1[..., 3:]
    p2, q2 = pose2[..., :3], pose2[..., 3:]
    
    # Generate interpolation steps
    t = torch.linspace(0, 1, n_steps + 1, device=pose1.device)
    
    # Linear interpolation for positions [n_steps+1, B, 3]
    interp_p = p1.unsqueeze(0) + t.view(-1, 1, 1) * (p2.unsqueeze(0) - p1.unsqueeze(0))
    
    # Interpolate rotations (SLERP)
    interp_q = torch.stack([
        slerp(q1, q2, ti.unsqueeze(0))
        for ti in t
    ]).view(n_steps+1, -1, 4)

    interpolated_poses = torch.cat([interp_p, interp_q], dim=-1)
    
    return interpolated_poses[1:]
