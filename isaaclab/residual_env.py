"""Single-workcell visual residual-RL environment; import after AppLauncher."""

from collections import deque

import numpy as np
import torch
import warp as wp
from pxr import UsdPhysics
import isaaclab.sim as sim_utils

from dataset import numpy_tree
from evaluation import load_demo_start
from residual_ppo import actor_features, corrected_target, shaped_reward
from scene import apply_action, make_world, observation, pen_metrics, reset_task, restore_state, step_world
from task import LiftTracker, gripper_settings
from vision import make_policy_runner, prepare_images


class ResidualEnvironment:
    def __init__(self, args, bc, reset_references):
        self.args, self.bc, self.reset_references = args, bc, reset_references
        self.sim, self.scene, self.ids = make_world(args)
        self.baseline = numpy_tree(self.scene.get_state())
        self.runner = make_policy_runner(bc, args.device)
        self.runner.model.requires_grad_(False)
        self.history = deque(maxlen=bc["history"])
        self.robot, self.pen = self.scene["robot"], self.scene["pen"]
        self.limits = self.robot.data.joint_pos_limits.torch[0, self.ids].cpu().numpy()
        self.rates = np.array([4.8] * 5 + [gripper_settings(args)["velocity"]])
        self.link5 = self.robot.body_names.index("link5")
        self.original_stiffness = self.robot.data.joint_stiffness.torch.clone()
        self.original_damping = self.robot.data.joint_damping.torch.clone()
        self.original_mass = self.pen.data.body_mass.torch.clone()
        self.original_inertia = self.pen.data.body_inertia.torch.clone()
        self.materials = {}
        self.domain_buffers = []
        self.requested_materials = {}
        # Use separate finite friction sets for robot and pen.
        self.material_buckets = {
            "robot": np.column_stack((np.linspace(.35, .9, 16), np.linspace(.2, .7, 16))),
            "pen": np.column_stack((np.linspace(.351, .899, 16), np.linspace(.201, .699, 16))),
        }
        if args.randomize_physics:
            for name, asset in (("robot", self.robot), ("pen", self.pen)):
                self.materials[name] = asset.root_view.get_material_properties().numpy().copy()
        stage = sim_utils.get_current_stage()
        self.material_apis = {
            "robot": UsdPhysics.MaterialAPI.Get(stage, "/World/RobotContactMaterial"),
            "pen": UsdPhysics.MaterialAPI.Get(stage, "/World/envs/env_0/Pen/Looks/Contact"),
        }
        if args.randomize_physics and not all(self.material_apis.values()):
            raise RuntimeError("Missing robot/pen runtime physics materials")
        self.audit = None
        if args.audit_contacts:
            from contact_audit import ContactAudit
            self.audit = ContactAudit()
            args.contact_auditor = self.audit
        self.cached_starts = {}

    def _randomize(self):
        # Keep Torch inputs alive while Warp/PhysX consumes their memory.
        if str(self.args.device).startswith("cuda"):
            torch.cuda.synchronize()
            wp.synchronize_device(self.args.device)
        self.domain_buffers = []
        self.requested_materials = {}
        self.domain = {"randomized": bool(self.args.randomize_physics)}
        self.delay = 0
        self.response = 1.0
        self.q_noise = self.v_noise = self.action_noise = 0.0
        self.brightness = 1.0
        if not self.args.randomize_physics:
            return
        mass_scale = float(self.rng.uniform(.8, 1.2))
        masses = self.original_mass * mass_scale
        inertias = self.original_inertia * mass_scale
        self.domain_buffers.extend((masses, inertias))
        if str(self.args.device).startswith("cuda"):
            torch.cuda.synchronize()
        self.pen.set_masses_index(masses=masses)
        self.pen.set_inertias_index(inertias=inertias)
        stiffness = self.rng.uniform(.75, 1.25, self.original_stiffness.shape).astype(np.float32)
        damping = self.rng.uniform(.75, 1.25, self.original_damping.shape).astype(np.float32)
        stiffness_values = self.original_stiffness * torch.as_tensor(stiffness, device=self.args.device)
        damping_values = self.original_damping * torch.as_tensor(damping, device=self.args.device)
        self.domain_buffers.extend((stiffness_values, damping_values))
        if str(self.args.device).startswith("cuda"):
            torch.cuda.synchronize()
        self.robot.write_joint_stiffness_to_sim_index(stiffness=stiffness_values)
        self.robot.write_joint_damping_to_sim_index(damping=damping_values)
        self.domain.update(mass_scale=mass_scale, stiffness_scale=stiffness.tolist(),
                           damping_scale=damping.tolist(), friction={})
        for name, original in self.materials.items():
            # Update the scene's USD material attributes. Direct tensor material
            # setters gave inconsistent repeated-reset readbacks in this install.
            values = original.copy()
            static, dynamic = self.material_buckets[name][int(self.rng.integers(16))]
            values[..., 0], values[..., 1], values[..., 2] = float(static), float(dynamic), 0.0
            material = self.material_apis[name]
            material.GetStaticFrictionAttr().Set(float(static))
            material.GetDynamicFrictionAttr().Set(float(dynamic))
            material.GetRestitutionAttr().Set(0.0)
            self.requested_materials[name] = values.copy()
            self.domain["friction"][name] = [float(static), float(dynamic)]
        self.delay = int(self.rng.integers(0, 3))
        self.response = float(self.rng.uniform(.35, 1.0))
        self.q_noise, self.v_noise, self.action_noise = .002, .01, .001
        self.brightness = float(self.rng.uniform(.8, 1.2))
        self.domain.update(delay_ticks=self.delay, response=self.response, brightness=self.brightness,
                           joint_noise_std_rad=self.q_noise, velocity_noise_std_rad_s=self.v_noise,
                           target_noise_std_rad=self.action_noise)

    def reset(self, seed, mode="home", reference=None, paired_state=None):
        self.episode_seed = seed
        self.rng = np.random.default_rng(seed)
        self.start_reference = None
        if mode == "mixed":
            mode = "train_demo" if self.rng.random() < .5 else "home"
        if mode in ("train_demo", "validation"):
            references = self.reset_references["training" if mode == "train_demo" else "validation"]
            if reference is None:
                reference = references[int(self.rng.integers(len(references)))]
            key = tuple(reference[:2])
            if key not in self.cached_starts:
                self.cached_starts[key] = load_demo_start(*key, self.bc["scene_metadata"])
            restore_state(self.sim, self.scene, self.cached_starts[key])
            self.start_reference = list(key)
        else:
            reset_task(self.sim, self.scene, self.baseline, self.args, self.rng)
        self._randomize()
        # Settle one control tick with the new properties before observation.
        reset_target = self.robot.data.joint_pos.torch[0, self.ids].cpu().numpy().copy()
        apply_action(self.scene, reset_target, self.ids)
        step_world(self.sim, self.scene, self.args)
        for name, expected in self.requested_materials.items():
            actual = self.scene[name].root_view.get_material_properties().numpy()
            if not np.allclose(actual, expected, atol=1e-5):
                raise RuntimeError(f"PhysX material readback differs after reset for {name}, seed={seed}: "
                                   f"expected={np.unique(expected.reshape(-1,3),axis=0).tolist()}, "
                                   f"actual={np.unique(actual.reshape(-1,3),axis=0).tolist()}")
        self.domain["material_readback_verified"] = bool(self.requested_materials)
        if self.args.randomize_physics:
            checks = {
                "mass": (self.pen.root_view.get_masses().numpy(),
                         self.original_mass.cpu().numpy() * self.domain["mass_scale"]),
                "inertia": (self.pen.root_view.get_inertias().numpy(),
                            self.original_inertia.cpu().numpy() * self.domain["mass_scale"]),
                "stiffness": (self.robot.root_view.get_dof_stiffnesses().numpy(),
                              self.original_stiffness.cpu().numpy() * np.asarray(self.domain["stiffness_scale"])),
                "damping": (self.robot.root_view.get_dof_dampings().numpy(),
                            self.original_damping.cpu().numpy() * np.asarray(self.domain["damping_scale"])),
            }
            for name, (actual, expected) in checks.items():
                if not np.allclose(actual.reshape(expected.shape), expected, rtol=1e-4, atol=1e-10):
                    raise RuntimeError(f"PhysX {name} readback differs after reset, seed={seed}")
            self.domain["dynamics_readback_verified"] = True
        if paired_state is not None:
            # Compare policies from the same settled pose/velocity, independent
            # of the preceding episode's friction during reset settling.
            restore_state(self.sim, self.scene, paired_state)
        self.runner.reset()
        self.history.clear()
        self.tick = 0
        self.tracker = LiftTracker(self.args.lift_height, self.args.hold_seconds)
        self.previous_residual = np.zeros(6, dtype=np.float32)
        self.target = self.robot.data.joint_pos.torch[0, self.ids].cpu().numpy().copy()
        self.delay_queue = deque([self.target.copy() for _ in range(self.delay + 1)],
                                 maxlen=self.delay + 1)
        self.max_clearance = self.max_hold = self.total_reward = 0.0
        self.initial_pen = self.pen.data.root_pose_w.torch[0].cpu().numpy().tolist()
        if self.audit:
            self.audit.reset()
        return self._observe()

    def _physical_state(self):
        pose = self.pen.data.root_pose_w.torch[0].cpu().numpy()
        velocity = self.pen.data.root_vel_w.torch[0].cpu().numpy()
        link = self.robot.data.body_link_pose_w.torch[0, self.link5].cpu().numpy()
        xyz, quat = link[:3], link[3:]
        # URDF's end_effector_joint offset; quaternions use XYZW.
        offset = np.array([.09193, -.0016, 0])
        tcp = xyz + offset + 2 * np.cross(quat[:3], np.cross(quat[:3], offset) + quat[3] * offset)
        metrics = pen_metrics(self.scene)
        privileged = np.concatenate(((pose[:3] - tcp) / .1, pose[3:],
                                     velocity / np.array([.5, .5, .5, 5, 5, 5]),
                                     np.clip(metrics["finger_forces"] / .1, 0, 10),
                                     [float(metrics["clearance"]) / .1,
                                      self.tracker.elapsed / self.args.hold_seconds], tcp / .5))
        return metrics, np.clip(privileged, -10, 10).astype(np.float32), float(np.linalg.norm(pose[:3] - tcp))

    @torch.no_grad()
    def _observe(self):
        obs = numpy_tree(observation(self.scene, True))
        q = obs["joint_pos"] + self.rng.normal(0, self.q_noise, 7)
        velocity = obs["joint_vel"] + self.rng.normal(0, self.v_noise, 7)
        rgb = np.clip(obs["wrist_rgb"].astype(np.float32) * self.brightness, 0, 255).astype(np.uint8)
        self.base_goal = q[self.ids] + self.runner.predict(rgb, q, velocity)
        self.history.append(rgb)
        while len(self.history) < self.history.maxlen:
            self.history.appendleft(self.history[0])
        images = prepare_images(np.stack(self.history), self.bc["image_size"])[None].to(self.args.device)
        visual = self.runner.model.encoder(images)[0].cpu().numpy()
        actor = actor_features(visual, q, velocity, self.base_goal, self.previous_residual,
                               self.tick / max(self.bc["chunk_size"], 1))
        _, privileged, _ = self._physical_state()
        return actor, np.concatenate((actor, privileged))

    def step(self, latent):
        target, residual = corrected_target(self.base_goal, latent, self.args.residual_scale,
                                            self.target, self.limits, self.args.control_hz, self.rates)
        self.delay_queue.append(target)
        desired = self.delay_queue[0]
        desired = self.target + self.response * (desired - self.target)
        desired += self.rng.normal(0, self.action_noise, 6)
        desired = self.target + np.clip(desired - self.target, -self.rates / self.args.control_hz,
                                        self.rates / self.args.control_hz)
        self.target = np.clip(desired, self.limits[:, 0], self.limits[:, 1])
        apply_action(self.scene, self.target, self.ids)
        if self.audit:
            self.audit.begin_frame(self.tick)
        step_world(self.sim, self.scene, self.args)
        if not torch.isfinite(self.robot.data.joint_pos.torch).all():
            raise RuntimeError(f"Non-finite physics state: seed={self.episode_seed}, tick={self.tick}, "
                               f"reference={self.start_reference}, target={self.target.tolist()}")
        metrics, _, distance = self._physical_state()
        success = self.tracker.update(float(metrics["clearance"]), metrics["finger_forces"],
                                      float(metrics["vertical_speed"]), 1 / self.args.control_hz)
        normalized = np.tanh(np.asarray(latent))
        reward = shaped_reward(distance, float(metrics["clearance"]), metrics["finger_forces"],
                               float(metrics["vertical_speed"]), self.tracker.elapsed, success,
                               normalized, self.previous_residual, 1 / self.args.control_hz,
                               self.args.lift_height)
        self.previous_residual = normalized
        self.tick += 1
        self.max_clearance = max(self.max_clearance, float(metrics["clearance"]))
        self.max_hold = max(self.max_hold, self.tracker.elapsed)
        pose = self.pen.data.root_pose_w.torch[0].cpu().numpy()
        fallen = bool(pose[2] < -.05 or np.linalg.norm(pose[:2]) > .8)
        terminated = success or fallen
        truncated = self.tick >= self.args.episode_steps and not terminated
        if fallen:
            reward -= 2.0
        self.total_reward += reward
        if self.audit:
            self.audit.current.update(target_rad=self.target.tolist(), residual_rad=residual.tolist(),
                                      actual_rad=self.robot.data.joint_pos.torch[0, self.ids].cpu().numpy().tolist(),
                                      clearance_m=float(metrics["clearance"]),
                                      finger_forces_n=metrics["finger_forces"].tolist())
        state = self._observe()
        summary = {"success": bool(success), "fallen": fallen, "truncated": truncated, "steps": self.tick,
                   "return": self.total_reward, "max_clearance_m": self.max_clearance,
                   "max_supported_hold_s": self.max_hold, "initial_pen_pose_xyzw": self.initial_pen,
                   "reset_reference": self.start_reference, "domain": self.domain}
        if self.audit and (terminated or truncated):
            summary["contact_audit"] = self.audit.summary()
        return state, reward, terminated, truncated, summary
