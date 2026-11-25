"""Single OMX workcell for the installed Isaac Lab 3 / Isaac Sim 6 runtime.

Import only after AppLauncher has started. Source USD files are never modified.
"""

import hashlib
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
import torch
from pxr import Gf, PhysxSchema, Usd, UsdGeom, UsdPhysics, UsdShade

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg, AssetBaseCfg, RigidObjectCfg
from isaaclab.scene import InteractiveScene, InteractiveSceneCfg
from isaaclab.sensors import CameraCfg, ContactSensorCfg
from isaaclab.utils import configclass

from commands import JOINT_NAMES
from task import PEN_HOME, SURFACE_Z, lowest_point

REPO = Path(__file__).resolve().parents[1]
DEFAULT_USD = REPO / "open_manipulator_description/urdf/omx_f/omx_f/omx_f.usda"
ROBOT_PATH = "/World/envs/env_0/Robot"
CAMERA_SUFFIX = "/Geometry/world/link0/link1/link2/link3/link4/link5/Robot_Camera"


def asset_fingerprint(usd):
    """Hash local USD layers/geometry so action replay detects changed assets."""
    root = Path(usd).expanduser().resolve()
    digest = hashlib.sha256()
    for path in sorted(root.parent.rglob("*")):
        if path.is_file() and path.suffix in (".usd", ".usda", ".usdc"):
            digest.update(str(path.relative_to(root.parent)).encode())
            digest.update(path.read_bytes())
    return digest.hexdigest()


def correct_inertia_axes(robot_prim):
    """Correct only axes proven inverted against this repository's URDF tensors."""
    reference = ET.parse(REPO / "open_manipulator_description/urdf/omx_f/omx_f.urdf").getroot()
    tensors = {}
    for link in reference.findall("link"):
        inertia = link.find("inertial/inertia")
        if inertia is not None:
            a = {key: float(value) for key, value in inertia.attrib.items()}
            tensors[link.attrib["name"]] = np.array([
                [a["ixx"], a["ixy"], a["ixz"]], [a["ixy"], a["iyy"], a["iyz"]],
                [a["ixz"], a["iyz"], a["izz"]],
            ])
    corrected = 0
    for prim in Usd.PrimRange(robot_prim):
        if not prim.HasAPI(UsdPhysics.MassAPI) or prim.GetName() not in tensors:
            continue
        api = UsdPhysics.MassAPI(prim)
        quat = api.GetPrincipalAxesAttr().Get()
        diagonal = api.GetDiagonalInertiaAttr().Get()
        if quat is None or diagonal is None:
            continue
        rotation, moments = np.array(Gf.Matrix3d(quat)), np.diag(diagonal)
        expected = tensors[prim.GetName()]
        if np.allclose(rotation.T @ moments @ rotation, expected, atol=1e-10, rtol=1e-5):
            continue
        if np.allclose(rotation @ moments @ rotation.T, expected, atol=1e-10, rtol=1e-5):
            api.GetPrincipalAxesAttr().Set(quat.GetConjugate())
            corrected += 1
        else:
            print(f"[OMX] Keeping custom inertia on {prim.GetPath()}; differs from reference URDF.", flush=True)
    return corrected


def make_world(args):
    """Create an OMX, a 20 g cube and a flat work surface; all lengths are meters."""
    if args.physics_hz <= 0 or args.control_hz <= 0 or args.physics_hz % args.control_hz:
        raise ValueError("physics_hz must be a positive integer multiple of control_hz")
    if args.width <= 0 or args.height <= 0:
        raise ValueError("Camera resolution must be positive")
    usd = args.usd.expanduser().resolve()
    if not usd.is_file():
        raise FileNotFoundError(usd)
    if args.control_hz > args.physics_hz:
        raise ValueError("Control rate cannot exceed physics rate")

    @configclass
    class WorkcellCfg(InteractiveSceneCfg):
        surface = AssetBaseCfg(
            prim_path="/World/Surface",
            spawn=sim_utils.CuboidCfg(
                size=(2.0, 2.0, 0.02), collision_props=sim_utils.CollisionPropertiesCfg(),
                physics_material=sim_utils.RigidBodyMaterialCfg(static_friction=0.8, dynamic_friction=0.6),
                visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.22, 0.25, 0.28)),
            ),
            init_state=AssetBaseCfg.InitialStateCfg(pos=(0.0, 0.0, -0.011)),
        )
        light = AssetBaseCfg(
            prim_path="/World/Light", spawn=sim_utils.DomeLightCfg(intensity=2500.0),
        )
        robot = ArticulationCfg(
            prim_path="{ENV_REGEX_NS}/Robot",
            spawn=sim_utils.UsdFileCfg(
                usd_path=str(usd),
                articulation_props=sim_utils.ArticulationRootPropertiesCfg(
                    enabled_self_collisions=False, solver_position_iteration_count=16,
                    solver_velocity_iteration_count=4,
                ),
            ),
            init_state=ArticulationCfg.InitialStateCfg(joint_pos={".*": 0.0}),
            actuators={
                "arm": ImplicitActuatorCfg(
                    joint_names_expr=["joint[1-3]"], stiffness=10.0, damping=0.3,
                    effort_limit_sim=1.5, velocity_limit_sim=4.8,
                ),
                "wrist_gripper": ImplicitActuatorCfg(
                    joint_names_expr=["joint[45]", "gripper_joint_[12]"], stiffness=10.0, damping=0.3,
                    effort_limit_sim=0.52, velocity_limit_sim=4.8,
                ),
            },
        )
        cube = RigidObjectCfg(
            prim_path="{ENV_REGEX_NS}/Cube",
            spawn=sim_utils.CuboidCfg(
                size=(0.025, 0.025, 0.025), rigid_props=sim_utils.RigidBodyPropertiesCfg(),
                mass_props=sim_utils.MassPropertiesCfg(mass=0.02),
                collision_props=sim_utils.CollisionPropertiesCfg(),
                physics_material=sim_utils.RigidBodyMaterialCfg(static_friction=0.8, dynamic_friction=0.6),
                visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.9, 0.25, 0.08)),
            ),
            init_state=RigidObjectCfg.InitialStateCfg(pos=(0.27, 0.0, 0.013)),
        )

    sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(
        dt=1.0 / args.physics_hz, render_interval=args.physics_hz // args.control_hz, device=args.device,
    ))
    sim.set_camera_view(eye=(0.65, -0.65, 0.5), target=(0.16, 0.0, 0.13))
    cfg = WorkcellCfg(num_envs=1, env_spacing=2.0)
    if getattr(args, "task", "cube") == "pen_lift":
        if args.position_jitter < 0 or args.yaw_jitter < 0:
            raise ValueError("Reset jitter must be nonnegative")
        pen_path = args.pen_usd.expanduser().resolve()
        if not pen_path.is_file():
            raise FileNotFoundError(pen_path)
        cfg.cube = None
        cfg.pen = RigidObjectCfg(
            prim_path="{ENV_REGEX_NS}/Pen",
            spawn=sim_utils.UsdFileCfg(
                usd_path=str(pen_path),
                rigid_props=sim_utils.RigidBodyPropertiesCfg(max_depenetration_velocity=0.5),
            ),
            init_state=RigidObjectCfg.InitialStateCfg(
                pos=(args.pen_x, args.pen_y, 0.006),
                rot=(0.0, 0.0, float(np.sin(args.pen_yaw/2)), float(np.cos(args.pen_yaw/2))),
            ),
        )
        home = dict(zip(JOINT_NAMES, PEN_HOME))
        home["gripper_joint_2"] = -PEN_HOME[-1]
        cfg.robot.init_state.joint_pos = home
        cfg.robot.spawn.activate_contact_sensors = True
        for side, link in (("left", "link6"), ("right", "link7")):
            setattr(cfg, f"{side}_contact", ContactSensorCfg(
                prim_path="{ENV_REGEX_NS}/Robot" + CAMERA_SUFFIX.rsplit("/", 1)[0] + f"/{link}",
                filter_prim_paths_expr=["{ENV_REGEX_NS}/Pen"], update_period=0.0,
            ))
    if args.rgb:
        cfg.wrist_camera = CameraCfg(
            prim_path="{ENV_REGEX_NS}/Robot" + CAMERA_SUFFIX, spawn=None,
            width=args.width, height=args.height, data_types=["rgb"], update_period=0.0,
        )
    scene = InteractiveScene(cfg)
    stage = sim_utils.get_current_stage()
    robot_prim = stage.GetPrimAtPath(ROBOT_PATH)
    # Keep the author's USD intact. Correct the principal-axis inversion found in
    # the URDF conversion only in this new scene's edit layer.
    corrected_axes = correct_inertia_axes(robot_prim)
    # This workflow drives both fingers explicitly; no Newton/PhysX mimic dependency.
    finger = stage.GetPrimAtPath(ROBOT_PATH + "/Physics/gripper_joint_2")
    finger.RemoveAPI("NewtonMimicAPI")
    UsdPhysics.DriveAPI.Apply(finger, "angular")
    material = UsdShade.Material.Define(stage, "/World/RobotContactMaterial")
    physics_material = UsdPhysics.MaterialAPI.Apply(material.GetPrim())
    physics_material.CreateStaticFrictionAttr(0.8)
    physics_material.CreateDynamicFrictionAttr(0.6)
    physics_material.CreateRestitutionAttr(0.0)
    UsdShade.MaterialBindingAPI.Apply(robot_prim).Bind(
        material, UsdShade.Tokens.strongerThanDescendants, "physics",
    )
    if getattr(args, "task", "cube") == "pen_lift":
        # The imported robot nests rigid links. The generic activation helper stops
        # at link0, so explicitly enable reporters on both gripper rigid bodies.
        for link in ("link6", "link7"):
            prim = stage.GetPrimAtPath(ROBOT_PATH + CAMERA_SUFFIX.rsplit("/", 1)[0] + f"/{link}")
            PhysxSchema.PhysxContactReportAPI.Apply(prim).CreateThresholdAttr(0.0)
            PhysxSchema.PhysxRigidBodyAPI.Apply(prim).CreateSleepThresholdAttr(0.0)
        instance_paths = set()
        for root in (robot_prim, stage.GetPrimAtPath("/World/envs/env_0/Pen")):
            for prim in Usd.PrimRange(root, Usd.TraverseInstanceProxies()):
                if prim.HasAPI(UsdPhysics.CollisionAPI):
                    # Robot collision meshes are instance proxies. Edit their prototype
                    # source through the instance root's de-instancing in this scene only.
                    if prim.IsInstanceProxy():
                        ancestor = prim.GetParent()
                        while ancestor and not ancestor.IsInstance():
                            ancestor = ancestor.GetParent()
                        if ancestor:
                            instance_paths.add(str(ancestor.GetPath()))
        for path in instance_paths:
            stage.GetPrimAtPath(path).SetInstanceable(False)
        for root in (robot_prim, stage.GetPrimAtPath("/World/envs/env_0/Pen")):
            for prim in Usd.PrimRange(root):
                if prim.HasAPI(UsdPhysics.CollisionAPI):
                    collision = PhysxSchema.PhysxCollisionAPI.Apply(prim)
                    collision.CreateContactOffsetAttr(0.0005)
                    collision.CreateRestOffsetAttr(0.0)
    sim.reset()
    scene.update(1.0 / args.physics_hz)
    robot = scene["robot"]
    for name in (*JOINT_NAMES, "gripper_joint_2"):
        if name not in robot.joint_names:
            raise RuntimeError(f"Missing joint {name}; found {robot.joint_names}")
    ids = [robot.joint_names.index(name) for name in JOINT_NAMES]
    if getattr(args, "task", "cube") == "pen_lift":
        # InteractiveScene stores configured initial positions as defaults; reset()
        # alone does not write those defaults into a freshly imported articulation.
        home = robot.data.default_joint_pos.torch.clone()
        robot.write_joint_position_to_sim_index(position=home)
        robot.write_joint_velocity_to_sim_index(velocity=torch.zeros_like(home))
        robot.set_joint_position_target_index(target=home)
        scene.write_data_to_sim()
        sim.forward()
        scene.update(0.0)
        bound = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render"]).ComputeUntransformedBound(
            stage.GetPrimAtPath("/World/envs/env_0/Pen")).ComputeAlignedRange()
        scene.pen_local_bounds = np.array([bound.GetMin(), bound.GetMax()])
        action = home[0, ids].cpu().numpy()
        for _ in range(10):
            apply_action(scene, action, ids)
            step_world(sim, scene, args)
    print(f"[OMX] Joints: {robot.joint_names}", flush=True)
    print(f"[OMX] Runtime overrides: {corrected_axes} inverse principal axes, dual finger drives, "
          "contact friction, capped efforts.", flush=True)
    return sim, scene, ids


def apply_action(scene, action, joint_ids):
    """Apply six absolute position targets [rad], mirroring the second finger."""
    robot = scene["robot"]
    targets = robot.data.joint_pos.torch.clone()
    targets[0, joint_ids] = torch.as_tensor(action, device=scene.device, dtype=torch.float32)
    targets[0, robot.joint_names.index("gripper_joint_2")] = -targets[0, joint_ids[-1]]
    robot.set_joint_position_target_index(target=targets)
    robot.set_joint_velocity_target_index(target=torch.zeros_like(targets))


def step_world(sim, scene, args):
    for _ in range(args.physics_hz // args.control_hz):
        scene.write_data_to_sim()
        sim.step()
        scene.update(1.0 / args.physics_hz)


def observation(scene, rgb: bool):
    robot = scene["robot"]
    obs = {
        "joint_pos": robot.data.joint_pos.torch[0],
        "joint_vel": robot.data.joint_vel.torch[0],
    }
    name = "pen" if "pen" in scene.rigid_objects else "cube"
    obs[f"{name}_pose"] = scene[name].data.root_pose_w.torch[0]
    if rgb:
        obs["wrist_rgb"] = scene["wrist_camera"].data.output["rgb"][0, ..., :3]
    return obs


def pen_metrics(scene):
    """Return privileged lift diagnostics; these are never policy inputs."""
    pose = scene["pen"].data.root_pose_w.torch[0].detach().cpu().numpy()
    forces = []
    for side in ("left", "right"):
        matrix = scene[f"{side}_contact"].data.force_matrix_w
        if matrix is None:
            raise RuntimeError("Filtered pen contact forces are not available")
        values = matrix.torch if hasattr(matrix, "torch") else matrix
        forces.append(float(torch.linalg.vector_norm(values, dim=-1).sum().cpu()))
    return {
        "clearance": np.asarray(lowest_point(pose, scene.pen_local_bounds) - SURFACE_Z, np.float32),
        "finger_forces": np.array(forces, np.float32),
        "vertical_speed": np.asarray(scene["pen"].data.root_vel_w.torch[0, 2].cpu(), np.float32),
    }


def reset_task(sim, scene, initial, args, rng):
    """Reset robot, randomize pen XY/yaw, then settle before a new demonstration."""
    import copy
    state = copy.deepcopy(initial)
    if getattr(args, "task", "cube") == "pen_lift":
        pose = state["rigid_object"]["pen"]["root_pose"]
        pose[0, :3] = [args.pen_x + rng.uniform(-args.position_jitter, args.position_jitter),
                       args.pen_y + rng.uniform(-args.position_jitter, args.position_jitter), 0.006]
        yaw = args.pen_yaw + rng.uniform(-args.yaw_jitter, args.yaw_jitter)
        pose[0, 3:] = [0, 0, np.sin(yaw / 2), np.cos(yaw / 2)]
        state["rigid_object"]["pen"]["root_velocity"][:] = 0
    restore_state(sim, scene, state)
    ids = [scene["robot"].joint_names.index(name) for name in JOINT_NAMES]
    action = state["articulation"]["robot"]["joint_position"][0, ids]
    for _ in range(10):
        apply_action(scene, action, ids)
        step_world(sim, scene, args)


def restore_state(sim, scene, state):
    """Restore a complete scene state; tensor poses use XYZW quaternions."""
    def tensors(tree):
        return {key: tensors(value) if isinstance(value, dict)
                else torch.as_tensor(value, device=scene.device) for key, value in tree.items()}
    scene.reset()
    scene.reset_to(tensors(state))
    sim.forward()
    sim.render()
    scene.update(0.0)
