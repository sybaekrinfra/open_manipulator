"""Refresh PhysX/Fabric rendering while preserving the measured display pose."""


def update_mirror_pose(sim, scene, robot, positions, zero_velocity):
    import torch
    import warp as wp

    # Torch and Warp may use different CUDA streams for this installed backend.
    if positions.is_cuda:
        torch.cuda.synchronize(positions.device)
    robot.set_joint_position_target_index(target=positions)
    robot.set_joint_velocity_target_index(target=zero_velocity)
    robot.write_joint_state_to_sim_index(position=positions, velocity=zero_velocity)
    wp.synchronize()
    scene.write_data_to_sim()
    # forward() updates numeric link poses but does not advance Fabric's render
    # generation in Isaac Sim 6. A local tick is needed to refresh the visible mesh.
    sim.step(render=False)
    scene.update(sim.get_physics_dt())
    # Discard virtual dynamics: the displayed joints must match the physical input.
    robot.write_joint_state_to_sim_index(position=positions, velocity=zero_velocity)
    wp.synchronize()
    sim.forward()
