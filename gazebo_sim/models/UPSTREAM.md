# Gazebo Sim Waffle Pi resources

This directory vendors the official ROBOTIS TurtleBot3 Waffle Pi model in Gazebo Sim SDF 1.8 form and its referenced STL meshes. The Waffle Pi model is preserved by name, dimensions, collision geometry, sensor set and differential-drive plugin.

- `ROBOTIS-GIT/turtlebot3_simulations`, commit `9be186fb03d84ed4f293e5c0db71d8c05bbc91f3`, `turtlebot3_gazebo/models/turtlebot3_waffle_pi/model.sdf` and `model.config`.
- `ROBOTIS-GIT/turtlebot3`, commit `c5b08c4e58327617071a9438c8dca7d289fe480a`, `turtlebot3_description/meshes/{bases/waffle_pi_base.stl,sensors/lds.stl,wheels/left_tire.stl,wheels/right_tire.stl}`.
- The upstream `model://turtlebot3_common/...` URIs resolve through the matching `turtlebot3_common` directory in this model database.
- Upstream license: [Apache License 2.0](LICENSE.turtlebot3).

The SDF and STL file bytes are unmodified from the listed commits. `gazebo_sim.world.source_digest` validates the Waffle Pi model name, both wheel joints, base joint, GPU LiDAR, IMU, camera and all referenced mesh files before Gazebo startup. The training manifest fingerprints the SDF and all vendored meshes.
