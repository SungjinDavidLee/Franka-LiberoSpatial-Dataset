#!/bin/bash
# 실행 모드: OpenVLA velocity streaming
source /opt/ros/jazzy/setup.bash
source ~/franka_ros2_ws/install/setup.bash
ros2 control set_controller_state gravity_compensation_example_controller inactive 2>/dev/null
ros2 control unload_controller gravity_compensation_example_controller 2>/dev/null
ros2 control load_controller --set-state active openvla_cartesian_velocity_controller
ros2 control list_controllers
