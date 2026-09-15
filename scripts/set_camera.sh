#!/bin/bash
source /opt/ros/jazzy/setup.bash
source ~/gello_env.sh
ros2 param set /camera/wrist depth_module.enable_auto_exposure false
ros2 param set /camera/wrist depth_module.exposure 12000
ros2 param set /camera/wrist depth_module.enable_auto_white_balance true
ros2 param set /camera/third depth_module.enable_auto_exposure false
ros2 param set /camera/third depth_module.exposure 9000
ros2 param set /camera/third depth_module.enable_auto_white_balance true
