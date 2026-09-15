#!/bin/bash
source /opt/ros/jazzy/setup.bash
source ~/gello_env.sh
ros2 launch realsense2_camera rs_launch.py \
  camera_name:=third serial_no:=_260322274417 \
  enable_color:=true enable_depth:=false \
  rgb_camera.color_profile:=848x480x30 &
sleep 3
ros2 launch realsense2_camera rs_launch.py \
  camera_name:=wrist serial_no:=_260322271534 \
  enable_color:=true enable_depth:=false \
  rgb_camera.color_profile:=848x480x30 &
sleep 8
echo "cameras up (domain 42)"
