#!/usr/bin/env bash
set -euo pipefail
STAMP="$(date +%Y%m%d_%H%M%S)"
OUT="/recordings/drone_flight_${STAMP}"
docker rm -f drone_bag_rec >/dev/null 2>&1 || true
docker run -d --name drone_bag_rec \
  -u "$(id -u):$(id -g)" \
  --network host --ipc host \
  --stop-signal SIGINT --stop-timeout 15 \
  -v /home/emil/recordings:/recordings \
  -v /home/emil/repos/airy_slam/docker/cyclonedds.xml:/etc/cyclonedds.xml:ro \
  -e ROS_DOMAIN_ID=42 \
  -e RMW_IMPLEMENTATION=rmw_cyclonedds_cpp \
  -e CYCLONEDDS_URI=file:///etc/cyclonedds.xml \
  --entrypoint bash airy-slam/airy-driver:jazzy \
  -c "source /opt/ros/jazzy/setup.bash && exec ros2 bag record -s mcap --storage-preset-profile zstd_fast -o ${OUT} --topics \
      /airy/points /airy/imu \
      /slam/odom /slam/keyposes \
      /px4/odom /px4/range /px4/gps /px4/rc /px4/status \
      /tf /tf_static"
echo "RECORDING_TO=/home/emil/recordings/drone_flight_${STAMP}"
