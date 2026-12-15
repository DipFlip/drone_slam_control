#!/usr/bin/env bash
set -euo pipefail
docker stop -t 15 drone_bag_rec >/dev/null 2>&1 || true
docker rm -f drone_bag_rec >/dev/null 2>&1 || true
LATEST="$(ls -td /home/emil/recordings/drone_flight_* 2>/dev/null | head -n 1 || true)"
echo "STOPPED_BAG=${LATEST}"
if [[ -n "${LATEST}" ]]; then
  du -sh "${LATEST}"
  docker exec airy_slam-airy_driver-1 bash -c "source /opt/ros/jazzy/setup.bash && ros2 bag info /recordings/$(basename ${LATEST})" 2>/dev/null || \
    docker run --rm -v /home/emil/recordings:/recordings --entrypoint bash airy-slam/airy-driver:jazzy -c "source /opt/ros/jazzy/setup.bash && ros2 bag info /recordings/$(basename ${LATEST})"
fi
