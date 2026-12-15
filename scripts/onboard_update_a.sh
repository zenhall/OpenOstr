#!/usr/bin/env bash
# Swap policy A (walking) on the robot over WiFi in one go: re-export the weights (B and C stay what
# firmware/onboard/md_policies.json names, byte for byte: the int8 calibration logs are pinned in
# firmware/onboard/md_calib_logs.txt), re-export the compiled calibration for the new A's id, build
# the on-board firmware, upload it over WiFi (OTA) and report the running build afterwards.
#
#   source scripts/dev_env.sh
#   scripts/onboard_update_a.sh runs/md_v14/<tag>/policy_N.npz              # robot on WiFi, servos powered
#   scripts/onboard_update_a.sh runs/md_v14/<tag>/policy_N.npz --bench      # servos unpowered (health check waives them)
#   scripts/onboard_update_a.sh ... --host 192.168.1.23                     # without mDNS
#   scripts/onboard_update_a.sh ... --no-ota                                # build only (then flash over USB)
#   scripts/onboard_update_a.sh ... --env biped_onboard                     # the old ESP32-S3 DevKitC + URT-2
#
# The env defaults to biped_onboard_ostr, the robot's own controller board v1 (docs/hardware/ostr-board/firmware-port.md).
# ostrbot_wifi.py ota refuses an image built for the other board.
#
# The robot must be disarmed, not running, not saving a log, and no USB host talking to it (the board refuses OTA
# otherwise). docs/results/2026-11-30-wifi-firmware.md has the recovery path if the new image does not come up.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
[ $# -ge 1 ] || { sed -n '2,19p' "$0"; exit 2; }
A="$1"; shift
BENCH=""; HOST=(); OTA=1; ENV=biped_onboard_ostr
while [ $# -gt 0 ]; do
  case "$1" in
    --bench) BENCH="--bench" ;;
    --host) HOST=(--host "$2"); shift ;;
    --no-ota) OTA=0 ;;
    --env) ENV="$2"; shift ;;
    *) echo "unknown option $1"; exit 2 ;;
  esac
  shift
done
PY="${PYTHON:-$ROOT/.venv/bin/python}"
PIO="${PIO:-$HOME/.platformio/penv/bin/pio}"
export OPENBLAS_NUM_THREADS=1 PYTHONPATH="$ROOT" PATH="$ROOT/.venv/bin:$PATH"   # the native tests call `python`
# The IMU mount is the board's: the controller board v1 carries the chip in another orientation than the DevKitC rig
# (configs/robot_v13_imu_ostr.yaml). Exporting the DevKitC mount into an *_ostr image makes the upright robot read
# ~90 deg of tilt and every run is refused at preflight (2026-12-11).
case "$ENV" in
  biped_onboard) IMU=configs/robot_v13_imu.yaml ;;
  biped_onboard_ostr) IMU=configs/robot_v13_imu_ostr.yaml ;;
  *) echo "--env must be biped_onboard or biped_onboard_ostr"; exit 2 ;;
esac
"$PY" scripts/export_md_onboard.py --a "$A"
"$PY" scripts/export_md_autostart.py --policy "$A" --imu "$IMU"
scripts/test_md_onboard_native.sh "$A" \
  "$("$PY" -c 'import json;print(json.load(open("firmware/onboard/md_policies.json"))["B"]["source"])')" \
  "$("$PY" -c 'import json;print(json.load(open("firmware/onboard/md_policies.json"))["C"]["source"])')" | tail -2
bash scripts/test_md_autowalk_native.sh
"$PIO" run -d firmware -e "$ENV" | tail -3
BIN="${PLATFORMIO_BUILD_DIR:-$ROOT/firmware/.pio/build}/$ENV/firmware.bin"
[ -f "$BIN" ] || { echo "no $BIN"; exit 1; }
if [ "$OTA" = 1 ]; then
  # ${HOST[@]+...}: macOS ships bash 3.2, where an empty array under `set -u` is an "unbound variable".
  "$PY" scripts/ostrbot_wifi.py ${HOST[@]+"${HOST[@]}"} ota "$BIN" $BENCH
else
  echo "built $BIN (not uploaded; over USB: $PIO run -d firmware -e $ENV -t upload)"
fi
