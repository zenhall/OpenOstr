#!/usr/bin/env bash
# Compile and run the firmware's host test: wire format, the pendulum's and the
# biped's protection state machines, the servo packets and the gyro-bias search, no board attached. Needs nothing but a C++17 compiler; PlatformIO
# and the ESP32 toolchain are only needed to build the real firmware image.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")/.." && pwd)"
OUT_DIR="${TMPDIR:-/tmp}/ostrbot-firmware-test"
mkdir -p "${OUT_DIR}"

# The golden vectors must match the current Python wire format.
python3 "${REPO_ROOT}/scripts/gen_protocol_golden.py" --check

CXX="${CXX:-c++}"
"${CXX}" -std=c++17 -O1 -Wall -Wextra -Werror \
    -I "${REPO_ROOT}/firmware/src" \
    -I "${REPO_ROOT}/firmware/test/native" \
    "${REPO_ROOT}/firmware/src/protocol.cpp" \
    "${REPO_ROOT}/firmware/src/safety.cpp" \
    "${REPO_ROOT}/firmware/src/biped_safety.cpp" \
    "${REPO_ROOT}/firmware/src/gyro_bias.cpp" \
    "${REPO_ROOT}/firmware/src/em3.cpp" \
    "${REPO_ROOT}/firmware/test/native/test_firmware.cpp" \
    -o "${OUT_DIR}/test_firmware"

"${OUT_DIR}/test_firmware"
