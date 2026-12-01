#!/usr/bin/env bash
# Fedora Linux system & Python environment setup for TI AWR1843BOOST (+ optional DCA1000EVM).
# Usage:
#   ./setup_fedora.sh
#   ./setup_fedora.sh --configure-dca1000-nic <interface_name>

set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TARGET_USER="${SUDO_USER:-$USER}"
DCA_IFACE=""

while [[ $# -gt 0 ]]; do
    case "$1" in
        --configure-dca1000-nic)
            if [[ $# -lt 2 ]]; then
                echo "Error: --configure-dca1000-nic requires a network interface name (e.g. enp3s0)." >&2
                exit 1
            fi
            DCA_IFACE="$2"
            shift 2
            ;;
        -h|--help)
            echo "Usage: $0 [--configure-dca1000-nic <iface>]"
            exit 0
            ;;
        *)
            echo "Unknown option: $1" >&2
            exit 1
            ;;
    esac
done

echo "=== TI AWR1843BOOST Indoor Motion Recognition - Fedora Setup ==="
echo "Project directory : ${PROJECT_DIR}"
echo "Target user       : ${TARGET_USER}"
echo ""

# 1. Add user to dialout and lock groups for rootless /dev/ttyACM* serial access
echo "[1/5] Adding '${TARGET_USER}' to dialout and lock groups..."
sudo usermod -aG dialout,lock "${TARGET_USER}"

# 2. Install udev rules for TI XDS110 (AWR1843BOOST) and FTDI (DCA1000EVM)
UDEV_RULE_FILE="/etc/udev/rules.d/99-ti-awr1843boost.rules"
echo "[2/5] Installing udev rules to ${UDEV_RULE_FILE}..."
sudo tee "${UDEV_RULE_FILE}" >/dev/null <<'EOF'
# Texas Instruments XDS110 (AWR1843BOOST USB-UART CLI + Data ports)
# Default ports: /dev/ttyACM0 (115200 baud CLI) and /dev/ttyACM1 (921600 baud Data)
SUBSYSTEM=="tty", ATTRS{idVendor}=="0451", ATTRS{idProduct}=="bef3", MODE="0666", GROUP="dialout", TAG+="uaccess"
SUBSYSTEM=="tty", ATTRS{idVendor}=="0451", ATTRS{idProduct}=="bef4", MODE="0666", GROUP="dialout", TAG+="uaccess"

# Stable interface symlinks for TI XDS110 dual CDC ACM ports
SUBSYSTEM=="tty", ATTRS{idVendor}=="0451", ATTRS{idProduct}=="bef3", ENV{ID_USB_INTERFACE_NUM}=="00", SYMLINK+="awr1843_cli"
SUBSYSTEM=="tty", ATTRS{idVendor}=="0451", ATTRS{idProduct}=="bef3", ENV{ID_USB_INTERFACE_NUM}=="03", SYMLINK+="awr1843_data"

# USB raw device access for XDS110 DFU / JTAG
SUBSYSTEM=="usb", ATTRS{idVendor}=="0451", ATTRS{idProduct}=="bef3", MODE="0666", GROUP="dialout", TAG+="uaccess"
SUBSYSTEM=="usb", ATTRS{idVendor}=="0451", ATTRS{idProduct}=="bef4", MODE="0666", GROUP="dialout", TAG+="uaccess"

# FTDI FT2232H on TI DCA1000EVM (FPGA SPI/config over USB)
SUBSYSTEM=="usb", ATTRS{idVendor}=="0403", ATTRS{idProduct}=="6010", MODE="0666", GROUP="dialout", TAG+="uaccess"
EOF

sudo udevadm control --reload-rules
sudo udevadm trigger

# 3. Configure firewalld for DCA1000EVM UDP stream (port 4098/udp)
echo "[3/5] Checking firewalld for DCA1000EVM UDP port 4098..."
if command -v firewall-cmd >/dev/null 2>&1 && systemctl is-active --quiet firewalld; then
    sudo firewall-cmd --permanent --add-port=4098/udp
    sudo firewall-cmd --reload
    echo "Opened UDP port 4098 in firewalld."
else
    echo "firewalld is not active or not installed; skipping firewall-cmd."
    echo "If enabled later, run: sudo firewall-cmd --permanent --add-port=4098/udp && sudo firewall-cmd --reload"
fi

# 4. DCA1000EVM Static IP configuration (192.168.33.30/24 host <-> 192.168.33.180 FPGA)
echo "[4/5] DCA1000EVM Ethernet instructions:"
if [[ -n "${DCA_IFACE}" ]]; then
    if command -v nmcli >/dev/null 2>&1; then
        CONN_NAME="dca1000-${DCA_IFACE}"
        echo "Configuring NetworkManager connection '${CONN_NAME}' on ${DCA_IFACE} (192.168.33.30/24)..."
        if nmcli connection show "${CONN_NAME}" >/dev/null 2>&1; then
            sudo nmcli connection modify "${CONN_NAME}" ipv4.method manual ipv4.addresses 192.168.33.30/24
        else
            sudo nmcli connection add type ethernet ifname "${DCA_IFACE}" con-name "${CONN_NAME}" ipv4.method manual ipv4.addresses 192.168.33.30/24
        fi
        sudo nmcli connection up "${CONN_NAME}"
    else
        echo "nmcli not found; please assign 192.168.33.30/24 to ${DCA_IFACE} manually."
    fi
else
    cat <<'EOF'
  If using a DCA1000EVM capture card over Gigabit Ethernet, assign a static IP on your
  dedicated Ethernet interface (replace <IFACE>, e.g., enp3s0, found via 'nmcli device status'):
    sudo nmcli connection add type ethernet ifname <IFACE> con-name dca1000 \
      ipv4.method manual ipv4.addresses 192.168.33.30/24
    sudo nmcli connection up dca1000
  Verify link & UDP stream on 192.168.33.30:4098 (DCA1000EVM FPGA IP is 192.168.33.180).
EOF
fi

# 5. Python virtual environment setup
echo "[5/5] Setting up Python virtual environment in ${PROJECT_DIR}/.venv..."
if [[ ! -d "${PROJECT_DIR}/.venv" ]]; then
    python3 -m venv "${PROJECT_DIR}/.venv"
fi
"${PROJECT_DIR}/.venv/bin/python" -m pip install --upgrade pip
"${PROJECT_DIR}/.venv/bin/pip" install -r "${PROJECT_DIR}/requirements.txt"

echo ""
echo "=== Setup complete ==="
echo "Note: Log out and back in (or run 'newgrp dialout') for group membership to take effect."
echo "Run simulator dashboard: ${PROJECT_DIR}/.venv/bin/uvicorn src.app.server:app --host 0.0.0.0 --port 8000"
