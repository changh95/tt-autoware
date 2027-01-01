#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# setup_evo_x3_host.sh - One-time host bringup for GMKtec EVO-X3 (AMD Ryzen AI Max+ 395 / Strix Halo)
# + BOS Eagle-N A0 (BlackholePlus, PCIe [16c3:abcd]) over Peladn S-2 OCuLink.
#
# Configures:
#   1. Host packages (dkms, git-lfs, picocom, rasdaemon, build-essential, linux-headers)
#   2. Docker group membership for the target user
#   3. GRUB kernel cmdline for OCuLink PCIe stability & 1 GiB hugepages (NEVER adds pci=noats)
#   4. systemd mount unit for /dev/hugepages-1G (2 x 1 GiB pages, mode=1777)
#   5. bos-kmd 2.3.0 DKMS build with Linux 7.0 Makefile patch (ccflags-y += -DBLACKHOLEPLUS) & udev rule
#
# Usage:
#   sudo bash host/setup_evo_x3_host.sh [--user USER] [--bos-kmd-dir DIR] [--skip-grub]
set -euo pipefail

if [[ "$EUID" -ne 0 ]]; then
  echo "ERROR: Please run with sudo: sudo bash $0" >&2
  exit 1
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OPTION_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
KMD_PATCH="$OPTION_DIR/patches/bos-kmd-blackholeplus-makefile.patch"

TARGET_USER="${SUDO_USER:-$(logname 2>/dev/null || echo hyunggi)}"
KMD_DIR=""
SKIP_GRUB=0
HUGEPAGES_COUNT=2
HUGEPAGES_MOUNT="/dev/hugepages-1G"
GRUB_FILE="/etc/default/grub"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --user)         TARGET_USER="${2:?}"; shift 2 ;;
    --bos-kmd-dir)  KMD_DIR="${2:?}"; shift 2 ;;
    --hugepages)    HUGEPAGES_COUNT="${2:?}"; shift 2 ;;
    --skip-grub)    SKIP_GRUB=1; shift ;;
    -h|--help)      sed -n '2,/^set -euo/p' "$0" | sed '$d' | sed 's/^# \{0,1\}//'; exit 0 ;;
    *)              echo "ERROR: Unknown option: $1" >&2; exit 2 ;;
  esac
done

USER_HOME="$(getent passwd "$TARGET_USER" | cut -d: -f6 || echo "/home/$TARGET_USER")"
if [[ -z "$KMD_DIR" ]]; then
  for cand in \
    "$USER_HOME/experiments/BOS/bos-kmd" \
    "$USER_HOME/BOS/bos-kmd" \
    "/opt/bos/bos-kmd"; do
    if [[ -d "$cand" ]]; then
      KMD_DIR="$cand"
      break
    fi
  done
fi

echo "=== [1/5] Installing host packages (dkms, git-lfs, picocom, rasdaemon, kernel headers) ==="
apt-get update
apt-get install -y dkms git-lfs picocom rasdaemon build-essential "linux-headers-$(uname -r)" || \
  apt-get install -y dkms git-lfs picocom rasdaemon build-essential
systemctl enable --now rasdaemon || true

echo "=== [2/5] Adding user '$TARGET_USER' to 'docker' group ==="
if getent group docker >/dev/null 2>&1; then
  USER_GROUPS="$(id -nG "$TARGET_USER")"
  if grep -qw docker <<<"$USER_GROUPS"; then
    echo "User '$TARGET_USER' is already in 'docker' group."
  else
    usermod -aG docker "$TARGET_USER"
    echo "Added '$TARGET_USER' to 'docker' group (takes effect after relogin/reboot)."
  fi
else
  echo "WARN: 'docker' group not found yet; install Docker Engine first and re-run usermod -aG docker $TARGET_USER."
fi

echo "=== [3/5] Configuring OCuLink stability & 1 GiB hugepages in $GRUB_FILE ==="
if [[ "$SKIP_GRUB" -eq 1 ]]; then
  echo "Skipped (--skip-grub)."
else
  DESIRED_CMDLINE="quiet splash amd_iommu=off pcie_port_pm=off pcie_aspm.policy=performance pcie_ports=native hugepagesz=1G hugepages=${HUGEPAGES_COUNT}"

  if grep -q "pci=noats" "$GRUB_FILE"; then
    echo "ERROR: Found forbidden 'pci=noats' in $GRUB_FILE! Remove it manually before continuing." >&2
    exit 1
  fi

  if [[ ! -f "${GRUB_FILE}.bak.pre-bos-evo-x3" ]]; then
    cp -a "$GRUB_FILE" "${GRUB_FILE}.bak.pre-bos-evo-x3"
    echo "Backed up $GRUB_FILE -> ${GRUB_FILE}.bak.pre-bos-evo-x3"
  fi

  if grep -q "^GRUB_CMDLINE_LINUX_DEFAULT=\"${DESIRED_CMDLINE}\"$" "$GRUB_FILE"; then
    echo "GRUB_CMDLINE_LINUX_DEFAULT already matches desired EVO-X3 + BOS A0 flags."
  else
    python3 - "$GRUB_FILE" "$DESIRED_CMDLINE" <<'PY'
import pathlib, re, sys
path = pathlib.Path(sys.argv[1])
desired = sys.argv[2]
text = path.read_text()
new_line = f'GRUB_CMDLINE_LINUX_DEFAULT="{desired}"'
new_text, n = re.subn(r'^GRUB_CMDLINE_LINUX_DEFAULT=.*$', new_line, text, count=1, flags=re.M)
assert n == 1, f"Expected 1 GRUB_CMDLINE_LINUX_DEFAULT line, found {n}"
assert "pci=noats" not in new_text
path.write_text(new_text)
PY
    echo "Updated $GRUB_FILE:"
    grep "^GRUB_CMDLINE_LINUX_DEFAULT=" "$GRUB_FILE"
    update-grub
  fi
fi

echo "=== [4/5] Configuring $HUGEPAGES_MOUNT via systemd mount unit ==="
mkdir -p "$HUGEPAGES_MOUNT"
SYSTEMD_UNIT_NAME='dev-hugepages\x2d1G.mount'
SYSTEMD_UNIT_PATH="/etc/systemd/system/${SYSTEMD_UNIT_NAME}"
cat > "$SYSTEMD_UNIT_PATH" <<'UNIT'
[Unit]
Description=1GB Huge Pages File System
Documentation=https://www.kernel.org/doc/Documentation/vm/hugetlbpage.txt
DefaultDependencies=no
Before=sysinit.target
ConditionPathExists=/sys/kernel/mm/hugepages
ConditionCapability=CAP_SYS_ADMIN
ConditionVirtualization=!private-users

[Install]
WantedBy=sysinit.target

[Mount]
What=hugetlbfs
Where=/dev/hugepages-1G
Type=hugetlbfs
Options=pagesize=1G,mode=1777
UNIT

if [[ -w /sys/kernel/mm/hugepages/hugepages-1048576kB/nr_hugepages ]]; then
  echo "$HUGEPAGES_COUNT" > /sys/kernel/mm/hugepages/hugepages-1048576kB/nr_hugepages || true
fi
systemctl daemon-reload
systemctl enable --now "$SYSTEMD_UNIT_NAME" || true

echo "=== [5/5] Installing bos-kmd via DKMS & udev rule ==="
if [[ -z "$KMD_DIR" || ! -d "$KMD_DIR" ]]; then
  echo "WARN: bos-kmd directory not found. Clone it first:"
  echo "  git clone https://github.com/bos-semi-release/bos-kmd \"$USER_HOME/experiments/BOS/bos-kmd\""
  echo "Then re-run: sudo bash $0 --bos-kmd-dir \"$USER_HOME/experiments/BOS/bos-kmd\" --skip-grub"
else
  # Apply Linux 7.0 Makefile patch (EXTRA_CFLAGS -> ccflags-y) if needed
  if ! grep -q "^ccflags-y += -DBLACKHOLEPLUS" "$KMD_DIR/Makefile"; then
    if [[ -f "$KMD_PATCH" ]]; then
      echo "Applying $KMD_PATCH to $KMD_DIR/Makefile ..."
      git -C "$KMD_DIR" apply "$KMD_PATCH" || patch -d "$KMD_DIR" -p1 < "$KMD_PATCH"
    fi
  fi
  grep -q "^ccflags-y += -DBLACKHOLEPLUS" "$KMD_DIR/Makefile" || {
    echo "ERROR: $KMD_DIR/Makefile is missing 'ccflags-y += -DBLACKHOLEPLUS'!" >&2
    exit 1
  }

  KMD_VERSION="$("$KMD_DIR/tools/current-version" 2>/dev/null || echo 2.3.0)"
  cd "$KMD_DIR"
  make clean >/dev/null 2>&1 || true
  if [[ -f "$KMD_DIR/udev-50-bos.rules" ]]; then
    cp -f "$KMD_DIR/udev-50-bos.rules" /etc/udev/rules.d/50-bos.rules
  else
    printf 'KERNEL=="bos*", MODE="0666"\n' > /etc/udev/rules.d/50-bos.rules
  fi
  udevadm control --reload-rules
  dkms remove -m bos -v "$KMD_VERSION" --all 2>/dev/null || true
  dkms add .
  dkms build -m bos -v "$KMD_VERSION"
  dkms install -m bos -v "$KMD_VERSION"
  modprobe bos
  udevadm trigger --subsystem-match=bos 2>/dev/null || true
fi

echo ""
echo "================ VERIFICATION ================"
echo "--- GRUB ---"
grep "^GRUB_CMDLINE_LINUX_DEFAULT=" "$GRUB_FILE" || true
echo "--- 1G Hugepages (expect $HUGEPAGES_COUNT after reboot) ---"
cat /sys/kernel/mm/hugepages/hugepages-1048576kB/nr_hugepages 2>/dev/null || true
mount | grep hugepages || true
echo "--- DKMS ---"
dkms status || true
echo "--- PCIe BOS Eagle-N A0 ([16c3:abcd], expect: Kernel driver in use: bos) ---"
lspci -nn -d 16c3:abcd -v 2>/dev/null || true
echo "--- /dev/bos ---"
ls -la /dev/bos/ 2>/dev/null || true
echo "=============================================="
echo "Done! Cold-boot (BOS Eagle-N A0 power ON first, then EVO-X3 power ON) so 1G hugepages & docker group take effect."
