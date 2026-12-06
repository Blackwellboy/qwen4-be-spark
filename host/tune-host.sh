#!/usr/bin/env bash
# Recommended host setting for serving on a DGX Spark (needs sudo; shows what it runs; reversible).
# The GPU's memory is ordinary system RAM on a Spark, so the kernel's background page compactor moving pages
# shows up as multi-second stalls under load. Undo:
#   sudo sysctl -w vm.compaction_proactiveness=20 && sudo rm /etc/sysctl.d/90-no-proactive-compaction.conf
set -euo pipefail
echo "now: vm.compaction_proactiveness=$(cat /proc/sys/vm/compaction_proactiveness) (want 0)"
CMD='echo "vm.compaction_proactiveness = 0" > /etc/sysctl.d/90-no-proactive-compaction.conf && sysctl -q vm.compaction_proactiveness=0'
echo "will run: sudo bash -c '$CMD'"; read -rp "Proceed? [y/N] " a; [[ "${a:-N}" =~ ^[Yy]$ ]] || exit 0
sudo bash -c "$CMD"; echo "done: $(cat /proc/sys/vm/compaction_proactiveness)"
