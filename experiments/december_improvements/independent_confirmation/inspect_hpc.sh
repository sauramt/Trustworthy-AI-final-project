#!/bin/bash
# Read-only login-node inspection. Invoke over the authenticated shared SSH link.
set -euo pipefail
hostname
id -un
squeue -u "$USER" -o '%.18i %.12P %.25j %.8T %.10M %.6D %R'
sinfo -N -n cmpt046 -o '%N %T %C %G'
scontrol show node cmpt046
df -h "$HOME" /tmp
quota -s 2>/dev/null || true
for dir in "$HOME"/tai_december* "$HOME"/tai_independent_confirmation*; do
    [ ! -e "$dir" ] || du -sh "$dir"
done
if [ -f "$HOME/tai_independent_confirmation_20261202/SUBMITTED_WORKDIR" ]; then
    echo 'Existing independent confirmation pointer: inspect rather than submit again.'
    cat "$HOME/tai_independent_confirmation_20261202/SUBMITTED_WORKDIR"
fi
