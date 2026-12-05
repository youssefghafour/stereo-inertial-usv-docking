#!/usr/bin/env bash
# Fetch upstream projects separately; never add their source/assets to this repository.
set -euo pipefail
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
WORKSPACE=${USV_WORKSPACE:-$(cd "$ROOT/../.." && pwd)}
CACHE=${USV_MODEL_CACHE:-"$HOME/.cache/usv-docking"}
mkdir -p "$WORKSPACE/reference" "$WORKSPACE/src" "$CACHE"
fetch() {
    local url=$1 dest=$2 revision=$3
    if [[ ! -d "$dest/.git" ]]; then
        [[ ! -e "$dest" ]] || { echo "Preserving existing non-Git directory: $dest" >&2; exit 1; }
        git clone "$url" "$dest"
        git -C "$dest" checkout --detach "$revision"
    fi
    [[ $(git -C "$dest" rev-parse HEAD) == "$revision" ]] || {
        echo "Preserving different revision at $dest; use a new workspace." >&2; exit 1; }
}
patch_once() {
    local directory=$1 patch=$2
    if patch --batch --silent --reverse --dry-run -p1 -d "$directory" < "$patch" 2>/dev/null; then return; fi
    patch --batch --forward --dry-run -p1 -d "$directory" < "$patch"
    patch --batch --forward -p1 -d "$directory" < "$patch"
}
fetch https://github.com/patrykcieslak/stonefish.git "$WORKSPACE/reference/stonefish" b21eb8e194c570ff2f61e91aeffb38d73dc25f42
# Normalise upstream mixed CRLF/LF in patch targets; no semantic source changes.
python3 - "$WORKSPACE/reference/stonefish" "$ROOT/patches/stonefish_integration.patch" <<'PY_LF'
from pathlib import Path
import sys,re
for rel in re.findall(r'^--- a/(.*)$',Path(sys.argv[2]).read_text(),re.M):
    p=Path(sys.argv[1])/rel;p.write_bytes(p.read_bytes().replace(b'\r\n',b'\n'))
PY_LF
patch_once "$WORKSPACE/reference/stonefish" "$ROOT/patches/stonefish_integration.patch"
fetch https://github.com/patrykcieslak/stonefish_ros2.git "$WORKSPACE/src/stonefish_ros2" 6646e7ac25eed982f37f807abc7b545dbd2d6648
patch_once "$WORKSPACE/src/stonefish_ros2" "$ROOT/patches/ros_bridge_integration.patch"
fetch https://github.com/Sub-Horizon-NTNU/usv_simulator.git "$WORKSPACE/reference/usv_simulator" c6d9c81eaa4b39ecd2dd8cdc4f27f2110f631adc
if [[ ! -e "$ROOT/data/vehicle_assets" ]]; then
    mkdir -p "$ROOT/data/vehicle_assets"
    for part in drones materials meshes textures; do
        cp -a "$WORKSPACE/reference/usv_simulator/src/usv_simulator/data/$part" "$ROOT/data/vehicle_assets/"
    done
fi
patch_once "$ROOT/data/vehicle_assets" "$ROOT/patches/vehicle_compatibility.patch"
fetch https://github.com/lojzezust/WaSR-T.git "$CACHE/WaSR-T" 1b5360af20408e09bbf0116a0029f7e0c0800e7c
patch_once "$CACHE/WaSR-T" "$ROOT/patches/water_model_compatibility.patch"
WEIGHTS="$CACHE/wasrt_mobile_mastr1325.pth"
SHA=5290342af2aed0f42cf8f5c1ae3bda002342768fe0193ab18453ddeac635bbb6
if [[ ! -s "$WEIGHTS" ]]; then
    curl --fail --location --retry 2 https://github.com/lojzezust/WaSR-T/releases/download/weights-mobile/wasrt_mobile_mastr1325.pth -o "$WEIGHTS.partial"
    printf '%s  %s\n' "$SHA" "$WEIGHTS.partial" | sha256sum --check -
    mv "$WEIGHTS.partial" "$WEIGHTS"
fi
printf '%s  %s\n' "$SHA" "$WEIGHTS" | sha256sum --check -
if [[ ! -x "$CACHE/venv/bin/python" ]]; then
    /usr/bin/python3 -m venv --system-site-packages "$CACHE/venv"
fi
"$CACHE/venv/bin/python" -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cpu
"$CACHE/venv/bin/python" -m pip install -r "$ROOT/config/vessel_semantic_requirements.txt"
echo 'Dependencies fetched separately. Add your post-detector checkpoint, then run scripts/build.sh.'
