#!/usr/bin/env bash
set -eo pipefail

FOAM_BASHRC="$1"
WINDOWS_WORKSPACE="$2"
CASE_DIR="$(wslpath -u "$WINDOWS_WORKSPACE")"
RUNNER_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REQUEST_FILE="$CASE_DIR/openfoam_request.json"

if [[ ! "$FOAM_BASHRC" = /* || ! -f "$FOAM_BASHRC" ]]; then
    echo "Configured OpenFOAM bashrc is not an existing absolute Linux path." >&2
    exit 2
fi
if [[ ! -d "$CASE_DIR" || ! -f "$CASE_DIR/input_mesh.msh" ]]; then
    echo "The staged Gmsh fluid mesh is missing from the operation workspace." >&2
    exit 2
fi

cat > "$REQUEST_FILE"
source "$FOAM_BASHRC"

case "${WM_PROJECT_VERSION%%.*}" in
    11|12|13|14) ;;
    *) echo "Unsupported OpenFOAM Foundation release '${WM_PROJECT_VERSION:-unknown}'; expected 11, 12, 13, or 14." >&2; exit 2 ;;
esac

for required_command in gmshToFoam transformPoints checkMesh simpleFoam python3; do
    if ! command -v "$required_command" >/dev/null 2>&1; then
        echo "Required OpenFOAM command '$required_command' is unavailable after sourcing the configured bashrc." >&2
        exit 2
    fi
done

cd "$CASE_DIR"
python3 "$RUNNER_DIR/openfoam_case.py" build "$CASE_DIR" "$REQUEST_FILE"
gmshToFoam input_mesh.msh > gmshToFoam.log 2>&1
transformPoints 'scale=(0.001 0.001 0.001)' > transformPoints.log 2>&1
python3 "$RUNNER_DIR/openfoam_case.py" check-patches "$CASE_DIR/constant/polyMesh/boundary"
# kOmegaSST wall functions require the plate patch type to be wall (gmshToFoam sets it to patch)
sed -i '/^[[:space:]]*plate[[:space:]]*$/,/^[[:space:]]*}[[:space:]]*$/ s/type[[:space:]]\{1,\}patch;/type wall;/' "$CASE_DIR/constant/polyMesh/boundary"
checkMesh > checkMesh.log 2>&1
simpleFoam > simpleFoam.log 2>&1
python3 "$RUNNER_DIR/openfoam_case.py" finalize "$CASE_DIR" "$REQUEST_FILE" "$WM_PROJECT_VERSION"

rm -f "$CASE_DIR/input_mesh.msh" "$REQUEST_FILE"
