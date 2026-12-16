#!/bin/bash
# Build the native checkpointing code, and the wheel that carries it, inside the builder container.
# Run it from the repository root.
#
# Usage: tools/docker-build.sh native [PYTHON_VERSION]      compile the C++ into the Python package
#        tools/docker-build.sh release [PYTHON_VERSION ...]  compile it once, then build one wheel per Python
#
# PYTHON_VERSION is 3.12 or 3.14. native uses 3.12 by default and release builds both.
#
# Run as root on a repository owned by another user, the script re-runs itself as a user with the
# owner's uid, so the build output belongs to that user. See tools/build.sh for the variables.
# The script shows the native build log (build/native/build.log) while it runs; NVRX_BUILD_QUIET=1 turns
# that off and NVRX_BUILD_VERBOSE=1 adds the debug output of poetry.
set -euo pipefail

command="${1:-native}"
shift || true
case "${command}" in
    native) versions=("${@:-3.12}") ;;
    release) versions=("${@:-3.12 3.14}") ;;
    *)
        echo "Unknown command ${command}; use native or release" >&2
        exit 2
        ;;
esac
# A single argument such as "3.12 3.14" is split into words.
read -r -a versions <<<"${versions[*]}"

extuid=$(stat -c %u .)
extgid=$(stat -c %g .)
if [ "$(id -u)" = 0 ] && [ "${extuid}" != 0 ]; then
    groupadd --gid "${extgid}" build 2>/dev/null || true
    useradd --uid "${extuid}" --gid "${extgid}" --no-create-home --home-dir /tmp/nvrx-build-home build 2>/dev/null || true
    exec setpriv --reuid "${extuid}" --regid "${extgid}" --clear-groups "$0" "${command}" "$@"
fi

# The cache folder of the host holds the home directory (pip and poetry caches), the vcpkg downloads and
# the libraries that vcpkg built.
if [ -d /cache ] && [ -w /cache ]; then
    export HOME=/cache/home
    export VCPKG_DOWNLOADS="${VCPKG_DOWNLOADS:-/cache/vcpkg-downloads}"
    export VCPKG_BINARY_SOURCES="${VCPKG_BINARY_SOURCES:-clear;files,/cache/vcpkg-binaries,readwrite}"
    # vcpkg stops when the downloads folder does not exist, so create both folders.
    mkdir -p "${VCPKG_DOWNLOADS}" /cache/vcpkg-binaries
else
    export HOME=/tmp/nvrx-build-home
fi
export VCPKG_MAX_CONCURRENCY="${VCPKG_MAX_CONCURRENCY:-$(nproc)}"
mkdir -p "${HOME}"
if ! git config --global --get-all safe.directory | grep -qxF "$(pwd)"; then
    git config --global --add safe.directory "$(pwd)"
fi

# The wheel build edits pyproject.toml (the version) and writes setup.py. Put both back when the script
# ends, including after an interrupt, so the repository does not keep the changes of an aborted build.
saved_pyproject=$(mktemp)
cp pyproject.toml "${saved_pyproject}"
had_setup_py=0
if [ -e setup.py ]; then had_setup_py=1; fi
tail_pid=""
restore_repository() {
    if [ -n "${tail_pid}" ]; then
        sleep 1
        kill "${tail_pid}" 2>/dev/null || true
    fi
    cp "${saved_pyproject}" pyproject.toml
    rm -f "${saved_pyproject}"
    if [ "${had_setup_py}" = 0 ]; then rm -f setup.py; fi
}
trap restore_repository EXIT

venv_of() {
    local venv="/opt/venv$1"
    if [ ! -x "${venv}/bin/python" ]; then
        echo "No Python $1 environment in this image (${venv})" >&2
        exit 1
    fi
    echo "${venv}"
}

# Follow the log of the native build while it runs.
if [ -z "${NVRX_BUILD_QUIET:-}" ]; then
    mkdir -p build/native
    rm -f build/native/build.log
    tail -n +1 -F build/native/build.log 2>/dev/null &
    tail_pid=$!
fi

# The extension uses the stable ABI, so one build serves every wheel.
native_venv=$(venv_of "${versions[0]}")
echo "=== Building the native code with Python ${versions[0]} ==="
"${native_venv}/bin/python" build.py native

if [ "${command}" = native ]; then
    ls -l src/nvidia_resiliency_ext/checkpointing/native/checkpoint*.so src/nvidia_resiliency_ext/checkpointing/native/checkpoint_server
    exit 0
fi

if [ -n "${CUDA_SUFFIX:-}" ]; then
    ver=$("${native_venv}/bin/poetry" version 2>/dev/null | awk '{print $2}')
    sed -i "s/^version = .*/version = \"${ver}+${CUDA_SUFFIX}\"/" pyproject.toml
    sed -i '/\[tool.poetry-dynamic-versioning\]/,/^\[/{s/^enable = true/enable = false/}' pyproject.toml
fi

for version in "${versions[@]}"; do
    venv=$(venv_of "${version}")
    echo "=== Building the wheel with Python ${version} ==="
    "${venv}/bin/poetry" env use "${venv}/bin/python"
    NVRX_BUILD_NATIVE=prebuilt "${venv}/bin/poetry" build -f wheel ${NVRX_BUILD_VERBOSE:+-vvv}
done

# Tag the wheels as manylinux. auditwheel finds the oldest glibc that the native code needs and
# writes that into the tag. It also fails when the code needs a library that the wheel lacks.
mkdir -p dist/repaired
for version in "${versions[@]}"; do
    venv=$(venv_of "${version}")
    for wheel in dist/*-cp"${version/./}"-*-linux_*.whl; do
        [ -e "${wheel}" ] || continue
        echo "=== Repairing ${wheel} ==="
        "${venv}/bin/auditwheel" repair -w dist/repaired "${wheel}"
        rm -f "${wheel}"
    done
done
mv dist/repaired/*.whl dist/ 2>/dev/null || true
rmdir dist/repaired

# Check that every wheel carries the native extension and the checkpoint server.
python3 - <<'PY'
import glob
import sys
import zipfile

wheels = sorted(glob.glob("dist/*.whl"))
if not wheels:
    sys.exit("No wheel was built")
for path in wheels:
    names = zipfile.ZipFile(path).namelist()
    native = [n for n in names if "/checkpointing/native/checkpoint" in n and not n.endswith(".py")]
    print(f"{path}: {len(native)} native file(s)")
    for name in native:
        print("   ", name)
    if not (any(n.endswith(".so") for n in native) and any(n.endswith("/checkpoint_server") for n in native)):
        sys.exit(f"{path} lacks the native extension or the checkpoint server")
PY
