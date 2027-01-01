#!/bin/bash
# Build the native checkpointing code (C++) in the builder container. A Python-only wheel needs
# no container: run "poetry build".
#
# Usage: tools/build.sh [-i IMAGE] [native [PYTHON_VERSION]]
#        tools/build.sh [-i IMAGE] release [PYTHON_VERSION ...]
#        tools/build.sh clean | distclean | cacheclean
#
# native (the default) compiles the C++ into the Python package, in the source tree. "poetry build" with
#   NVRX_BUILD_NATIVE=prebuilt then packages those files into the one wheel.
# release compiles the C++ once, then builds one wheel per Python version, in dist/.
# clean removes dist/, the built native files and the native build, and keeps the libraries that vcpkg
#   built (build/native/vcpkg). distclean removes those too, for a build from scratch.
#
# cacheclean removes the cache folder (see NVRX_BUILD_CACHE).
#
# The container uses a cache folder on the host for the libraries that vcpkg builds, the downloads and
# the pip and poetry caches, so a build after distclean, or in another checkout, restores the libraries
# in seconds instead of compiling them again.
#
# PYTHON_VERSION is 3.12 or 3.14, as installed in the builder image. native uses 3.12 by default and
# release builds both. The repository is mounted in the container, so the output lands in the
# repository and the native build is kept in build/native between runs.
#
# Environment variables, all optional:
#   NVRX_BUILDER_IMAGE         builder image; the default follows the architecture of this machine
#   NVRX_BUILD_CACHE           cache folder on the host; the default is ~/.cache/nvrx-build
#   NVRX_NATIVE_REQUIRE_CUDA   1 (default) or 0
#   NVRX_NATIVE_CPU_BASELINE   1 (default) or 0
#   NVRX_NATIVE_CMAKE_ARGS     extra CMake arguments
#   NVRX_BUILD_QUIET           set to 1 to not show the native build log while it runs
#   NVRX_BUILD_VERBOSE         set to 1 to add the debug output of poetry (-vvv)
#   CUDA_SUFFIX                local version suffix for the wheel; edits pyproject.toml, so use a copy
set -euo pipefail

image="${NVRX_BUILDER_IMAGE:-}"
while getopts "i:h" opt; do
    case "${opt}" in
        i) image="${OPTARG}" ;;
        *)
            sed -n '2,/^set -/p' "$0" | sed '$d' | sed 's/^# \{0,1\}//'
            exit 2
            ;;
    esac
done
shift $((OPTIND - 1))

repo_root="$(cd "$(dirname "$0")/.." && pwd -P)"

cache_dir="${NVRX_BUILD_CACHE:-${XDG_CACHE_HOME:-${HOME}/.cache}/nvrx-build}"

case "${1:-}" in
    cacheclean)
        rm -rf "${cache_dir}"
        echo "Removed ${cache_dir}"
        exit 0
        ;;
    clean | distclean)
        native_dir="src/nvidia_resiliency_ext/checkpointing/native"
        cd "${repo_root}"
        rm -rf dist build/lib.* build/bdist.* build/temp.* \
            "${native_dir}"/checkpoint*.so "${native_dir}/checkpoint_server"
        if [ "$1" = distclean ]; then
            rm -rf build/native
        elif [ -d build/native ]; then
            find build/native -mindepth 1 -maxdepth 1 ! -name vcpkg -exec rm -rf {} +
        fi
        echo "Removed the $1 files"
        exit 0
        ;;
esac

if [ -z "${image}" ]; then
    case "$(uname -m)" in
        x86_64) arch=amd64 ;;
        aarch64 | arm64) arch=aarch64 ;;
        *)
            echo "No default builder image for $(uname -m); use -i" >&2
            exit 1
            ;;
    esac
    image="gitlab-master.nvidia.com:5005/dl/osiris/nvidia-resiliency-ext-ci/builder_${arch}:cuda-13.3-devel-ubuntu24.04-py3.12-py3.14"
fi

if command -v docker >/dev/null 2>&1; then
    runtime=docker
elif command -v podman >/dev/null 2>&1; then
    runtime=podman
else
    echo "Neither docker nor podman is installed" >&2
    exit 1
fi


env_args=()
for name in NVRX_NATIVE_REQUIRE_CUDA NVRX_NATIVE_CPU_BASELINE NVRX_NATIVE_CMAKE_ARGS NVRX_BUILD_QUIET NVRX_BUILD_VERBOSE CUDA_SUFFIX; do
    if [ -n "${!name+x}" ]; then
        env_args+=(--env "${name}")
    fi
done

mkdir -p "${cache_dir}"
echo "Building in ${image} with ${runtime}; cache in ${cache_dir}"
# The image entrypoint is "bash -c", so the command is a single string.
# --init makes Ctrl-C stop the build: as the first process of a container, the build script would ignore it.
tty_args=()
if [ -t 0 ]; then
    tty_args=(--tty)
fi
"${runtime}" run --rm --init --interactive ${tty_args[@]+"${tty_args[@]}"} \
    --volume "${repo_root}:/build:z" \
    --volume "${cache_dir}:/cache:z" \
    --workdir /build \
    ${env_args[@]+"${env_args[@]}"} \
    "${image}" \
    "tools/docker-build.sh $*"
