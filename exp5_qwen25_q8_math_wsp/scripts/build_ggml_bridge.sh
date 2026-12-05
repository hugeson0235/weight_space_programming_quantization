#!/usr/bin/env bash
set -euo pipefail

script_dir=$(CDPATH= cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
project_root=$(CDPATH= cd -- "${script_dir}/.." && pwd)
expected_llama_commit=f5e6915c28f10330885fcb9243a93ae98d3115ab

if [[ -z "${LLAMA_CPP_DIR:-}" ]]; then
  printf '%s\n' "LLAMA_CPP_DIR must point to a caller-supplied pinned llama.cpp checkout" >&2
  exit 2
fi

llama_dir=$(git -C "${LLAMA_CPP_DIR}" rev-parse --show-toplevel 2>/dev/null) || {
  printf '%s\n' "LLAMA_CPP_DIR is not inside a git checkout" >&2
  exit 2
}
llama_commit=$(git -C "${llama_dir}" rev-parse --verify HEAD^{commit})

if [[ ! "${llama_commit}" =~ ^[0-9a-f]{40}$ ]]; then
  printf '%s\n' "Could not resolve a full llama.cpp commit" >&2
  exit 2
fi
if [[ "${llama_commit}" != "${expected_llama_commit}" ]]; then
  printf '%s\n' \
    "Checkout HEAD=${llama_commit}; this experiment requires ${expected_llama_commit}" >&2
  exit 2
fi
if [[ -n "${LLAMA_CPP_COMMIT:-}" && "${LLAMA_CPP_COMMIT}" != "${expected_llama_commit}" ]]; then
  printf '%s\n' \
    "LLAMA_CPP_COMMIT must equal the study pin ${expected_llama_commit}" >&2
  exit 2
fi
if [[ -n "$(git -C "${llama_dir}" status --porcelain --untracked-files=all)" ]]; then
  printf '%s\n' "Refusing to build from a dirty llama.cpp checkout" >&2
  exit 2
fi
if [[ ! -f "${llama_dir}/ggml/CMakeLists.txt" ]]; then
  printf '%s\n' "Pinned checkout does not contain ggml/CMakeLists.txt" >&2
  exit 2
fi

build_dir=${GGML_WSP_BUILD_DIR:-"${project_root}/build/ggml-wsp-${llama_commit}"}
cmake -S "${project_root}/native" -B "${build_dir}" \
  -DCMAKE_BUILD_TYPE=Release \
  -DLLAMA_CPP_DIR="${llama_dir}" \
  -DGGML_WSP_LLAMA_COMMIT="${llama_commit}"
cmake --build "${build_dir}" --config Release --target ggml_wsp_bridge --parallel

umask 077
printf '%s\n' "${llama_commit}" > "${build_dir}/llama.cpp.commit"
printf '%s\n' "Built ggml_wsp_bridge from llama.cpp commit ${llama_commit}"
printf '%s\n' "Build directory: ${build_dir}"

