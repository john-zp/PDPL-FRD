#!/usr/bin/env bash
set -euo pipefail

ENV_NAME="${ENV_NAME:-pdpl-frd}"
CONDA_BIN="${CONDA_BIN:-/root/miniconda3/bin/conda}"
PROJECT_DIR="${PROJECT_DIR:-/root/PDPL-FRD}"
PYTHON_VERSION="${PYTHON_VERSION:-3.10}"
CUDA_TAG="${CUDA_TAG:-cu128}"
HF_HOME="${HF_HOME:-/root/autodl-tmp/huggingface}"
PIP_INDEX_URL="${PIP_INDEX_URL:-https://pypi.tuna.tsinghua.edu.cn/simple}"

if [ ! -x "${CONDA_BIN}" ]; then
  echo "ERROR: conda not found or not executable: ${CONDA_BIN}" >&2
  exit 1
fi

if [ ! -d "${PROJECT_DIR}" ]; then
  echo "ERROR: project directory not found: ${PROJECT_DIR}" >&2
  echo "Set PROJECT_DIR=/path/to/PDPL-FRD if the project is elsewhere." >&2
  exit 1
fi

mkdir -p "${HF_HOME}" "${PROJECT_DIR}/results"

echo "[1/5] Creating or reusing conda env: ${ENV_NAME}"
if ! "${CONDA_BIN}" env list | awk '{print $1}' | grep -qx "${ENV_NAME}"; then
  "${CONDA_BIN}" create -y -n "${ENV_NAME}" "python=${PYTHON_VERSION}" pip
else
  echo "Conda env ${ENV_NAME} already exists; reusing it."
fi

ENV_PREFIX="$("${CONDA_BIN}" env list | awk -v env="${ENV_NAME}" '$1 == env {print $NF}')"
if [ -z "${ENV_PREFIX}" ] || [ ! -x "${ENV_PREFIX}/bin/python" ]; then
  echo "ERROR: could not resolve environment prefix for ${ENV_NAME}" >&2
  exit 1
fi

PY="${ENV_PREFIX}/bin/python"

echo "[2/5] Upgrading pip tooling"
"${PY}" -m pip install --upgrade pip setuptools wheel -i "${PIP_INDEX_URL}"

echo "[3/5] Installing PyTorch (${CUDA_TAG})"
if [ "${CUDA_TAG}" = "cpu" ]; then
  "${PY}" -m pip install --upgrade torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu
else
  "${PY}" -m pip install --upgrade torch torchvision torchaudio --index-url "https://download.pytorch.org/whl/${CUDA_TAG}"
fi

echo "[4/5] Installing project dependencies"
TMP_REQ="$(mktemp "${PROJECT_DIR}/.requirements-install.XXXXXX")"
{
  if [ -f "${PROJECT_DIR}/requirements.txt" ]; then
    grep -viE '^[[:space:]]*torch([<>= ].*)?$' "${PROJECT_DIR}/requirements.txt"
  fi
  if [ -f "${PROJECT_DIR}/requirements-server.txt" ]; then
    grep -viE '^[[:space:]]*(-r|--requirement|torch([<>= ].*)?$)' "${PROJECT_DIR}/requirements-server.txt"
  fi
} | awk 'NF && $0 !~ /^[[:space:]]*#/' > "${TMP_REQ}"
"${PY}" -m pip install --upgrade -r "${TMP_REQ}" -i "${PIP_INDEX_URL}"
rm -f "${TMP_REQ}"

echo "[5/5] Verifying environment"
export HF_HOME
cd "${PROJECT_DIR}"
"${PY}" - <<'PY' | tee results/server_environment_check.txt
import importlib
import platform
import subprocess
import sys

modules = ["numpy", "pandas", "sklearn", "torch", "transformers", "tqdm", "matplotlib", "scipy", "yaml", "xgboost", "lightgbm"]
print("python:", sys.version.replace("\n", " "))
print("platform:", platform.platform())
for name in modules:
    try:
        module = importlib.import_module(name)
        print(f"{name}: {getattr(module, '__version__', 'unknown')}")
    except Exception as exc:
        print(f"{name}: MISSING ({exc})")

import torch
print("torch_cuda_available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("torch_cuda_version:", torch.version.cuda)
    print("gpu:", torch.cuda.get_device_name(0))

cmd = [sys.executable, "train.py", "--help"]
proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
print("train_help_exit:", proc.returncode)
cmd = [sys.executable, "run_baselines.py", "--help"]
proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
print("run_baselines_help_exit:", proc.returncode)
PY

cat > "${PROJECT_DIR}/activate_pdpl_frd.sh" <<EOF
#!/usr/bin/env bash
source /root/miniconda3/bin/activate ${ENV_NAME}
export HF_HOME="${HF_HOME}"
cd "${PROJECT_DIR}"
EOF
chmod +x "${PROJECT_DIR}/activate_pdpl_frd.sh"

echo
echo "Done."
echo "Activate with:"
echo "  source ${PROJECT_DIR}/activate_pdpl_frd.sh"
echo "Dry-run full experiment commands with:"
echo "  bash scripts/dry_run_full_experiments.sh"
