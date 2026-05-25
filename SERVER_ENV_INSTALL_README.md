# Server Environment Setup

This project has been copied to `/root/PDPL-FRD` on the mounted Linux server filesystem.

Run these commands in the server Linux terminal:

```bash
cd /root/PDPL-FRD
bash scripts/install_server_env.sh
source /root/PDPL-FRD/activate_pdpl_frd.sh
python scripts/pre_server_audit.py --python_bin "$(which python)"
```

The installer creates or reuses:

- Conda environment: `/root/miniconda3/envs/pdpl-frd`
- Hugging Face cache: `/root/autodl-tmp/huggingface`
- Verification report: `/root/PDPL-FRD/results/server_environment_check.txt`

Useful options:

```bash
CUDA_TAG=cu128 bash scripts/install_server_env.sh
CUDA_TAG=cpu bash scripts/install_server_env.sh
ENV_NAME=pdpl-frd PROJECT_DIR=/root/PDPL-FRD bash scripts/install_server_env.sh
```

After setup, inspect full commands without launching experiments:

```bash
bash scripts/dry_run_full_experiments.sh
```
