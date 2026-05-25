import argparse
import platform
import subprocess
import sys
from pathlib import Path


def maybe_import_version(module_name):
    try:
        module = __import__(module_name)
        return getattr(module, "__version__", "unknown")
    except Exception as exc:
        return f"not available ({exc})"


def main():
    parser = argparse.ArgumentParser(description="Record experiment environment information.")
    parser.add_argument("--output", default="results/environment.txt")
    parser.add_argument("--command", default=" ".join(sys.argv))
    args = parser.parse_args()

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        f"OS: {platform.platform()}",
        f"Python: {sys.version.replace(chr(10), ' ')}",
        f"Executable: {sys.executable}",
        f"Command: {args.command}",
        f"NumPy: {maybe_import_version('numpy')}",
        f"pandas: {maybe_import_version('pandas')}",
        f"scikit-learn: {maybe_import_version('sklearn')}",
        f"PyTorch: {maybe_import_version('torch')}",
        f"transformers: {maybe_import_version('transformers')}",
        f"matplotlib: {maybe_import_version('matplotlib')}",
    ]
    try:
        import torch

        lines.append(f"CUDA available: {torch.cuda.is_available()}")
        lines.append(f"CUDA device count: {torch.cuda.device_count()}")
        if torch.cuda.is_available():
            lines.append(f"GPU name: {torch.cuda.get_device_name(0)}")
    except Exception as exc:
        lines.append(f"CUDA information unavailable: {exc}")
    try:
        freeze = subprocess.run([sys.executable, "-m", "pip", "freeze"], check=False, capture_output=True, text=True, timeout=30)
        lines.append("\nInstalled packages:")
        lines.append(freeze.stdout.strip() or freeze.stderr.strip())
    except Exception as exc:
        lines.append(f"pip freeze unavailable: {exc}")
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(out)


if __name__ == "__main__":
    main()
