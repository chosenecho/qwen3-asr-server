#!/usr/bin/env bash
# Run with a Python 3.12 interpreter that already has the ROCm PyTorch stack.
set -euo pipefail
base=$(python -c 'import torch,pathlib; assert torch.version.hip; print(pathlib.Path(torch.__file__).resolve().parents[1])')
python -m venv env
site=$(env/bin/python -c 'import site;print(site.getsitepackages()[0])')
printf '%s\n' "$base" > "$site/base.pth"
env/bin/python -m pip install "setuptools<81" Jinja2==3.1.6 transformers==5.27.1 librosa==1.0.1 pyarrow==26.0.1 soundfile==0.14.0 jiwer==4.0.0
env/bin/python -m pip check
env/bin/python fetch_inputs.py "$@"
env/bin/python bench.py --prepare
