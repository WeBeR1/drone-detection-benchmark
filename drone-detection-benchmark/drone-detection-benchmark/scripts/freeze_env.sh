#!/usr/bin/env bash
# Capture exact resolved versions for the manuscript (Comment A3).
{
  echo "date: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  python -c "import platform; print('python:', platform.python_version())"
  python -c "import torch; print('torch:', torch.__version__); print('cuda:', torch.version.cuda)"
  python -c "import ultralytics; print('ultralytics:', ultralytics.__version__)"
  python -c "import torch; print('gpu:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu')"
} | tee environment.txt
