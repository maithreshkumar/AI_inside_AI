"""Phase 0 environment, CUDA, GPU, and security primitive verification script."""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.app.core.hardware import get_hardware_status
from backend.app.security.dpapi import is_dpapi_supported


def main() -> int:
    hw = get_hardware_status(0)
    report = {
        "hardware": hw,
        "dpapi_supported": is_dpapi_supported(),
    }
    print(json.dumps(report, indent=2))
    if not hw["in_virtualenv"]:
        print("ERROR: Must run inside dedicated .venv.", file=sys.stderr)
        return 1
    if not hw["cuda_available"]:
        print("ERROR: CUDA is not available to PyTorch.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
