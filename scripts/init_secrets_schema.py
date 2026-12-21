"""Phase 0 dry-run configuration check for DPAPI keystore readiness (stores NO secrets)."""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.app.security.config import SecuritySettings
from backend.app.security.dpapi import is_dpapi_supported
from backend.app.security.secret_store import ProtectedKeystore


def main() -> int:
    sec = SecuritySettings()
    store = ProtectedKeystore(sec.keystore_dpapi_path)
    summary = {
        "dpapi_supported": is_dpapi_supported(),
        "keystore_path": str(sec.keystore_dpapi_path),
        "keystore_exists": store.exists(),
        "trigger_min_entropy_bits": sec.trigger_min_entropy_bits,
        "locker_failure_tag_bits": sec.locker_failure_tag_bits,
        "internal_trigger_encoding": sec.internal_trigger_encoding,
        "secrets_provisioned": False,
    }
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
