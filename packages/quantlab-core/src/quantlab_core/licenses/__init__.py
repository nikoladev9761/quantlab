"""License inspection, allowlist, and NOTICE propagation."""

from quantlab_core.licenses.allowlist import (
    ALLOWLISTED_SPDX_LICENSES,
    LGPL3_QT_NOTICE_TEXT,
    is_license_allowlisted,
)
from quantlab_core.licenses.detect import LicenseDetectionResult, detect_model_license
from quantlab_core.licenses.notices import propagate_license_and_notices

__all__ = [
    "ALLOWLISTED_SPDX_LICENSES",
    "LGPL3_QT_NOTICE_TEXT",
    "LicenseDetectionResult",
    "detect_model_license",
    "is_license_allowlisted",
    "propagate_license_and_notices",
]
