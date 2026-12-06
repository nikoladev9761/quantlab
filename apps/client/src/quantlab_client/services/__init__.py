"""Desktop client service modules (purely dependent on quantlab_core)."""

from quantlab_client.services.docker_env import (
    DEFAULT_DATA_VOLUME,
    DEFAULT_GPUCHECK_IMAGE,
    DEFAULT_WORKER_IMAGE,
    WslConfigCheck,
    apply_wslconfig,
    build_docker_serve_cmd,
    check_docker_available,
    check_image_present,
    check_wslconfig,
    run_gpucheck,
    run_worker_doctor,
    wslconfig_path,
)
from quantlab_client.services.host_probe import (
    HostProbeReport,
    detect_wsl_vm_working_set_bytes,
    is_unc_or_network_path,
    probe_host_hardware,
)
from quantlab_client.services.job_store import JobStore, StoredJobRecord
from quantlab_client.services.key_client import (
    LICENSE_PUBKEY_HEX,
    RELEASE_SIGNING_PUBKEY_HEX,
    REPORT_ATTESTATION_PUBKEY_HEX,
    KeyVerifyResult,
    delete_api_key,
    load_api_key,
    save_api_key,
    verify_key_soft,
)
from quantlab_client.services.server_client import ServerClient
from quantlab_client.services.update_client import (
    ReleaseManifest,
    download_verified_update,
    fetch_latest_manifest,
    is_strictly_newer,
    parse_semver,
    verify_downloaded_sha256,
    verify_release_manifest,
)
from quantlab_client.services.worker_launcher import (
    AsyncModelInspector,
    ModelInspectionOutcome,
    WorkerLauncher,
)

__all__ = [
    "DEFAULT_DATA_VOLUME",
    "DEFAULT_GPUCHECK_IMAGE",
    "DEFAULT_WORKER_IMAGE",
    "LICENSE_PUBKEY_HEX",
    "RELEASE_SIGNING_PUBKEY_HEX",
    "REPORT_ATTESTATION_PUBKEY_HEX",
    "AsyncModelInspector",
    "HostProbeReport",
    "JobStore",
    "KeyVerifyResult",
    "ModelInspectionOutcome",
    "ReleaseManifest",
    "ServerClient",
    "StoredJobRecord",
    "WorkerLauncher",
    "WslConfigCheck",
    "apply_wslconfig",
    "build_docker_serve_cmd",
    "check_docker_available",
    "check_image_present",
    "check_wslconfig",
    "delete_api_key",
    "detect_wsl_vm_working_set_bytes",
    "download_verified_update",
    "fetch_latest_manifest",
    "is_strictly_newer",
    "is_unc_or_network_path",
    "load_api_key",
    "parse_semver",
    "probe_host_hardware",
    "run_gpucheck",
    "run_worker_doctor",
    "save_api_key",
    "verify_downloaded_sha256",
    "verify_key_soft",
    "verify_release_manifest",
    "wslconfig_path",
]
