"""
Shared Utilities and SDK for FreeComputingManagement.
"""
def get_compute_hub():
    from shared.compute_hub import get_compute_hub as _get_hub
    return _get_hub()
