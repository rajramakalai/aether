"""
Which part this machine plays. There is one Aether: one mind, memory, explorer and heartbeat, on the VM.

  primary     the VM (or AETHER_ROLE=primary): everything she is.
  gpu-helper  Master's workstation (not the VM, and AETHER_VM_SSH says where her VM is): the same app started the
              same way only lends its GPU to the VM (core/gpu_helper_service.py). No mind, memory or explorer here.

AETHER_ROLE overrides the guess.
"""
import os

from config import IS_VM

ROLES = ("primary", "gpu-helper")


def aether_role() -> str:
    explicit = os.getenv("AETHER_ROLE", "")
    if explicit in ROLES:
        return explicit
    if IS_VM:
        return "primary"
    return "gpu-helper" if os.getenv("AETHER_VM_SSH") else "primary"
