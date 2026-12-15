"""Fetch-target validation for public web requests.

Blocks loopback, private, link-local (including cloud metadata 169.254.169.254),
CGNAT, multicast, reserved, unspecified, and IPv4-mapped non-public addresses,
plus non-http(s) schemes and redirects to any of them.
"""
import ipaddress
import socket
import ssl
import urllib.parse
import urllib.request
from typing import Optional

import certifi

SSL_CONTEXT = ssl.create_default_context(cafile=certifi.where())


def is_public_ip(address: str) -> bool:
    """True only for globally routable unicast IP addresses."""
    ip = ipaddress.ip_address(address.split("%")[0])
    ip = getattr(ip, "ipv4_mapped", None) or ip
    return bool(
        ip.is_global
        and not (
            ip.is_private
            or ip.is_loopback
            or ip.is_link_local
            or ip.is_multicast
            or ip.is_reserved
            or ip.is_unspecified
        )
    )


def check_public(url: str) -> None:
    """Raise ValueError unless url is an http(s) URL resolving solely to public IPs."""
    parts = urllib.parse.urlparse(url)
    if parts.scheme not in ("http", "https") or not parts.hostname:
        raise ValueError("that is not an http or https link")
    default_port = 443 if parts.scheme == "https" else 80
    try:
        port = parts.port or default_port
    except ValueError as e:
        raise ValueError(f"invalid port in {url}") from e
    try:
        addresses = {info[4][0] for info in socket.getaddrinfo(parts.hostname, port)}
    except OSError as e:
        raise ValueError(f"could not find {parts.hostname}: {e}") from e
    if not addresses:
        raise ValueError(f"could not find {parts.hostname}")
    for address in addresses:
        if not is_public_ip(address):
            raise ValueError(f"{parts.hostname} is not on the public web")


class PublicRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Re-checks every redirect target and strips auth headers across origins."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        target = urllib.parse.urljoin(req.full_url, newurl) if req is not None else newurl
        check_public(target)
        new_req = super().redirect_request(req, fp, code, msg, headers, target)
        if new_req is not None and req is not None:
            old_p = urllib.parse.urlparse(req.full_url)
            new_p = urllib.parse.urlparse(target)
            if (old_p.scheme, old_p.hostname, old_p.port) != (new_p.scheme, new_p.hostname, new_p.port):
                for h in ("Authorization", "Cookie"):
                    new_req.remove_header(h)
                    new_req.unredirected_hdrs.pop(h, None)
        return new_req


def build_public_opener(ssl_context: Optional[ssl.SSLContext] = None) -> urllib.request.OpenerDirector:
    return urllib.request.build_opener(
        PublicRedirectHandler,
        urllib.request.HTTPSHandler(context=ssl_context or SSL_CONTEXT),
    )
