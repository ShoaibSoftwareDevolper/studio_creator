"""Public-network-only HTTP streaming, with DNS pinned at socket connection."""

import ipaddress
import socket
import ssl
from urllib.parse import urljoin, urlsplit, urlunsplit

import httpcore
import httpx

from .models import AcquisitionError


def public_address(value):
    ip = ipaddress.ip_address(value)
    return ip.is_global and not (ip.is_multicast or ip.is_reserved or ip.is_unspecified)


def validate_url(url):
    try:
        p = urlsplit(url)
        if (
            p.scheme not in ("http", "https")
            or not p.hostname
            or p.username
            or p.password
            or p.port not in (None, 80, 443)
        ):
            raise ValueError()
        if any(ord(c) < 33 for c in url) or len(url) > 8192:
            raise ValueError()
        try:
            ip = ipaddress.ip_address(p.hostname)
        except ValueError:
            pass
        else:
            if not public_address(ip):
                raise ValueError()
        return p
    except ValueError:
        raise AcquisitionError(
            "UNSUPPORTED_SOURCE",
            "Use a public HTTP(S) URL without embedded credentials and with a standard port",
        ) from None


def sanitized_url(url):
    p = validate_url(url)
    # Query/path may both contain credentials. Keep only origin as provenance.
    return urlunsplit((p.scheme, p.netloc, "/", "", ""))


class PublicBackend(httpcore.SyncBackend):
    def connect_tcp(self, host, port, timeout=None, local_address=None, socket_options=None):
        addresses = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
        ips = list(dict.fromkeys(a[4][0] for a in addresses))
        if not ips or any(not public_address(ip) for ip in ips):
            raise AcquisitionError("DOWNLOAD_DESTINATION_INVALID", "DNS destination is not public")
        # Numeric connection avoids a second hostname resolution; core retains
        # original origin for Host and TLS server_hostname verification.
        return super().connect_tcp(ips[0], port, timeout, local_address, socket_options)


class PublicTransport(httpx.HTTPTransport):
    def __init__(self):
        super().__init__(trust_env=False, retries=0)
        self._pool.close()
        # This narrow HTTPX integration point is pinned and regression-tested.
        self._pool = httpcore.ConnectionPool(
            ssl_context=ssl.create_default_context(),
            network_backend=PublicBackend(),
            max_connections=1,
            max_keepalive_connections=0,
            retries=0,
        )


def download(url, output, control, *, transport=None):
    """No resume append: each attempt restarts, cumulative budget survives retries."""
    validate_url(url)
    with httpx.Client(
        transport=transport or PublicTransport(),
        trust_env=False,
        follow_redirects=False,
        timeout=httpx.Timeout(10, connect=5),
        headers={"Accept-Encoding": "identity", "User-Agent": "PersonalStudio/0.2 acquisition"},
    ) as client:
        for attempt in range(control.limits.retries + 1):
            current = url
            try:
                for redirect in range(6):
                    validate_url(current)
                    control.check()
                    with client.stream("GET", current) as response:
                        if response.status_code in (301, 302, 303, 307, 308):
                            location = response.headers.get("location")
                            if not location or redirect == 5:
                                raise AcquisitionError(
                                    "DOWNLOAD_UNAVAILABLE", "Redirect limit or invalid redirect"
                                )
                            target = urljoin(current, location)
                            if (
                                urlsplit(current).scheme == "https"
                                and urlsplit(target).scheme != "https"
                            ):
                                raise AcquisitionError(
                                    "DOWNLOAD_DESTINATION_INVALID", "TLS downgrade redirect refused"
                                )
                            current = target
                            continue
                        if response.status_code != 200:
                            raise AcquisitionError(
                                "DOWNLOAD_UNAVAILABLE",
                                "Server did not return a complete public file",
                            )
                        length = response.headers.get("content-length")
                        if length is not None and (
                            not length.isdecimal() or int(length) > control.limits.max_bytes
                        ):
                            raise AcquisitionError(
                                "DOWNLOAD_SIZE_LIMIT", "Invalid or excessive Content-Length"
                            )
                        if response.headers.get("content-encoding", "identity") != "identity":
                            raise AcquisitionError(
                                "DOWNLOAD_VALIDATION_FAILED", "Encoded transfer is not qualified"
                            )
                        size = 0
                        with output.open("wb") as stream:
                            for block in response.iter_raw():
                                size += len(block)
                                control.consume(len(block), size)
                                stream.write(block)
                            stream.flush()
                        if length is not None and size != int(length):
                            raise AcquisitionError(
                                "DOWNLOAD_INTERRUPTED", "Incomplete response body"
                            )
                        if not size:
                            raise AcquisitionError("DOWNLOAD_VALIDATION_FAILED", "Empty response")
                        return {
                            "source": sanitized_url(url),
                            "etag_present": "etag" in response.headers,
                            "resume": "restart_only",
                            "attempt": attempt + 1,
                        }
            except (
                httpx.TransportError,
                httpcore.NetworkError,
                httpcore.TimeoutException,
                OSError,
            ):
                if attempt == control.limits.retries:
                    raise AcquisitionError(
                        "DOWNLOAD_INTERRUPTED",
                        "Network transfer failed; retry starts a fresh owned partial",
                        retryable=True,
                    ) from None
    raise AcquisitionError("DOWNLOAD_UNAVAILABLE", "No complete file returned")
