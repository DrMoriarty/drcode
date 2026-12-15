"""User-declared "local" networks (`ProjectSettings.local_network_allow`).

Pure parsing + matching helpers: no I/O, no DNS. The setting holds entries
the user explicitly declares local — an IP network in CIDR form
(`192.168.97.0/24`, `fd07:b51a:cc66::/64`; a bare IP means /32 or /128) or
a domain suffix (`orb.local`, matching itself and its subdomains). The
consumers (the run_bash network guard, the web_fetch SSRF guard) are
separate; this module only normalizes entries and answers two questions:

- `LocalNetworkAllow.host_matches_suffix(host)` — is the host name covered
  by a listed suffix (case-insensitive, trailing dot ignored,
  `x.orb.local` matches `orb.local`, `evilorb.local` does not);
- `LocalNetworkAllow.address_allowed(address)` — does the IP lie in a
  listed network. Link-local (169.254/16 incl. the cloud metadata address,
  fe80::/10), multicast and unspecified addresses are hard-denied and win
  over any entry. IPv4-mapped IPv6 is unwrapped first.

Over-broad entries are rejected at normalization (`normalize_entry`
returns ""): an IPv4 network wider than /16, an IPv6 network wider than
/48, and single-label suffixes (`local`, `lan`, `com`) — a suffix needs at
least two labels. Nothing here ever raises on junk input (principle
0c5910b6: a bad entry must not reset the whole settings file).
"""

from __future__ import annotations

import ipaddress
import re
from collections.abc import Iterable
from dataclasses import dataclass

MIN_IPV4_PREFIX = 16
MIN_IPV6_PREFIX = 48

_IPNetwork = ipaddress.IPv4Network | ipaddress.IPv6Network
_LABEL_RE = re.compile(r"^[a-z0-9_]([a-z0-9_-]{0,61}[a-z0-9_])?$")


def _parse_network(text: str) -> _IPNetwork | None:
    """Parse a CIDR / bare IP; None for junk or an over-broad network."""
    try:
        net = ipaddress.ip_network(text, strict=False)
    except ValueError:
        return None
    if isinstance(net, ipaddress.IPv6Network):
        mapped = net.network_address.ipv4_mapped
        if mapped is not None and net.prefixlen >= 96:
            # ::ffff:a.b.c.d/N is the IPv4 network a.b.c.d/(N-96).
            net = ipaddress.IPv4Network((mapped, net.prefixlen - 96), strict=False)
    if isinstance(net, ipaddress.IPv4Network):
        return net if net.prefixlen >= MIN_IPV4_PREFIX else None
    return net if net.prefixlen >= MIN_IPV6_PREFIX else None


def _parse_suffix(text: str) -> str | None:
    """A domain suffix with >= 2 valid labels, else None."""
    text = text.removeprefix("*.").lstrip(".").removesuffix(".")
    labels = text.split(".")
    if len(labels) < 2 or not all(_LABEL_RE.match(label) for label in labels):
        return None
    if labels[-1].isdigit():  # "1.2.3" is not a domain
        return None
    return text


def normalize_entry(value: object) -> str:
    """Normalize one `local_network_allow` entry; "" for junk/over-broad."""
    if not isinstance(value, str):
        return ""
    text = value.strip().lower()
    if not text or any(c.isspace() for c in text):
        return ""
    if text.startswith("[") and text.endswith("]"):  # "[::1]"-style literal
        text = text[1:-1]
    net = _parse_network(text)
    if net is not None:
        return str(net)
    # A CIDR-looking entry that failed (junk or too broad) is not a suffix.
    if "/" in text or ":" in text:
        return ""
    try:
        ipaddress.ip_address(text)
        return ""  # an IP that failed above (cannot happen) — never a suffix
    except ValueError:
        pass
    return _parse_suffix(text) or ""


def normalize_entries(value: object) -> list[str]:
    """Normalize a whole list (or a comma/space/newline-separated string):
    junk and over-broad entries dropped, duplicates removed, order kept."""
    if isinstance(value, str):
        raw: list[object] = list(value.replace(",", " ").split())
    elif isinstance(value, list | tuple):
        raw = list(value)
    else:
        return []
    cleaned: list[str] = []
    for item in raw:
        entry = normalize_entry(item)
        if entry and entry not in cleaned:
            cleaned.append(entry)
    return cleaned


@dataclass(frozen=True)
class LocalNetworkAllow:
    """Parsed form of `local_network_allow` (immutable, cheap to build)."""

    networks: tuple[_IPNetwork, ...] = ()
    suffixes: tuple[str, ...] = ()

    @classmethod
    def from_entries(cls, entries: Iterable[object] | str | None) -> LocalNetworkAllow:
        """Build from raw entries; invalid / over-broad ones are dropped."""
        if entries is None:
            return cls()
        networks: list[_IPNetwork] = []
        suffixes: list[str] = []
        for entry in normalize_entries(
            entries if isinstance(entries, str) else list(entries)
        ):
            net = _parse_network(entry)
            if net is not None:
                networks.append(net)
            else:
                suffixes.append(entry)
        return cls(tuple(networks), tuple(suffixes))

    def __bool__(self) -> bool:
        return bool(self.networks or self.suffixes)

    def host_matches_suffix(self, host: str) -> bool:
        """True when `host` equals a listed suffix or is its subdomain."""
        name = host.strip().lower().removesuffix(".")
        if not name:
            return False
        return any(name == s or name.endswith("." + s) for s in self.suffixes)

    def address_allowed(self, address: str) -> bool:
        """True only for an IP inside a listed network that is not
        link-local, multicast or unspecified (those always win)."""
        try:
            ip = ipaddress.ip_address(address.strip().strip("[]"))
        except ValueError:
            return False
        if isinstance(ip, ipaddress.IPv6Address):
            if ip.ipv4_mapped is not None:
                ip = ip.ipv4_mapped
            else:
                ip = ipaddress.IPv6Address(int(ip))  # drop any scope id
        if ip.is_link_local or ip.is_multicast or ip.is_unspecified:
            return False
        return any(ip in net for net in self.networks)
