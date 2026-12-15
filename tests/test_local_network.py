"""Tests for `drcode.local_network` (pure parsing/matching helpers)."""

from __future__ import annotations

import pytest

from drcode.local_network import (
    LocalNetworkAllow,
    normalize_entries,
    normalize_entry,
)


def test_suffix_matching() -> None:
    allow = LocalNetworkAllow.from_entries(["orb.local"])
    assert allow.host_matches_suffix("orb.local")
    assert allow.host_matches_suffix("frontend.ai-npd-backend.orb.local")
    assert allow.host_matches_suffix("X.ORB.Local.")
    assert not allow.host_matches_suffix("evilorb.local")
    assert not allow.host_matches_suffix("orb.local.evil.com")
    assert not allow.host_matches_suffix("")


def test_address_allowed_ipv4() -> None:
    allow = LocalNetworkAllow.from_entries(["192.168.97.0/24"])
    assert allow.address_allowed("192.168.97.4")
    assert not allow.address_allowed("192.168.98.1")
    assert not allow.address_allowed("not an ip")


def test_address_allowed_ipv4_mapped_ipv6() -> None:
    allow = LocalNetworkAllow.from_entries(["192.168.97.0/24"])
    assert allow.address_allowed("::ffff:192.168.97.4")
    assert not allow.address_allowed("::ffff:192.168.98.4")


def test_address_allowed_ipv6_network_and_bare_ip() -> None:
    allow = LocalNetworkAllow.from_entries(["fd07:b51a:cc66::/64", "10.1.2.3"])
    assert allow.address_allowed("fd07:b51a:cc66::5")
    assert not allow.address_allowed("fd07:b51a:cc67::5")
    assert allow.address_allowed("10.1.2.3")
    assert not allow.address_allowed("10.1.2.4")


@pytest.mark.parametrize("entry", ["169.254.0.0/16", "169.254.169.0/24"])
def test_link_local_always_denied(entry: str) -> None:
    allow = LocalNetworkAllow.from_entries([entry, "169.254.169.254"])
    assert not allow.address_allowed("169.254.169.254")
    assert not allow.address_allowed("::ffff:169.254.169.254")


def test_ipv6_link_local_multicast_unspecified_denied() -> None:
    allow = LocalNetworkAllow.from_entries(["fe80::/64", "ff02::/48", "172.16.0.0/16"])
    assert not allow.address_allowed("fe80::1")
    assert not allow.address_allowed("ff02::1")
    assert not allow.address_allowed("::")
    assert not allow.address_allowed("0.0.0.0")
    assert not LocalNetworkAllow.from_entries(["192.168.0.0/16"]).address_allowed(
        "224.0.0.1"
    )


@pytest.mark.parametrize(
    "entry",
    [
        "0.0.0.0/0",
        "::/0",
        "10.0.0.0/8",
        "192.168.0.0/15",
        "fd00::/47",
        "fd00::/8",
        "local",
        "lan",
        "internal",
        "com",
        "garbage entry",
        "",
        "   ",
        "1.2.3",
        "-bad.local",
    ],
)
def test_over_broad_and_junk_rejected(entry: str) -> None:
    assert normalize_entry(entry) == ""
    assert not LocalNetworkAllow.from_entries([entry])


def test_normalize_entries_dedupes_and_cleans() -> None:
    assert normalize_entries(
        [
            " 192.168.97.0/24 ",
            "192.168.97.5/24",
            "ORB.local.",
            "orb.local",
            "10.0.0.1",
            "10.0.0.0/16",
            None,
            7,
        ]
    ) == ["192.168.97.0/24", "orb.local", "10.0.0.1/32", "10.0.0.0/16"]
    assert normalize_entries("192.168.97.0/24, orb.local") == [
        "192.168.97.0/24",
        "orb.local",
    ]
    assert normalize_entries(5) == []
    assert normalize_entries(None) == []


def test_boundary_prefixes_accepted() -> None:
    assert normalize_entry("172.16.0.0/16") == "172.16.0.0/16"
    assert normalize_entry("fd07:b51a:cc66::/48") == "fd07:b51a:cc66::/48"
    assert normalize_entry("::1") == "::1/128"


def test_empty_allow_is_falsy_and_denies() -> None:
    allow = LocalNetworkAllow.from_entries(None)
    assert not allow
    assert not allow.address_allowed("192.168.97.4")
    assert not allow.host_matches_suffix("orb.local")
