"""Shared URL-text features for offline training and future API inference.

No DNS, HTTP, webpage attributes, labels or dataset-wide statistics are used.
Keep this module and prepare_groups.py in the deployed model's environment.
"""

import hashlib
import ipaddress
import json
import math
import re
import string
from collections import Counter
from functools import lru_cache
from importlib import metadata, resources
from pathlib import Path
from urllib.parse import urlsplit

import tldextract

from ml.src.prepare_groups import REQUIRED, POLICY_VERSION, canonical_key, domain_group

SCHEMA_VERSION = "url-lexical-v1"
FEATURE_SPEC = (
    ("url_length", "Original URL length in Unicode code points"),
    ("host_length", "Normalized ASCII host length, excluding port and IPv6 brackets"),
    ("path_length", "Original path length"),
    ("query_length", "Original query length"),
    ("fragment_length", "Original fragment length"),
    ("is_https", "One for HTTPS, zero for HTTP"),
    ("has_explicit_port", "A numeric port was explicitly supplied"),
    ("has_nondefault_port", "Explicit port differs from the scheme default"),
    ("host_is_ip", "Host is a standard IPv4 or IPv6 literal"),
    ("host_is_ipv6", "Host is a standard IPv6 literal"),
    ("host_label_count", "DNS labels; zero for IP literals"),
    ("subdomain_label_count", "Labels before ICANN registrable domain; zero for IPs"),
    ("registrable_domain_length", "ICANN registrable domain length; zero for IPs"),
    ("suffix_length", "ICANN public suffix length; zero for IPs"),
    ("host_hyphen_count", "Hyphens in normalized host"),
    ("host_digit_count", "ASCII digits in normalized host"),
    ("host_digit_ratio", "ASCII host digits divided by host length"),
    ("host_entropy", "Shannon entropy of normalized host characters, in bits"),
    ("host_has_punycode", "Any host label starts with xn--"),
    ("url_digit_count", "ASCII digits in original URL"),
    ("url_digit_ratio", "ASCII URL digits divided by URL length"),
    ("url_ascii_letter_ratio", "ASCII letters divided by URL length"),
    ("url_uppercase_ratio", "ASCII uppercase letters divided by URL length"),
    ("url_nonascii_count", "Non-ASCII characters in original URL"),
    ("url_entropy", "Shannon entropy of original URL characters, in bits"),
    ("url_dot_count", "Dots in original URL"),
    ("url_hyphen_count", "Hyphens in original URL"),
    ("url_percent_count", "Percent characters in original URL"),
    ("url_encoded_byte_count", "Percent-encoded byte sequences in original URL"),
    ("url_at_count", "At-signs in path/query/fragment; credentials are rejected"),
    ("url_slash_count", "Forward slashes in original URL"),
    ("url_question_mark_count", "Question marks in original URL"),
    ("url_equals_count", "Equals signs in original URL"),
    ("url_ampersand_count", "Ampersands in original URL"),
    ("path_segment_count", "Nonempty path segments separated by slash"),
    ("path_max_segment_length", "Longest path segment length; zero for empty path"),
    ("path_dot_count", "Dots in original path"),
    ("path_encoded_byte_count", "Percent-encoded byte sequences in original path"),
    ("path_entropy", "Shannon entropy of original path characters, in bits"),
    ("query_parameter_count", "Nonempty ampersand-separated query fields"),
    ("query_encoded_byte_count", "Percent-encoded byte sequences in query"),
    ("query_max_value_length", "Maximum literal value length after a field's first equals"),
    ("query_entropy", "Shannon entropy of original query characters, in bits"),
    ("url_special_ratio", "Characters outside ASCII letters/digits divided by URL length"),
)
FEATURE_NAMES = tuple(name for name, _ in FEATURE_SPEC)
ENCODED_BYTE = re.compile(r"%[0-9a-fA-F]{2}")


def _entropy(text):
    if not text:
        return 0.0
    length = len(text)
    # Sorting avoids dependence on dictionary encounter order.
    return -math.fsum((count / length) * math.log2(count / length)
                      for _, count in sorted(Counter(text).items()))


@lru_cache(maxsize=1)
def _extractor():
    versions = {name: metadata.version(name) for name in REQUIRED}
    if versions != REQUIRED:
        raise ValueError("Feature extraction requires tldextract==5.3.0 and idna==3.11.")
    return tldextract.TLDExtract(suffix_list_urls=(), cache_dir=None,
        fallback_to_snapshot=True, include_psl_private_domains=False)


@lru_cache(maxsize=8192)
def _host_context(host):
    extractor = _extractor()
    domain_group(host, extractor)  # Same supported-host policy as dataset grouping.
    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        result = extractor(host)
        return (0, 0, len(host.split(".")),
                len(result.subdomain.split(".")) if result.subdomain else 0,
                len(result.top_domain_under_public_suffix), len(result.suffix))
    return (1, int(address.version == 6), 0, 0, 0, 0)


def extract_features(url):
    """Return an ordered dict of numeric features; reject unsupported input.

    Always pass the ORIGINAL URL, not its canonical duplicate key. Raw spelling,
    path, query and fragment statistics are useful input signals. No URL text is
    returned in the feature mapping or stored on disk by this function.
    """
    _, host = canonical_key(url)
    parts = urlsplit(url)
    path, query, fragment = parts.path, parts.query, parts.fragment
    ip, ipv6, labels, subdomains, domain_len, suffix_len = _host_context(host)
    segments = [segment for segment in path.split("/") if segment]
    params = [parameter for parameter in query.split("&") if parameter]
    digits = sum(ch in string.digits for ch in url)
    letters = sum(ch in string.ascii_letters for ch in url)
    host_digits = sum(ch in string.digits for ch in host)
    length = len(url)
    port = parts.port
    values = (
        length, len(host), len(path), len(query), len(fragment),
        int(parts.scheme.lower() == "https"), int(port is not None),
        int(port is not None and port != {"http": 80, "https": 443}[parts.scheme.lower()]),
        ip, ipv6, labels, subdomains, domain_len, suffix_len,
        host.count("-"), host_digits, host_digits / len(host), _entropy(host),
        int(any(label.startswith("xn--") for label in host.split("."))),
        digits, digits / length, letters / length,
        sum(ch in string.ascii_uppercase for ch in url) / length,
        sum(ord(ch) > 127 for ch in url), _entropy(url),
        url.count("."), url.count("-"), url.count("%"), len(ENCODED_BYTE.findall(url)),
        url.count("@"), url.count("/"), url.count("?"), url.count("="), url.count("&"),
        len(segments), max(map(len, segments), default=0), path.count("."),
        len(ENCODED_BYTE.findall(path)), _entropy(path), len(params),
        len(ENCODED_BYTE.findall(query)),
        max((len(parameter.partition("=")[2]) for parameter in params), default=0),
        _entropy(query), (length - digits - letters) / length,
    )
    if len(values) != len(FEATURE_NAMES):
        raise RuntimeError("Feature schema and implementation disagree.")
    vector = tuple(float(value) for value in values)
    if not all(math.isfinite(value) and value >= 0 for value in vector):
        raise ValueError("Feature extraction produced invalid numeric output.")
    return dict(zip(FEATURE_NAMES, vector))


def feature_vector(url):
    """Stable column order for model training and future inference."""
    features = extract_features(url)
    return tuple(features[name] for name in FEATURE_NAMES)


def schema_metadata():
    _extractor()
    from ml.src import prepare_groups
    snapshot = resources.files("tldextract").joinpath(".tld_set_snapshot").read_bytes()
    schema = {
        "schema_version": SCHEMA_VERSION,
        "canonical_policy_version": POLICY_VERSION,
        "features": [{"name": name, "dtype": "float64", "description": description}
                     for name, description in FEATURE_SPEC],
        "feature_count": len(FEATURE_NAMES),
        "dependencies": {name: metadata.version(name) for name in REQUIRED},
        "psl_snapshot_sha256": hashlib.sha256(snapshot).hexdigest(),
        "extractor_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "canonicalizer_sha256": hashlib.sha256(Path(prepare_groups.__file__).read_bytes()).hexdigest(),
        "input_policy": "Original HTTP(S) URL, maximum 2048 characters; grouping-v1 validation",
        "network_policy": "No DNS, HTTP or online public-suffix fetching",
    }
    serialized = json.dumps(schema, sort_keys=True, separators=(",", ":"))
    schema["schema_sha256"] = hashlib.sha256(serialized.encode("utf-8")).hexdigest()
    return schema
