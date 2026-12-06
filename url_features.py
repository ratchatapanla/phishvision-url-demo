from collections import Counter
import ipaddress
import math
from urllib.parse import urlsplit

FEATURES = (
    "url_length", "host_length", "path_length", "query_length", "digit_ratio",
    "host_digit_ratio", "entropy", "dots_in_host", "hyphens_in_host", "path_segments",
    "query_parts", "percent_signs", "underscores", "ip_host", "non_ascii_chars",
)


def url_features(value):
    text = value.strip()
    if not text or any(c.isspace() or ord(c) < 32 for c in text):
        raise ValueError("กรุณาใส่ URL หนึ่งรายการโดยไม่มีช่องว่าง")
    target = urlsplit(text if "://" in text else "https://" + text)
    host = (target.hostname or "").rstrip(".").lower()
    if target.scheme.lower() not in {"http", "https"} or not host:
        raise ValueError("รองรับ URL แบบ HTTP หรือ HTTPS")
    if target.port == 0:
        raise ValueError("พอร์ตต้องอยู่ระหว่าง 1 ถึง 65535")
    try:
        ipaddress.ip_address(host)
        ip_host = 1
    except ValueError:
        if "." not in host or any(not part for part in host.split(".")):
            raise ValueError("กรุณาใส่ชื่อโดเมนหรือที่อยู่ IP ที่ถูกต้อง")
        ip_host = 0
    # Ignore scheme and fragments so adding a browser-style scheme cannot change a score.
    path = "" if target.path == "/" else target.path
    content = host + path + ("?" + target.query if target.query else "")
    frequencies = (count / len(content) for count in Counter(content).values())
    return (
        len(content), len(host), len(path), len(target.query),
        sum(c.isdigit() for c in content) / len(content),
        sum(c.isdigit() for c in host) / len(host),
        -sum(p * math.log2(p) for p in frequencies),
        host.count("."), host.count("-"),
        len([part for part in path.split("/") if part]),
        len([part for part in target.query.split("&") if part]),
        content.count("%"), content.count("_"), ip_host,
        sum(not c.isascii() for c in content),
    )
