"""Device registry: which device a complaint is about, and which group of knowledge, actions and cached
plans it may use.

The registry lives in data/devices.json. A complaint's device decides its group (mobile, tv, washer, ...).
Groups never mix: a washer complaint can't reuse a phone plan, match a phone article or get a phone
Settings deeplink. Companion devices (earbuds, watch) are in the mobile group because their fixes are
done on the paired phone.
"""
import json
import re
from dataclasses import dataclass, field
from functools import lru_cache

from . import config

REGISTRY_PATH = config.ROOT / "data" / "devices.json"
MOBILE = "mobile"
# "...connect to my phone", "...mirror it on the TV": a device named after a preposition is a secondary device
_SECONDARY_RE = re.compile(r"(?i)\b(?:to|with|from|on|onto|into|via|using|through|and)\s+(?:(?:my|our|the|a|an|your)\s+)?(?:new\s+|old\s+|[\w-]+\s+)?$")
# "the TV remote won't turn my sound bar on": "TV" names the remote (a tool), not the device with the problem
_TOOL_AFTER_RE = re.compile(r"(?i)^\s*(?:'s\s+)?remote\b")
# "...but my phone works fine", "my TV is fine but...": the device that works is not the one with the problem
# (the verb must follow the device directly, or the clause could be about another device further on)
_WORKS_AFTER_RE = re.compile(r"(?i)^\s*(?:(?:still|also|itself|now|really)\s+)?(?:works?|is working|are working|connects?|plays?|is|are|seems?|looks?)\s+"
                             r"(?:just\s+|perfectly\s+|completely\s+)?(?:fine|ok|okay|normal(?:ly)?|perfect(?:ly)?|great)\b")
# How the device was found: the caller said so, the complaint named it, a hint word implied it, or nothing (default)
# ("article": the complaint names no device but the reference article's title does)
SOURCES = ("explicit", "named", "hint", "article", "default")


@dataclass(frozen=True)
class DeviceType:
    id: str
    group: str
    noun: str            # generic noun for generated text: "washing machine"
    short: str           # Title Case short name for action names: "Washer"
    style: str           # wording of critical steps: mobile | display | appliance
    aliases: tuple = field(default_factory=tuple)
    hints: tuple = field(default_factory=tuple)      # words that imply the device: "laundry", "antenna"

    @property
    def is_mobile(self) -> bool:
        return self.group == MOBILE


@dataclass(frozen=True)
class Registry:
    devices: dict
    groups: dict
    default: str
    alias_res: tuple     # (compiled regex, DeviceType)
    hint_res: tuple      # (compiled regex, DeviceType)
    catalog_res: tuple   # (group, compiled regex)


@lru_cache(maxsize=1)
def registry() -> Registry:
    with open(REGISTRY_PATH, encoding="utf-8") as f:
        raw = json.load(f)
    groups = raw["groups"]
    devices = {}
    for d in raw["devices"]:
        if d["group"] not in groups:
            raise ValueError(f"device {d['id']} has unknown group {d['group']}")
        devices[d["id"]] = DeviceType(d["id"], d["group"], d["noun"], d["short"], groups[d["group"]]["style"], tuple(d["aliases"]),
                                      tuple(d.get("hints", [])))
    if raw["default"] not in devices:
        raise ValueError("default device is not in the registry")
    alias_res = tuple((re.compile(a, re.IGNORECASE), dt) for dt in devices.values() for a in dt.aliases)
    hint_res = tuple((re.compile(h, re.IGNORECASE), dt) for dt in devices.values() for h in dt.hints)
    catalog_res = tuple((g, re.compile("|".join(spec["catalog"]), re.IGNORECASE)) for g, spec in groups.items() if spec["catalog"])
    return Registry(devices, groups, raw["default"], alias_res, hint_res, catalog_res)


def default() -> DeviceType:
    reg = registry()
    return reg.devices[reg.default]


def get(device_id: str | None) -> DeviceType | None:
    """Device type by id (case-insensitive), or None if unknown."""
    if not device_id:
        return None
    return registry().devices.get(device_id.strip().lower())


def all_devices() -> list[DeviceType]:
    return list(registry().devices.values())


def detect_with_source(text: str) -> tuple[DeviceType, str]:
    """The device a complaint is about, and how it was found ("named", "hint" or "default").

    1. Devices the complaint names. The first one wins ("phone keeps disconnecting from the TV" -> phone), but a
       device named after a preposition ("...connect to my phone") or as the owner of a remote ("the TV remote") is
       secondary, and a device said to work fine ("but my phone works fine") is the least likely.
    2. No device named, or only devices that work fine: hint words ("laundry", "antenna", "dishes").
    3. Nothing: the default device (phone).
    """
    text = text or ""
    reg = registry()
    hits = _named_hits(text)
    if hits and not hits[0][0]:
        return reg.devices[hits[0][3]], "named"
    hinted = sorted((m.start(), dt.id) for rx, dt in reg.hint_res for m in rx.finditer(text))
    if hinted:
        return reg.devices[hinted[0][1]], "hint"
    if hits:                                     # only devices that "work fine": still the best evidence we have
        return reg.devices[hits[0][3]], "named"
    return default(), "default"


def _named_hits(text: str) -> list:
    """Devices named in the text, best first: (works fine, secondary, position, device id)."""
    hits = []
    for rx, dt in registry().alias_res:
        for m in rx.finditer(text):
            before, after = text[max(0, m.start() - 40):m.start()], text[m.end():m.end() + 40]
            works = bool(_WORKS_AFTER_RE.search(after))
            secondary = bool(_SECONDARY_RE.search(before) or _TOOL_AFTER_RE.search(after))
            hits.append((works, secondary, m.start(), dt.id))
    return sorted(hits)


def detect(text: str) -> DeviceType:
    """The device a complaint is about (see detect_with_source)."""
    return detect_with_source(text)[0]


def resolve_with_source(text: str, device_id: str | None = None) -> tuple[DeviceType, str]:
    """An explicit device id (from the caller, e.g. an app that knows which appliance is open) wins over detection."""
    dt = get(device_id)
    return (dt, "explicit") if dt else detect_with_source(text)


def resolve(text: str, device_id: str | None = None) -> DeviceType:
    return resolve_with_source(text, device_id)[0]


def resolve_with_article(text: str, device_id: str | None, article_title: str | None) -> tuple[DeviceType, str]:
    """Like resolve_with_source, but a complaint that gives no clue at all ("it keeps beeping") takes the device
    named in the reference article's title ("Washing machine shakes..."). Only a non-mobile device that is the
    title's subject counts ("Screen mirroring to your TV" is a phone article), so phone and tablet articles (and
    the hackathon kit) never change the default."""
    dt, source = resolve_with_source(text, device_id)
    if source == "default" and article_title:
        hits = sorted(h for h in _named_hits(article_title) if not h[0])    # first named device that isn't "fine"
        hits = sorted(hits, key=lambda h: h[2])
        if hits and not _SECONDARY_RE.search(article_title[max(0, hits[0][2] - 40):hits[0][2]]):
            adt = registry().devices[hits[0][3]]          # ("TV remote ..." still has the TV as its subject)
            if not adt.is_mobile:
                return adt, "article"
    return dt, source


def catalog_group(text: str) -> str:
    """Group of an action-catalog entry, from its description and message; entries naming no device are mobile."""
    for group, rx in registry().catalog_res:
        if rx.search(text):
            return group
    return MOBILE
