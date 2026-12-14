"""Offline Stage 0: query enrichment without an LLM.

Normalises the complaint, splits multi-intent inputs, extracts slots (device, symptom, domain, trigger)
and produces 8-10 deterministic query variations across registers
(formal, casual, keyword-only, frustrated, typo-inclusive).
"""
import hashlib
import re
from dataclasses import dataclass, field

from . import devices
from .devices import DeviceType
from .text import normalize, sentence_case, title_case

# id, regex, goal topic, title (2-3 words, sentence case), domain, noun phrase, request type
SYMPTOMS = [
    ("screen_damage", r"\bcrack(?:ed|s)?\b|shatter|smash|broken (?:screen|glass|display)|bleeding|screen (?:is )?broken", "Screen Damage", "Screen display damage", "Display", "a cracked screen", "Troubleshooting"),
    ("touch", r"touch(?:screen)?\b[^.]{0,40}\b(?:doesn't|does not|not|isn't|won't|stopped|lag|delay|unresponsive)|screen (?:does not|doesn't|won't) respond|(?:delay|lag)[^.]{0,40}\btouch|ignores? (?:my )?touch|inputs? (?:are )?delayed|ghost (?:touch|tap)|respond(?:ing)? to touch|touch (?:responsiveness|input|response)|unresponsive (?:touch|screen)|taps? (?:don't|do not|doesn't|won't|aren't|take|takes|are)\b[^.]{0,25}\b(?:register|respond|work|slow|late)", "Touchscreen", "Touchscreen response issues", "Display", "an unresponsive touchscreen", "Troubleshooting"),
    ("flicker", r"flicker|flash(?:es|ing)?\b|blink", "Screen Flicker", "Screen flickering issue", "Display", "a flickering screen", "Troubleshooting"),
    ("distortion", r"half (?:black|dark)|one side of the (?:display|screen)|lines on|(?:screen|display|image|picture)[^.]{0,40}distort|distort[^.]{0,40}(?:screen|display|image)|green line|pink line|colou?r(?:ed)? lines", "Display Distortion", "Distorted screen display", "Display", "a distorted display", "Troubleshooting"),
    ("screen_size", r"screen (?:stays )?small|doesn't fill|does not fill|not full screen|expand it to full size|full size", "Display Size", "Screen size settings", "Display", "a screen that does not fill the display", "Configuration"),
    ("floating_button", r"floating (?:circle|button|icon|bubble)|hovers on my screen", "Assistant Menu", "Floating button settings", "Accessibility", "a floating shortcut button", "Configuration"),
    ("black_screen", r"\bblack\b|\bblank\b|\bdark\b(?!\s*(?:mode|theme))|no display|nothing (?:is )?(?:visible|on the screen)|(?:phone|screen|display|device|tablet)\s+(?:won't|will not|doesn't|does not)\s+(?:turn|switch|power) on|doesn't display|can hardly see|hardly see anything|white screen|blue (?:\(or black\) )?screen|no image|won't light up", "Black Screen", "Blank screen display", "Display", "a blank or black screen", "Troubleshooting"),
    ("brightness", r"too dim|\bdim\b|brightness|hard to see (?:in|outside)|in (?:the )?sun(?:light)?|outdoors", "Screen Brightness", "Screen brightness issues", "Display", "a screen that is too dim", "Troubleshooting"),
    ("text_size", r"text[^.]{0,20}(?:too )?small|too small to read|hard to read|font (?:size|is too small)|(?:icons|everything)[^.]{0,20}too small", "Text Size", "Text size settings", "Display", "text that is too small to read", "Configuration"),
    ("battery_drain", r"battery (?:dies|drain|drains|draining|runs out|doesn't last|does not last)|battery[^.]{0,25}(?:fast|quickly)|(?:battery|charge) (?:percentage|level)[^.]{0,20}(?:drop|down)|charge doesn't last|battery life|drains? (?:my |the )?battery", "Battery Drain", "Battery fast drain", "Battery", "fast battery drain", "Troubleshooting"),
    ("charging", r"not charging|won't charge|(?:wireless|fast) charging|charging (?:slow|slowly|issue|problem|stopped)|charges? (?:very )?slow|takes (?:forever|ages|too long|hours) to charge|charger (?:not|isn't|doesn't) work", "Charging", "Charging problems", "Battery", "charging problems", "Troubleshooting"),
    ("overheating", r"overheat|too hot|heats? up|heating|(?:gets|getting|becomes|is|feels) (?:very |really |extremely |too )?(?:hot|warm)", "Overheating", "Device overheating issue", "Performance", "overheating", "Troubleshooting"),
    ("restart", r"restart(?:s|ing)? (?:by itself|on its own|randomly|itself)|keeps (?:restarting|rebooting)|reboot(?:s|ing)? (?:by itself|on its own|randomly)|random(?:ly)? (?:restart|reboot)", "Random Restarts", "Unexpected restart issues", "Performance", "unexpected restarts", "Troubleshooting"),
    ("app_crash", r"crash|keeps? closing|close(?:s)? (?:unexpectedly|by itself|on its own)|force clos|apps?\b[^.]{0,25}(?:not responding|stopped working)", "App Crashes", "App crashing issues", "Performance", "apps that keep crashing", "Troubleshooting"),
    ("slow", r"\bslow\b|laggy|\blags?\b|freez|hangs?\b|stutter|sluggish|take (?:ages|forever) to (?:open|load)", "Slow Performance", "Slow device performance", "Performance", "slow performance", "Troubleshooting"),
    ("camera", r"camera|photos?\b|pictures?\b|blurry", "Camera", "Camera quality issues", "Camera", "camera problems", "Troubleshooting"),
    ("bluetooth", r"bluetooth|earbuds|headphones?|headset|\bpair(?:ing)?\b", "Bluetooth Connection", "Bluetooth connection issues", "Connectivity", "a Bluetooth connection problem", "Troubleshooting"),
    ("wifi", r"wi-?fi|no internet|internet (?:not|isn't|doesn't) work|network (?:keeps )?drop", "Wi-Fi Connection", "Wi-Fi connection issues", "Connectivity", "a Wi-Fi connection problem", "Troubleshooting"),
    ("sound", r"no sound|speaker|audio|can't hear|cannot hear|volume (?:is )?(?:too low|not working)|crackl|microphone|\bmic\b", "Sound", "Sound playback issues", "Sound", "a sound problem", "Troubleshooting"),
    ("transfer", r"smart switch|data transfer|transfer(?:ring)? (?:my )?data|qr code|moving data|move (?:my )?data", "Data Transfer", "Data transfer issues", "Performance", "a failing data transfer", "Troubleshooting"),
    ("email", r"e-?mail|gmail|outlook", "Email Access", "Email access issues", "Connectivity", "email loading problems", "Troubleshooting"),
    ("rotation", r"rotat", "Screen Rotation", "Screen rotation issues", "Display", "a screen that won't rotate", "Troubleshooting"),
    ("navigation", r"swipe|gesture|navigation bar", "Swipe Navigation", "Swipe navigation settings", "Display", "swipe gesture problems", "Troubleshooting"),
]
# Symptoms of non-mobile devices (TVs, appliances). Same tuple shape; each lists the device groups it applies to
# ("*" = every non-mobile group). They are checked BEFORE the generic list above for those groups, and never for
# mobile devices, so phone behaviour is unchanged.
_APPLIANCES = {"washer", "dryer", "dishwasher", "refrigerator", "oven", "microwave", "air_conditioner", "air_purifier", "robot_vacuum"}
DEVICE_SYMPTOMS = [
    (("error_code", r"\berror\b|\bfault code\b|\b(?:shows?|showing|displays?|displaying|flashing|blinking)\s+(?:an?\s+|the\s+)?(?:code|[A-Z0-9]{1,3}\b)|\bcode\s+[A-Z0-9]{1,4}\b", "Error Code", "Error code meaning", "Diagnostics", "an error code", "Troubleshooting"), {"*"}),
    (("not_draining", r"won't drain|will not drain|not draining|doesn't drain|does not drain|water (?:left|remains|stays|standing|sitting)|standing water", "Drainage", "Drainage problems", "Water", "water that will not drain", "Troubleshooting"), {"washer", "dishwasher", "air_conditioner"}),
    (("not_filling", r"won't fill|will not fill|not filling|doesn't fill|does not fill|no water (?:comes|coming|goes|going) in|water (?:won't|doesn't|does not) (?:come|go) in", "Water Supply", "Water supply problems", "Water", "a machine that will not fill with water", "Troubleshooting"), {"washer", "dishwasher"}),
    (("leaking", r"\bleak|puddle|water (?:on|under|all over) the floor|dripping", "Water Leak", "Water leak issues", "Water", "a water leak", "Troubleshooting"), {"washer", "dishwasher", "refrigerator", "air_conditioner"}),
    (("too_cold", r"too cold|food (?:is )?freezing|freez(?:es|ing) (?:solid|in the fridge|my)|(?:turns?|turning) (?:in)?to ice|frozen in the fridge|works like a freezer", "Temperature", "Food freezing issues", "Temperature", "food freezing in the fridge", "Troubleshooting"), {"refrigerator"}),
    (("frost", r"\bfrost|ice (?:builds?|building|forming|forms)|icing up|thick ice|snow inside", "Frost", "Frost build-up issues", "Temperature", "frost or ice build-up", "Troubleshooting"), {"refrigerator"}),
    (("ice_maker", r"ice ?maker|\bno ice\b|ice dispenser|ice bucket|(?:makes?|making) ice", "Ice Maker", "Ice maker issues", "Water", "an ice maker that makes no ice", "Troubleshooting"), {"refrigerator"}),
    (("not_cleaning", r"not (?:clean|cleaning)|doesn't clean|\bdirty\b|food (?:left|stuck)|residue|white spots|cloudy|greasy", "Cleaning", "Poor cleaning results", "Cleaning", "dishes that are not clean", "Troubleshooting"), {"dishwasher"}),
    (("not_drying", r"not drying|doesn't dry|won't dry|(?:still |are |stay |stays |dishes )(?:wet|damp)\b", "Drying", "Drying performance issues", "Temperature", "dishes that stay wet", "Troubleshooting"), {"dishwasher"}),
    (("sparks", r"spark|arcing|crackl|flash(?:es|ing)? (?:of light )?inside", "Sparking", "Sparking issues", "Safety", "sparks inside the appliance", "Troubleshooting"), {"microwave", "oven"}),
    (("turntable", r"turntable|(?:plate|tray) (?:doesn't|does not|won't|isn't|is not|not|stopped) (?:turn|rotat|spin|mov)", "Turntable", "Turntable issues", "Mechanical", "a turntable that does not turn", "Troubleshooting"), {"microwave"}),
    (("not_cooling", r"not (?:cooling|cold|freezing)|isn't (?:cold|cooling)|not keeping (?:things |food )?cold|(?:is |are )melting|thawing|gone soft|warm inside|too warm|won't cool|doesn't cool|does not cool|blow(?:s|ing)? (?:warm|hot) air|ice cream (?:is )?soft|food (?:is )?spoil", "Cooling", "Cooling performance issues", "Temperature", "poor cooling", "Troubleshooting"), {"refrigerator", "air_conditioner"}),
    (("not_heating", r"not heating|won't heat|doesn't heat|does not heat|not (?:getting )?hot|stays cold|food (?:is )?(?:still )?cold|not drying|clothes (?:are |come out )?(?:still )?(?:wet|damp)|unevenly|cold in the (?:middle|centre|center)|icy in the middle", "Heating", "Heating performance issues", "Temperature", "poor heating or drying", "Troubleshooting"), {"oven", "microwave", "dryer", "dishwasher", "washer"}),
    (("not_spinning", r"won't spin|not spinning|doesn't spin|does not spin|spin cycle|drum (?:won't|doesn't|isn't|is not) (?:turn|rotat|spin)", "Spin Cycle", "Spin cycle problems", "Mechanical", "a drum that will not spin", "Troubleshooting"), {"washer", "dryer"}),
    (("noise", r"\bnois|\bloud\b|\bbang|rattl|vibrat|squeal|grind|humming|buzz|clicking|thump|shak(?:es|ing)", "Unusual Noise", "Unusual noise issues", "Mechanical", "unusual noises", "Troubleshooting"), {"*"}),
    (("door", r"\bdoor\b[^.]{0,30}(?:won't|will not|doesn't|does not|\bnot\b|stuck|locked|jammed|seal)|(?:won't|can't|cannot) open the door|door lock", "Door Issue", "Door lock issues", "Mechanical", "a door problem", "Troubleshooting"), {"washer", "dryer", "dishwasher", "refrigerator", "oven", "microwave"}),
    (("smell", r"smell|odou?r|\bmou?ld|mildew|stink", "Bad Odour", "Bad odour issues", "Cleaning", "a bad smell", "Troubleshooting"), _APPLIANCES),
    (("no_signal", r"no signal|\bhdmi\b|\bsource\b|\binput\b|set-?top box|antenna|no channels?|channels? missing", "No Signal", "Input signal issues", "Connectivity", "a missing input signal", "Troubleshooting"), {"tv", "soundbar"}),
    (("voice_guide", r"\btalk(?:s|ing)?\b|narrat|reads? (?:out|aloud)|read(?:s|ing)? everything|describ(?:es|ing) everything|voice guide|speaks? (?:every|what)", "Voice Guide", "Voice guide settings", "Accessibility", "a TV that reads everything aloud", "Configuration"), {"tv"}),
    (("remote_control", r"remote (?:doesn't|does not|won't|will not|isn't|is not|not|can't|cannot|stopped)|(?:can't|cannot|unable to) control|anynet|hdmi-?cec|universal remote", "Remote Control", "Remote control issues", "Connectivity", "a device the remote cannot control", "Troubleshooting"), {"tv", "air_conditioner"}),
    (("dimming", r"\bdarker\b|\bdimm(?:s|ing|ed)\b|\bdims?\b|changes? (?:the )?brightness|brightness (?:changes|keeps|goes|drops)|too dark", "Screen Dimming", "Screen dimming issues", "Display", "a screen that dims by itself", "Troubleshooting"), {"tv"}),
    (("picture", r"picture|colou?rs?\b|pixelat|\bhdr\b|resolution|washed out|too (?:dark|bright)|motion blur", "Picture Quality", "Picture quality issues", "Display", "poor picture quality", "Troubleshooting"), {"tv"}),
    (("wont_start", r"won't (?:start|turn on|power on|switch on)|will not (?:start|turn on|power on)|doesn't (?:start|turn on)|does not (?:start|turn on)|not (?:starting|turning on|powering on)|no power|completely dead|buttons? (?:don't|do not|won't) (?:work|respond)|control panel (?:is )?(?:dead|blank|unresponsive)|(?:control panel|controls?) (?:does not|doesn't|do not|don't|won't) respond", "Power Issue", "Power on issues", "Power", "a device that will not start", "Troubleshooting"), {"*"}),
]
_SYMPTOM_RES = [(s, re.compile(s[1], re.IGNORECASE)) for s in SYMPTOMS]
_DEVICE_SYMPTOM_RES = [(s, re.compile(s[1], re.IGNORECASE), groups) for s, groups in DEVICE_SYMPTOMS]

# Brand-agnostic model name right after "my": "TechCorp A15G", "Nexa Fold X1 Ultra", "Galaxy S22", "TechCorp Nexa A14/A15".
# A token counts if it is capitalised or contains a digit; the name stops at the first plain lower-case word.
_TOKEN = r"(?:[A-Z][\w*+/-]*|[A-Za-z]*\d[\w*+/-]*)"
DEVICE_RE = re.compile(rf"\b[Mm]y\s+(?P<model>{_TOKEN}(?:\s+{_TOKEN}){{0,4}})")
GENERIC_DEVICE_RE = re.compile(r"(?i)\bmy\s+(?:new\s+|old\s+)?(tablet|smartphone|phone|device)\b")
TRIGGER_RE = re.compile(r"\b(after|when|whenever|while|every time)\s+([^,.;]{3,70})", re.IGNORECASE)
NUMBERED_RE = re.compile(r'(?:^|\s)\d+\.\s*"?(.+?)"?(?=\s+\d+\.\s|$)')


@dataclass
class Enriched:
    raw: str
    text: str
    device: str                                  # model name as the user wrote it, or a generic noun
    device_type: DeviceType = field(default_factory=devices.default)
    symptom_ids: list = field(default_factory=list)
    topic: str = "Device"
    title: str = "Device issue help"
    domain: str = "General"
    phrase: str = "a device problem"
    request_type: str = "Troubleshooting"
    trigger: str | None = None

    @property
    def canonical(self) -> str:
        trig = f" {self.trigger}" if self.trigger else ""
        return f"{self.domain} issue on {self.device}: {self.phrase}{trig}"

    @property
    def goal(self) -> str:
        return f"Follow these steps to perform this {self.topic} {self.request_type}"


def split_intents(query: str) -> list[str]:
    """'1. "A" 2. "B" 3. "C"' -> ["A", "B", "C"]; anything else -> [query]."""
    q = normalize(query)
    if re.match(r'^\s*1\.\s', q):
        parts = [normalize(p).strip(' "') for p in NUMBERED_RE.findall(q)]
        parts = [p for p in parts if len(p.split()) >= 3]
        if parts:
            return parts
    return [q]


def clean_query(query: str) -> str:
    q = normalize(query)
    q = re.sub(r'^\s*\d+\.\s*', "", q).strip(' "')
    return q


def symptoms_of(text: str, group: str = devices.MOBILE) -> list[tuple]:
    """Symptoms named in a text, most specific first. Non-mobile groups check their own symptoms first."""
    generic = [s for s, rx in _SYMPTOM_RES if rx.search(text)]
    if group == devices.MOBILE:
        return generic
    own = [(rx.search(text), s) for s, rx, groups in _DEVICE_SYMPTOM_RES if group in groups or "*" in groups]
    own = [(m.start(), s) for m, s in own if m]
    if group in _APPLIANCES:      # "freezer" / "freezing" is about cold here, not a frozen (slow) phone
        generic = [s for s in generic if s[0] != "slow"]
    found = own + [(rx.search(text).start(), s) for s, rx in _SYMPTOM_RES if s in generic and s[0] not in {o[1][0] for o in own}]
    # the symptom named first leads ("no sound but the picture is fine" is a sound problem); device symptoms win ties
    return [s for _, s in sorted(found, key=lambda t: t[0])]


def _device_of(q: str, dt: DeviceType | None = None) -> str:
    """Model name of the complaining device, or a generic noun ('tablet', 'smartphone', 'washing machine')."""
    if dt is not None and not dt.is_mobile:
        m = DEVICE_RE.search(q)
        model = normalize(m.group("model")) if m else ""
        # "my Bespoke AI washer" -> keep the model; "my washing machine" -> generic noun
        return model if model and dt.noun.split()[-1].lower() not in model.lower().split()[:1] else dt.noun
    first_my = re.search(r"(?i)\bmy\s+(\S+)", q)
    if first_my and not first_my.group(1)[:1].isupper() and not any(c.isdigit() for c in first_my.group(1)):
        g = GENERIC_DEVICE_RE.search(q)          # "My tablet screen ... from my Nexa X1 phone" -> the tablet
        return g.group(1).lower() if g else ("tablet" if re.search(r"(?i)tablet", q) else "smartphone")
    m = DEVICE_RE.search(q)
    if m:
        return normalize(m.group("model"))
    return "tablet" if re.search(r"(?i)\btablet", q) else "smartphone"


def enrich(query: str, siis_title: str | None = None, device: DeviceType | None = None) -> Enriched:
    q = clean_query(query)
    dt = device or devices.detect(q)
    e = Enriched(raw=query, text=q, device=_device_of(q, dt), device_type=dt)
    found = symptoms_of(q, dt.group)
    if found:
        e.symptom_ids = [s[0] for s in found]
        _, _, e.topic, e.title, e.domain, e.phrase, e.request_type = found[0]
    elif siis_title:
        core = re.split(r"(?i)\s+(?:on|for|with|to)\s+(?:a|an|the|your)?\s*(?:samsung|galaxy|techcorp|nexa|smartphone|phone|tablet)", siis_title)[0]
        core = re.split(r"[,;:(]", core)[0].strip() or core   # "Washing machine shakes, is noisy..." -> "Washing machine shakes"
        core_words = core.split()[:3]
        e.topic = title_case(" ".join(core_words))
        e.title = sentence_case(" ".join(w.lower() for w in core_words[:3])) if len(core_words) >= 2 else sentence_case(core + " issue")
        e.phrase = core.lower()
    if not dt.is_mobile:                                  # "Tv screen dimming" -> "TV screen dimming"
        e.title = re.sub(r"\b(Tv|Ac|Hdmi)\b", lambda m: m.group(1).upper(), e.title)
    t = TRIGGER_RE.search(q)
    if t:
        e.trigger = f"{t.group(1).lower()} {t.group(2).strip()}"
    return e


def _typo(text: str) -> str:
    """Deterministic keyboard-slip typos in up to 3 longer words."""
    ws = text.split()
    idx = [i for i, w in enumerate(ws) if len(w) > 4 and w.isalpha()]
    h = int(hashlib.md5(text.encode()).hexdigest(), 16)
    for k, i in enumerate(sorted(idx, key=lambda i: (h >> (i % 60)) & 0xFF)[:3]):
        w = ws[i]
        j = 1 + (h >> (k * 3)) % (len(w) - 2)
        ws[i] = w[:j] + w[j + 1] + w[j] + w[j + 2:]
    return " ".join(ws).lower()


def variations(e: Enriched) -> list[str]:
    dev, phrase = e.device, e.phrase
    bare = re.sub(r"^(?:a|an)\s+", "", phrase)
    if e.device_type.is_mobile:
        kind = "tablet" if "tablet" in (dev + " " + e.text).lower() else "phone"
        generic = "tablet" if kind == "tablet" else "smartphone"
    else:
        kind = generic = e.device_type.noun
    first_clause = re.split(r"[,;—]| so | and I ", e.text)[0].strip()
    kw = " ".join(dict.fromkeys(w for w in re.findall(r"[a-z0-9]+", (dev + " " + bare).lower()) if w not in {"a", "the", "that", "does", "not"}))
    cands = [
        f"My {dev} is experiencing {phrase}. How can I resolve this?",                       # formal
        f"hey my {dev.lower()} has {phrase} rn, what do i do",                                 # casual
        f"{kw} fix",                                                                          # keyword-only
        f"This is so frustrating, my {dev} keeps showing {phrase} and nothing helps!",        # frustrated
        _typo(e.text),                                                                        # typo-inclusive
        f"Why does my {dev} have {phrase}?",
        first_clause if first_clause.lower() != e.text.lower() else f"{dev}: {bare}",
        f"How do I fix {phrase} on my {kind}?",
        f"Troubleshooting {bare} on a{'n' if generic[:1].lower() in 'aeiou' else ''} {generic}",
        f"{sentence_case(bare)} again?? need help asap",
    ]
    out: list[str] = []
    seen = {e.text.lower()}
    for c in cands:
        c = normalize(c)
        if c and c.lower() not in seen:
            seen.add(c.lower())
            out.append(c)
    return out[:10]
