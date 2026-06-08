"""Drink workflows, event registry, rule engine, and rich coffee knowledge base."""

# ── All detectable preparation events ────────────────────────────────────────
ALL_EVENTS = [
    "espresso_extraction",
    "double_shot_extraction",
    "milk_steaming",
    "milk_frothing",
    "milk_pouring",
    "water_adding",
    "ice_adding",
    "syrup_adding",
    "whipped_cream_adding",
    "chocolate_drizzle",
    "caramel_drizzle",
    "blending",
    "cold_brew_pouring",
    "powder_adding",
    "cup_handoff",
]

# ── Crisp visual descriptions for every event (used in VLM prompt + UI) ──────
EVENT_METADATA = {
    "espresso_extraction": {
        "label": "Espresso Extraction",
        "visual_cue": (
            "A single portafilter locked into the group head; a thin stream of dark "
            "brown espresso with golden crema flowing into a small ceramic demitasse cup."
        ),
        "duration_sec": "20–30 s",
        "icon": "☕",
    },
    "double_shot_extraction": {
        "label": "Double Shot Extraction",
        "visual_cue": (
            "Two side-by-side espresso streams (or one wide stream) flowing from a "
            "double-spout portafilter; volume roughly twice that of a single shot."
        ),
        "duration_sec": "25–35 s",
        "icon": "☕☕",
    },
    "milk_steaming": {
        "label": "Milk Steaming",
        "visual_cue": (
            "Steam wand tip submerged just below the milk surface in a metal pitcher; "
            "milk swirling in a whirlpool, volume growing, velvety microfoam forming — "
            "no large bubbles visible."
        ),
        "duration_sec": "20–40 s",
        "icon": "🌡️",
    },
    "milk_frothing": {
        "label": "Milk Frothing",
        "visual_cue": (
            "Steam wand tip at or just above the milk surface; loud hissing, large "
            "bubbles being incorporated, foam volume roughly doubling — produces stiff, "
            "dry foam for cappuccino or macchiato."
        ),
        "duration_sec": "15–30 s",
        "icon": "🫧",
    },
    "milk_pouring": {
        "label": "Milk Pouring",
        "visual_cue": (
            "Barista tilting a metal pitcher and pouring a steady stream of "
            "steamed/frothed milk into a cup; latte-art pattern (heart, tulip, rosetta) "
            "may appear on the surface."
        ),
        "duration_sec": "5–10 s",
        "icon": "🥛",
    },
    "water_adding": {
        "label": "Water Adding",
        "visual_cue": (
            "Hot water being dispensed from the espresso machine's hot-water tap, "
            "a kettle, or an urn into the cup — clear or very lightly coloured liquid, "
            "steam rising."
        ),
        "duration_sec": "5–15 s",
        "icon": "💧",
    },
    "ice_adding": {
        "label": "Ice Adding",
        "visual_cue": (
            "Ice cubes or crushed ice being scooped or poured from an ice bin into a "
            "clear plastic or tall glass cup — clinking sound, cup filling with ice."
        ),
        "duration_sec": "3–8 s",
        "icon": "🧊",
    },
    "syrup_adding": {
        "label": "Syrup Adding",
        "visual_cue": (
            "Barista pressing a pump dispenser on a glass syrup bottle (vanilla, "
            "hazelnut, caramel, lavender, etc.) — coloured or clear thick liquid "
            "flowing into the cup before other ingredients."
        ),
        "duration_sec": "3–6 s",
        "icon": "🍯",
    },
    "whipped_cream_adding": {
        "label": "Whipped Cream",
        "visual_cue": (
            "White whipped cream being dispensed from a pressurised canister in a "
            "swirl on top of the drink — cream mounds above the rim of the cup."
        ),
        "duration_sec": "3–6 s",
        "icon": "🍦",
    },
    "chocolate_drizzle": {
        "label": "Chocolate Drizzle",
        "visual_cue": (
            "Dark brown chocolate sauce squeezed from a bottle in a zigzag or spiral "
            "pattern over the foam or whipped cream surface."
        ),
        "duration_sec": "2–5 s",
        "icon": "🍫",
    },
    "caramel_drizzle": {
        "label": "Caramel Drizzle",
        "visual_cue": (
            "Golden-amber caramel sauce drizzled from a bottle across the foam or "
            "whipped cream in a lattice or crosshatch pattern."
        ),
        "duration_sec": "2–5 s",
        "icon": "🍮",
    },
    "blending": {
        "label": "Blending",
        "visual_cue": (
            "Blender running with ice, milk, and espresso inside — loud motor sound, "
            "vortex visible through the clear blender jar, mixture turning into a "
            "uniform icy slush."
        ),
        "duration_sec": "10–20 s",
        "icon": "🌀",
    },
    "cold_brew_pouring": {
        "label": "Cold Brew Pouring",
        "visual_cue": (
            "Dark, room-temperature or chilled coffee being poured from a large mason "
            "jar, toddy container, or dedicated cold brew tap — no steam, no espresso "
            "machine involved."
        ),
        "duration_sec": "5–10 s",
        "icon": "🫙",
    },
    "powder_adding": {
        "label": "Powder Adding",
        "visual_cue": (
            "Barista spooning or sifting coloured powder into a cup or pitcher: "
            "bright green (matcha), brown (cocoa/chocolate), beige/orange (chai or "
            "turmeric) — powder dissolving when liquid is added."
        ),
        "duration_sec": "5–10 s",
        "icon": "🫙",
    },
    "cup_handoff": {
        "label": "Cup Handoff",
        "visual_cue": (
            "Barista placing the finished drink on the counter or pass-through, sliding "
            "it toward the customer, or handing it directly — the cup is complete with "
            "lid/sleeve or saucer."
        ),
        "duration_sec": "2–4 s",
        "icon": "🤝",
    },
}

# ── Rich drink metadata ───────────────────────────────────────────────────────
DRINK_METADATA = {
    "Espresso": {
        "category": "Espresso",
        "temperature": "Hot",
        "shots": 1,
        "milk": "None",
        "milk_ratio": "0%",
        "cup_size_ml": 30,
        "description": "A concentrated 30 ml shot of espresso with a thick golden crema. Pure, intense coffee flavour.",
        "icon": "☕",
    },
    "Double Espresso": {
        "category": "Espresso",
        "temperature": "Hot",
        "shots": 2,
        "milk": "None",
        "milk_ratio": "0%",
        "cup_size_ml": 60,
        "description": "Two shots of espresso pulled together — stronger and more voluminous than a single.",
        "icon": "☕",
    },
    "Americano": {
        "category": "Espresso + Water",
        "temperature": "Hot",
        "shots": 1,
        "milk": "None",
        "milk_ratio": "0%",
        "cup_size_ml": 240,
        "description": "Espresso diluted with hot water to approximate drip-coffee strength while retaining crema.",
        "icon": "☕",
    },
    "Long Black": {
        "category": "Espresso + Water",
        "temperature": "Hot",
        "shots": 2,
        "milk": "None",
        "milk_ratio": "0%",
        "cup_size_ml": 200,
        "description": "Hot water poured first, double espresso on top — preserves crema better than an Americano.",
        "icon": "☕",
    },
    "Cappuccino": {
        "category": "Espresso + Milk",
        "temperature": "Hot",
        "shots": 1,
        "milk": "Whole milk",
        "milk_ratio": "~67%",
        "cup_size_ml": 180,
        "description": "Equal thirds espresso, steamed milk, and thick dry foam. Rich, bold, and creamy.",
        "icon": "☕",
    },
    "Latte": {
        "category": "Espresso + Milk",
        "temperature": "Hot",
        "shots": 1,
        "milk": "Whole milk",
        "milk_ratio": "~75%",
        "cup_size_ml": 360,
        "description": "Espresso topped with a large volume of silky steamed milk and a thin layer of microfoam.",
        "icon": "☕",
    },
    "Flat White": {
        "category": "Espresso + Milk",
        "temperature": "Hot",
        "shots": 2,
        "milk": "Whole milk",
        "milk_ratio": "~67%",
        "cup_size_ml": 160,
        "description": "Double ristretto with velvety microfoam — stronger and smaller than a latte, no dry foam.",
        "icon": "☕",
    },
    "Macchiato": {
        "category": "Espresso + Foam",
        "temperature": "Hot",
        "shots": 1,
        "milk": "Whole milk (foam only)",
        "milk_ratio": "~10%",
        "cup_size_ml": 40,
        "description": "Espresso 'stained' with a dollop of dense milk foam — barely any milk, strong flavour.",
        "icon": "☕",
    },
    "Cortado": {
        "category": "Espresso + Milk",
        "temperature": "Hot",
        "shots": 2,
        "milk": "Whole milk",
        "milk_ratio": "~50%",
        "cup_size_ml": 120,
        "description": "Equal parts double espresso and lightly steamed milk — no foam, cuts espresso acidity.",
        "icon": "☕",
    },
    "Mocha": {
        "category": "Espresso + Milk + Chocolate",
        "temperature": "Hot",
        "shots": 1,
        "milk": "Whole milk",
        "milk_ratio": "~60%",
        "cup_size_ml": 360,
        "description": "Espresso with chocolate sauce, steamed milk, and optional whipped cream. Dessert-like.",
        "icon": "🍫",
    },
    "Caramel Macchiato": {
        "category": "Espresso + Milk + Syrup",
        "temperature": "Hot",
        "shots": 1,
        "milk": "Whole milk",
        "milk_ratio": "~60%",
        "cup_size_ml": 360,
        "description": "Vanilla-syrup base, steamed milk, espresso on top, finished with caramel drizzle.",
        "icon": "🍮",
    },
    "Vanilla Latte": {
        "category": "Espresso + Milk + Syrup",
        "temperature": "Hot",
        "shots": 1,
        "milk": "Whole milk",
        "milk_ratio": "~70%",
        "cup_size_ml": 360,
        "description": "Classic latte with vanilla syrup for sweetness — smooth, creamy, and lightly sweet.",
        "icon": "🍦",
    },
    "Iced Latte": {
        "category": "Espresso + Milk (Iced)",
        "temperature": "Iced",
        "shots": 1,
        "milk": "Whole or oat milk",
        "milk_ratio": "~70%",
        "cup_size_ml": 480,
        "description": "Espresso poured over ice and cold milk — refreshing, less intense than a hot latte.",
        "icon": "🧊",
    },
    "Iced Americano": {
        "category": "Espresso + Water (Iced)",
        "temperature": "Iced",
        "shots": 1,
        "milk": "None",
        "milk_ratio": "0%",
        "cup_size_ml": 480,
        "description": "Espresso over ice topped with cold water — bold flavour, no milk, very refreshing.",
        "icon": "🧊",
    },
    "Cold Brew": {
        "category": "Cold Brew",
        "temperature": "Iced",
        "shots": 0,
        "milk": "Optional",
        "milk_ratio": "0–30%",
        "cup_size_ml": 360,
        "description": "Coffee steeped in cold water for 12–24 hours — smooth, low-acid, naturally sweet.",
        "icon": "🫙",
    },
    "Frappuccino": {
        "category": "Blended",
        "temperature": "Frozen",
        "shots": 1,
        "milk": "Whole milk",
        "milk_ratio": "~40%",
        "cup_size_ml": 480,
        "description": "Blended espresso, milk, and ice topped with whipped cream — thick, icy, dessert drink.",
        "icon": "🥤",
    },
    "Matcha Latte": {
        "category": "Non-Espresso",
        "temperature": "Hot or Iced",
        "shots": 0,
        "milk": "Oat or whole milk",
        "milk_ratio": "~80%",
        "cup_size_ml": 360,
        "description": "Ceremonial-grade matcha powder whisked with steamed milk — earthy, vibrant green.",
        "icon": "🍵",
    },
    "Hot Chocolate": {
        "category": "Non-Espresso",
        "temperature": "Hot",
        "shots": 0,
        "milk": "Whole milk",
        "milk_ratio": "~80%",
        "cup_size_ml": 360,
        "description": "Rich cocoa powder dissolved in steamed milk, topped with chocolate drizzle or cream.",
        "icon": "🍫",
    },
    "Chai Latte": {
        "category": "Non-Espresso",
        "temperature": "Hot or Iced",
        "shots": 0,
        "milk": "Oat or whole milk",
        "milk_ratio": "~75%",
        "cup_size_ml": 360,
        "description": "Spiced chai powder (cinnamon, cardamom, ginger, clove) blended with steamed milk.",
        "icon": "🫚",
    },
}

# ── Per-drink preparation workflows ──────────────────────────────────────────
WORKFLOWS = {
    "Espresso": {
        "required": ["espresso_extraction"],
        "disqualifying": ["milk_steaming", "milk_frothing", "milk_pouring",
                          "water_adding", "ice_adding"],
    },
    "Double Espresso": {
        "required": ["double_shot_extraction"],
        "disqualifying": ["milk_steaming", "milk_frothing", "milk_pouring",
                          "water_adding", "ice_adding"],
    },
    "Americano": {
        "required": ["espresso_extraction", "water_adding"],
        "disqualifying": ["milk_steaming", "milk_frothing", "milk_pouring", "ice_adding"],
    },
    "Long Black": {
        "required": ["espresso_extraction", "water_adding"],
        "disqualifying": ["milk_steaming", "milk_frothing", "milk_pouring", "ice_adding"],
    },
    "Cappuccino": {
        "required": ["espresso_extraction", "milk_steaming", "milk_frothing", "milk_pouring"],
        "disqualifying": ["ice_adding", "cold_brew_pouring"],
    },
    "Latte": {
        "required": ["espresso_extraction", "milk_steaming", "milk_pouring"],
        "disqualifying": ["milk_frothing", "ice_adding", "cold_brew_pouring"],
    },
    "Flat White": {
        "required": ["double_shot_extraction", "milk_steaming", "milk_pouring"],
        "disqualifying": ["milk_frothing", "ice_adding"],
    },
    "Macchiato": {
        "required": ["espresso_extraction", "milk_frothing"],
        "disqualifying": ["milk_pouring", "water_adding", "ice_adding"],
    },
    "Cortado": {
        "required": ["double_shot_extraction", "milk_steaming", "milk_pouring"],
        "disqualifying": ["milk_frothing", "whipped_cream_adding", "ice_adding"],
    },
    "Mocha": {
        "required": ["espresso_extraction", "milk_steaming", "milk_pouring",
                     "chocolate_drizzle"],
        "disqualifying": ["ice_adding", "cold_brew_pouring"],
    },
    "Caramel Macchiato": {
        "required": ["espresso_extraction", "milk_steaming", "milk_pouring",
                     "caramel_drizzle"],
        "disqualifying": ["ice_adding"],
    },
    "Vanilla Latte": {
        "required": ["espresso_extraction", "milk_steaming", "milk_pouring", "syrup_adding"],
        "disqualifying": ["ice_adding", "milk_frothing"],
    },
    "Iced Latte": {
        "required": ["espresso_extraction", "milk_pouring", "ice_adding"],
        "disqualifying": ["milk_steaming", "milk_frothing"],
    },
    "Iced Americano": {
        "required": ["espresso_extraction", "water_adding", "ice_adding"],
        "disqualifying": ["milk_steaming", "milk_frothing", "milk_pouring"],
    },
    "Cold Brew": {
        "required": ["cold_brew_pouring"],
        "disqualifying": ["espresso_extraction", "double_shot_extraction", "milk_steaming"],
    },
    "Frappuccino": {
        "required": ["espresso_extraction", "ice_adding", "blending",
                     "whipped_cream_adding"],
        "disqualifying": ["milk_steaming", "milk_frothing"],
    },
    "Matcha Latte": {
        "required": ["powder_adding", "milk_steaming", "milk_pouring"],
        "disqualifying": ["espresso_extraction", "double_shot_extraction",
                          "chocolate_drizzle"],
    },
    "Hot Chocolate": {
        "required": ["powder_adding", "milk_steaming", "milk_pouring",
                     "chocolate_drizzle"],
        "disqualifying": ["espresso_extraction", "double_shot_extraction"],
    },
    "Chai Latte": {
        "required": ["powder_adding", "milk_steaming", "milk_pouring"],
        "disqualifying": ["espresso_extraction", "double_shot_extraction",
                          "chocolate_drizzle"],
    },
}


# ── Helpers ───────────────────────────────────────────────────────────────────

def _article(word: str) -> str:
    return "an" if word[0].lower() in "aeiou" else "a"


def _label(event: str) -> str:
    return EVENT_METADATA.get(event, {}).get("label", event.replace("_", " ").title())


# ── Verification (expected vs actual) ────────────────────────────────────────

def compare(expected_drink: str, observed_events: list[str]) -> tuple[str, str, str]:
    """Return (status, reason, confidence).

    1. Any disqualifying event present → Potential Mismatch / High.
    2. Any required event missing      → Potential Mismatch / Medium.
    3. All required, none disqualifying → Match / High.
    """
    workflow = WORKFLOWS.get(expected_drink)
    if workflow is None:
        return ("Potential Mismatch", f"Unknown drink: {expected_drink}", "Low")

    observed_set = set(observed_events)

    for event in workflow["disqualifying"]:
        if event in observed_set:
            return (
                "Potential Mismatch",
                f"{_label(event)} detected — not part of {_article(expected_drink)} {expected_drink}",
                "High",
            )

    missing = [_label(e) for e in workflow["required"] if e not in observed_set]
    if missing:
        return ("Potential Mismatch", f"required step(s) not observed: {', '.join(missing)}", "Medium")

    return ("Match", "All expected steps observed, no disqualifying steps", "High")


# ── Auto-prediction ───────────────────────────────────────────────────────────

def predict_drink(observed_events: list[str]) -> tuple[str, str]:
    """Score every workflow; return (best_drink, confidence).

    - Disqualified instantly if any disqualifying event is present.
    - Score = matched required events / total required events.
    - Ties broken by most specific (longest required list).
    - Confidence: High (1.0), Medium (>=0.5), Low (<0.5).
    """
    if not observed_events:
        return ("Unknown", "Low")

    obs = set(observed_events)
    best_drink, best_score, best_spec = "Unknown", -1.0, 0

    for drink, wf in WORKFLOWS.items():
        if obs & set(wf["disqualifying"]):
            continue
        req = wf["required"]
        score = len(obs & set(req)) / len(req) if req else 0.0
        if score > best_score or (score == best_score and len(req) > best_spec):
            best_score, best_spec, best_drink = score, len(req), drink

    if best_drink == "Unknown" or best_score < 0:
        return ("Unknown", "Low")

    confidence = "High" if best_score == 1.0 else "Medium" if best_score >= 0.5 else "Low"
    return (best_drink, confidence)


# ── Order segmentation ────────────────────────────────────────────────────────

def segment_orders(timeline: list[dict]) -> list[list[dict]]:
    """Split a flat timeline into per-order segments on cup_handoff boundaries.
    Never returns empty segments.
    """
    segments: list[list[dict]] = []
    current: list[dict] = []
    for entry in sorted(timeline, key=lambda x: x["time_sec"]):
        current.append(entry)
        if entry["event"] == "cup_handoff":
            if current:
                segments.append(current[:])
            current = []
    if current:
        segments.append(current)
    # Fall back to one segment with the full timeline if nothing was segmented
    if not segments:
        return [timeline] if timeline else []
    return segments
