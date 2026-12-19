"""Curated everyday English synonym enrichment for ASL PackManifest lexicons.

Expands `LexiconEntry.aliases` with common spoken YouTube English equivalents while
strictly preserving primary gloss ownership (a synonym never shadows another sign's
primary gloss or sign_id).
"""

from __future__ import annotations

import json
from pathlib import Path

from sign_dsl import LexiconEntry, PackManifest

# Curated spoken-English synonyms keyed by canonical ASL sign_id.
# Collision-checked automatically against all primary glosses in the target manifest.
ASL_SYNONYMS: dict[str, tuple[str, ...]] = {
    "AFTER": ("following", "afterward", "afterwards", "subsequently"),
    "AIRPLANE": ("plane", "flight", "fly", "flying", "airport", "jet"),
    "ALL": ("everything", "whole", "entire", "total", "completely", "totally"),
    "ANIMAL": ("animals", "creature", "pet", "pets", "wildlife"),
    "ANOTHER": ("other", "different", "else", "alternative", "extra"),
    "ANSWER": ("reply", "respond", "response", "result", "solution", "solve"),
    "ANY": ("anything", "whatever", "either", "whichever"),
    "APPLE": ("fruit", "apples"),
    "AWAKE": ("wake", "woke", "alert", "conscious"),
    "BAD": ("terrible", "awful", "horrible", "worst", "wrong", "poor", "broken", "fail", "failed", "sucks"),
    "BATH": ("shower", "wash", "bathe"),
    "BECAUSE": ("reason", "due", "cause"),
    "BED": ("mattress", "pillow", "sleep", "sleeping", "asleep"),
    "BEFORE": ("earlier", "previously", "ago", "past", "prior", "yesterday"),
    "BESIDE": ("next to", "nearby", "alongside", "near"),
    "BETTER": ("improve", "improved", "upgrade", "best", "superior", "stronger"),
    "BLACK": ("dark", "nighttime", "shadow"),
    "BLOW": ("wind", "breeze", "air", "breath", "breathe"),
    "BOAT": ("ship", "sail", "sailing", "yacht", "ocean", "sea"),
    "BOOK": ("story", "page", "article", "document", "text", "paper", "note", "notes", "library", "guide", "manual", "news"),
    "BROTHER": ("bro", "sibling"),
    "BUILD": ("develop", "construct", "engineer", "design", "setup", "assemble", "project", "architecture"),
    "CALLONPHONE": ("call", "phone", "telephone", "ring", "mobile", "smartphone", "cellphone", "call on phone"),
    "CAN": ("able", "possible", "capable", "allow", "allowed", "may"),
    "CAR": ("drive", "driving", "vehicle", "truck", "bus", "auto", "road", "street", "traffic", "ride"),
    "CHILD": ("kid", "kids", "baby", "son", "daughter", "boy", "youth", "student", "teen"),
    "CLEAN": ("clear", "pure", "neat", "fresh", "tidy", "sanitize"),
    "CLOSE": ("shut", "lock", "locked", "private", "sealed"),
    "CLOUD": ("clouds", "sky", "weather", "rain", "storm"),
    "CODE": ("program", "programming", "software", "script", "app", "api", "python", "javascript", "typescript", "developer", "coding", "algorithm", "model", "ai"),
    "COMPUTER": ("laptop", "pc", "mac", "machine", "device", "server", "system", "tech", "technology", "hardware", "keyboard", "browser"),
    "CRY": ("crying", "tears", "weep", "emotional"),
    "CUT": ("slice", "trim", "chop", "remove", "delete", "edit", "split"),
    "CUTE": ("adorable", "lovely", "sweet", "pretty", "charming"),
    "DAD": ("father", "daddy", "papa", "parent"),
    "DANCE": ("dancing", "party", "groove"),
    "DIRTY": ("mess", "messy", "filthy", "mud", "polluted"),
    "DOWN": ("low", "below", "bottom", "decrease", "less"),
    "DRINK": ("water", "coffee", "tea", "juice", "soda", "cup", "bottle", "thirsty", "liquid", "beverage"),
    "DROP": ("fell", "release", "lower", "dip", "crash"),
    "DRY": ("arid", "dehydrated", "wipe", "towel"),
    "EASY": ("simple", "basic", "smooth", "effortless", "straightforward", "trivial"),
    "EMPTY": ("blank", "nothing", "none", "void", "zero", "missing"),
    "EVERY": ("each", "every single"),
    "EYE": ("eyes", "vision", "sight", "focus", "gaze"),
    "FACE": ("expression", "headshot", "front"),
    "FALL": ("autumn", "collapse", "tumble", "slip"),
    "FAST": ("quick", "quickly", "rapid", "speed", "hurry", "instant", "fast", "swift"),
    "FEEL": ("emotion", "mood", "touch", "experience", "vibe", "comfort", "feeling"),
    "FEET": ("foot", "walk", "walking", "step", "stand", "standing", "run", "running"),
    "FIND": ("discover", "locate", "detect", "spot", "found", "search", "explore", "uncover"),
    "FINE": ("alright", "decent", "acceptable", "satisfactory"),
    "FINISH": ("done", "complete", "completed", "ready", "final", "conclude", "wrap", "succeed", "success"),
    "FIRST": ("initial", "beginning", "primary", "top", "one", "1st", "number one"),
    "FOOD": ("eat", "eating", "ate", "meal", "lunch", "dinner", "breakfast", "snack", "restaurant", "kitchen", "cook", "cooking", "taste", "delicious"),
    "FRENCHFRIES": ("fries", "french fries", "chips", "potato"),
    "FRIEND": ("buddy", "pal", "mate", "partner", "colleague", "companion", "bestie"),
    "GARBAGE": ("trash", "waste", "junk", "rubbish", "spam"),
    "GIFT": ("present", "prize", "reward", "bonus", "surprise", "win", "award", "freebie"),
    "GIRL": ("woman", "female", "lady", "daughter", "sister"),
    "GIVE": ("offer", "provide", "share", "send", "pass", "hand", "deliver", "donate", "grant", "pay", "gave"),
    "GLASSWINDOW": ("window", "glass", "glass window", "pane"),
    "GO": ("leave", "move", "travel", "head", "went", "gone", "visit", "trip", "come", "arrive", "proceed"),
    "GOOD": ("great", "awesome", "nice", "cool", "amazing", "wonderful", "perfect", "excellent", "super", "fantastic", "brilliant", "solid", "positive"),
    "GOODBYE": ("farewell", "see you", "later", "cya"),
    "GRANDMA": ("grandmother", "nana", "granny"),
    "GRANDPA": ("grandfather", "granddad"),
    "GRASS": ("lawn", "park", "garden", "field", "nature", "plant", "plants", "tree", "trees"),
    "HAPPY": ("glad", "excited", "joy", "fun", "cheerful", "delighted", "enjoy", "pleased", "smile", "smiling", "thrilled"),
    "HARD": ("difficult", "tough", "complex", "tricky", "challenging", "heavy", "strong", "intense", "complicated"),
    "HATE": ("dislike", "detest", "despise", "annoying"),
    "HAVE": ("own", "hold", "contain", "include", "possess", "get", "keep"),
    "HAVETO": ("have to", "need to", "must", "mandatory", "required"),
    "HEAD": ("brain", "mind", "skull", "leader", "boss"),
    "HEAR": ("sound", "noise", "heard", "volume", "hear"),
    "HELLO": ("hi", "hey", "greetings", "welcome", "yo", "howdy"),
    "HELP": ("assist", "support", "aid", "save", "guide", "tip", "tips", "advice", "useful", "helpful"),
    "HERE": ("this place", "local", "right here"),
    "HESHEIT": ("he", "she", "him", "her", "himself", "herself"),
    "HIDE": ("hidden", "secret", "cover", "invisible", "conceal"),
    "HIGH": ("up", "tall", "above", "upper", "peak", "max", "maximum", "level", "elevated", "huge"),
    "HOME": ("house", "room", "apartment", "base", "stay", "live", "living"),
    "HOT": ("warm", "heat", "fire", "burning", "summer", "spicy", "trending"),
    "HOW": ("way", "method", "process", "steps"),
    "HUNGRY": ("starving", "appetite", "craving"),
    "ICECREAM": ("ice cream", "dessert", "ice", "cold", "frozen", "freeze"),
    "IF": ("suppose", "whether", "assuming", "case"),
    "IMPORTANT": ("key", "main", "major", "big", "critical", "serious", "matter", "matters", "special", "essential", "crucial", "priority"),
    "INTO": ("inside", "enter", "within", "join"),
    "JUMP": ("leap", "hop", "skip", "bounce", "launch"),
    "KISS": ("affection", "romance", "romantic"),
    "KNOW": ("aware", "realize", "recognize", "familiar", "fact", "facts", "info", "information", "knowledge", "knew", "known"),
    "LAMP": ("light", "bright", "glow", "bulb", "shine", "flash"),
    "LATER": ("soon", "next", "future", "tomorrow", "eventually", "upcoming"),
    "LEARN": ("study", "education", "course", "lesson", "class", "school", "teach", "teaching", "tutorial", "training", "practice", "skill"),
    "LIKE": ("fond", "prefer", "appreciate", "similar", "favorite"),
    "LISTEN": ("audio", "podcast", "pay attention", "tune", "hearing"),
    "LOOK": ("glance", "stare", "check", "appear", "seem", "inspect", "browse"),
    "LOUD": ("loudly", "boom", "blast", "intense"),
    "LOVE": ("adore", "favourite", "heart", "passion", "passionate"),
    "MAD": ("angry", "furious", "annoyed", "frustrated", "upset", "crazy", "insane", "wild"),
    "MAKE": ("create", "produce", "craft", "form", "generate", "prepare", "made", "making"),
    "MAN": ("male", "gentleman", "husband", "dude", "fellow"),
    "MANY": ("lots", "lot", "bunch", "several", "multiple", "tons", "plenty", "most", "count", "number", "numbers", "millions", "thousands"),
    "MINEMY": ("my", "mine", "myself", "own"),
    "MOM": ("mother", "mommy", "mama"),
    "MOON": ("space", "planet", "star", "stars", "galaxy"),
    "MORE": ("plus", "additional", "further", "again", "increase", "bigger", "higher", "grow", "growing", "growth"),
    "MORNING": ("sunrise", "dawn", "early", "am"),
    "MOUTH": ("lips", "chew", "bite", "taste"),
    "MUSIC": ("song", "songs", "sing", "singing", "melody", "band", "beat", "rhythm", "concert", "guitar", "piano", "playlist", "track"),
    "NAP": ("rest", "relax", "break", "tired", "exhausted"),
    "NEED": ("require", "necessary", "lack", "needs", "needed"),
    "NEW": ("fresh", "modern", "latest", "recent", "update", "updated", "brand new", "novel", "release", "version"),
    "NIGHT": ("evening", "tonight", "midnight", "late", "pm"),
    "NO": ("nope", "false", "refuse", "deny", "negative", "never"),
    "NOISY": ("chaos", "chaotic", "distracting", "clutter"),
    "NOT": ("without", "neither", "cant", "dont", "wont"),
    "NOW": ("currently", "right now", "immediately", "live", "active", "presently"),
    "OLD": ("ancient", "classic", "previous", "former", "aged", "vintage", "legacy", "history"),
    "OPEN": ("unlock", "access", "free", "public", "available", "reveal", "open source", "opensource"),
    "OUTSIDE": ("outdoor", "outdoors", "external", "away", "worldwide"),
    "OWIE": ("hurt", "pain", "ouch", "sick", "injury", "ill", "broken", "damage"),
    "PENNY": ("money", "cash", "dollar", "dollars", "price", "cost", "buy", "buying", "bought", "sell", "cheap", "expensive", "coin", "budget", "bank", "rich"),
    "PEOPLE": ("everyone", "everybody", "folks", "guys", "crowd", "users", "audience", "community", "team", "humans", "group", "society"),
    "PERSON": ("someone", "somebody", "anyone", "human", "individual", "user", "guy", "character", "player", "creator", "guest", "host"),
    "PLAY": ("game", "games", "gaming", "sport", "sports", "act", "perform", "match", "compete"),
    "PLEASE": ("kindly", "request", "polite"),
    "QUESTION": ("ask", "doubt", "problem", "problems", "issue", "issues", "quiz", "mystery", "challenge"),
    "READ": ("reading", "scan", "review", "peruse"),
    "SAD": ("unhappy", "depressed", "disappointed", "unfortunate", "tragic"),
    "SEE": ("notice", "observe", "witness", "saw", "seen", "show", "showing", "display"),
    "SORRY": ("apologize", "apology", "excuse", "pardon", "regret"),
    "SPEAK": ("talk", "talking", "say", "saying", "tell", "telling", "said", "told", "explain", "explaining", "discuss", "chat", "conversation", "voice", "speech", "mention", "interview"),
    "START": ("begin", "beginning", "started", "kick off", "boot", "trigger", "introduce", "intro"),
    "STOP": ("end", "ending", "quit", "pause", "halt", "prevent", "block", "cancel", "freeze", "quit"),
    "THANK_YOU": ("thanks", "thank", "grateful", "appreciate", "cheers"),
    "THERE": ("over there", "that place", "where"),
    "THEY": ("them", "themselves", "those people"),
    "THINK": ("believe", "consider", "guess", "suppose", "imagine", "wonder", "idea", "ideas", "thought", "thoughts", "opinion", "plan", "planning", "decide", "decision"),
    "TIME": ("hour", "hours", "minute", "minutes", "day", "days", "week", "weeks", "month", "months", "year", "years", "moment", "period", "schedule", "date", "age", "era", "clock", "timeline"),
    "TODAY": ("this day", "nowadays", "daily"),
    "TV": ("television", "screen", "monitor", "channel", "broadcast", "series", "netflix"),
    "UNDERSTAND": ("comprehend", "makes sense", "sense", "grasp", "understood", "realized"),
    "VIDEO": ("youtube", "clip", "clips", "movie", "film", "episode", "stream", "streaming", "recording", "vlog", "channel", "content"),
    "WAIT": ("hold on", "delay", "patient", "patience", "second", "pending", "loading"),
    "WANT": ("wish", "desire", "hope", "choose", "pick", "seeking", "looking for"),
    "WATCH": ("watching", "follow", "subscribe", "subscribed", "viewer", "viewers", "view"),
    "WE": ("us", "ourselves", "together", "team"),
    "WELCOME": ("glad to have", "intro", "welcome back"),
    "WHAT": ("which", "huh"),
    "WHY": ("how come", "for what"),
    "WORK": ("job", "jobs", "task", "tasks", "effort", "business", "company", "office", "career", "working", "works", "function", "feature", "service", "product"),
    "WORLD": ("earth", "global", "country", "city", "life", "universe", "internet", "web", "online"),
    "WRITE": ("type", "typing", "author", "draft", "record", "log", "post", "comment", "comments", "message", "email", "letter", "wrote", "written"),
    "YES": ("sure", "true", "right", "correct", "agree", "definitely", "absolutely", "of course", "indeed", "exactly", "totally"),
    "POLICE": ("cop", "officer", "law", "security", "arrest"),
    "PRETEND": ("fake", "act", "simulate", "mock", "imagine"),
    "PRETTY": ("beautiful", "gorgeous", "nice looking", "attractive"),
    "PUZZLE": ("riddle", "mystery", "maze", "problem"),
    "QUIET": ("silent", "silence", "mute", "calm", "peaceful", "soft"),
    "RAIN": ("raining", "rainy", "storm", "drizzle", "umbrella"),
    "ROOM": ("chamber", "studio", "hall", "space", "office"),
    "SAME": ("equal", "identical", "exact", "alike", "match", "matching"),
    "SAY": ("saying", "said", "state", "mention", "quote", "declare"),
    "SHOWER": ("rinse", "wash up"),
    "SICK": ("ill", "illness", "fever", "virus", "disease", "unwell", "flu"),
    "SLEEP": ("sleeping", "asleep", "slumber", "bedtime", "doze"),
    "SLEEPY": ("tired", "drowsy", "exhausted", "fatigued"),
    "SMILE": ("smiling", "grin", "laugh", "laughing", "happy"),
    "SNACK": ("bite", "treat", "munch"),
    "SNOW": ("winter", "blizzard", "frost", "icy"),
    "STAY": ("remain", "keep", "stick", "hold"),
    "STORE": ("shop", "shopping", "market", "mall", "supermarket", "retail"),
    "STORY": ("stories", "tale", "narrative", "plot", "episode", "chapter"),
    "STUCK": ("trapped", "jammed", "frozen", "blocked"),
    "SUN": ("sunny", "sunshine", "sunlight", "daylight", "solar"),
    "TABLE": ("desk", "counter", "surface", "board"),
    "TALK": ("talking", "chat", "chatting", "discuss", "discussion", "conversation", "interview"),
    "THANKYOU": ("thank you", "thanks", "thank", "grateful"),
    "THAT": ("those", "which"),
    "TOMORROW": ("next day", "upcoming"),
    "TOUCH": ("tap", "press", "click", "contact", "grab"),
    "TREE": ("trees", "forest", "woods", "wood", "branch", "leaf", "leaves"),
    "UP": ("upward", "rise", "rising", "lift", "climb", "above"),
    "WAKE": ("woke", "wake up", "waking", "morning"),
    "WATER": ("aqua", "h2o", "hydrate", "river", "lake", "ocean", "pool"),
    "WET": ("damp", "soaked", "moist", "splash"),
    "WEUS": ("we", "us", "ourselves", "our"),
    "WHERE": ("location", "place", "spot", "address"),
    "WHO": ("whom", "whose"),
    "WILL": ("going to", "gonna", "shall", "future"),
    "YESTERDAY": ("last day", "past"),
    "YOURSELF": ("yours", "your own"),
    "YOU": ("ya", "yall"),
}


# Wrong-meaning aliases explicitly removed even if present in an older manifest (X-24)
_REMOVED_ALIASES_BY_SIGN: dict[str, frozenset[str]] = {
    "AFTER": frozenset({"since"}),
    "BATH": frozenset({"soap"}),
    "DOWN": frozenset({"small", "little", "mini"}),
    "HOME": frozenset({"place", "building"}),
    "PEOPLE": frozenset({"family"}),
}


def enrich_manifest_aliases(manifest: PackManifest) -> PackManifest:
    """Return a copy of manifest with strictly 1-to-1 collision-free everyday English aliases."""
    primary_glosses: set[str] = set()
    for entry in manifest.signs:
        primary_glosses.add(entry.gloss.strip().lower())
        primary_glosses.add(entry.sign_id.strip().lower().replace("_", " "))

    claimed_secondary: set[str] = set()
    updated_signs: list[LexiconEntry] = []
    for entry in manifest.signs:
        own_primary = {
            entry.gloss.strip().lower(),
            entry.sign_id.strip().lower().replace("_", " "),
        }
        banned_for_sign = _REMOVED_ALIASES_BY_SIGN.get(entry.sign_id, frozenset())
        # Preserve own primary glosses and strictly 1-to-1 non-colliding existing aliases (X-24)
        seen: set[str] = set()
        for raw_alias in entry.aliases:
            norm = raw_alias.strip().lower()
            if not norm or norm in seen or norm in banned_for_sign:
                continue
            if norm not in own_primary:
                if norm in primary_glosses or norm in claimed_secondary:
                    continue
                claimed_secondary.add(norm)
            seen.add(norm)

        for syn in ASL_SYNONYMS.get(entry.sign_id, ()):
            norm = syn.strip().lower()
            if not norm or norm in seen:
                continue
            # Never shadow another sign's primary gloss or existing claimed alias
            if norm in (primary_glosses - own_primary):
                continue
            if norm in claimed_secondary:
                continue
            seen.add(norm)
            if norm not in own_primary:
                claimed_secondary.add(norm)

        updated_signs.append(entry.model_copy(update={"aliases": sorted(seen)}))

    return manifest.model_copy(update={"signs": updated_signs})


def enrich_pack_dir(pack_dir: Path) -> PackManifest:
    """Load pack_dir/manifest.json, enrich aliases in-place, and return the updated manifest."""
    manifest_path = pack_dir / "manifest.json"
    manifest = PackManifest.model_validate_json(manifest_path.read_text(encoding="utf-8"))
    enriched = enrich_manifest_aliases(manifest)
    manifest_path.write_text(
        json.dumps(enriched.model_dump(mode="json"), indent=2) + "\n",
        encoding="utf-8",
    )
    return enriched
