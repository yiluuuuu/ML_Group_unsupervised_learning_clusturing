"""Clean, audit for institutional relevance, language-identify, and preprocess telebirr comments.

Implements Stage 3.A and strict instructor relevance requirements:
1. Preserves data/raw/telebirr_raw_combined.csv untouched.
2. Enforces single-institution focus (Ethio Telecom / telebirr):
   - Removes official Ethio Telecom / telebirr customer-support replies.
   - Removes YouTube comments responding to video content, tutorials, coding demos,
     presenters, channel subscriptions, giveaways/10GB raffles, holiday greetings, or
     non-telebirr events.
   - Retains YouTube comments that directly evaluate Ethio Telecom or telebirr services.
   - Inspects and removes Google Play / Apple App Store gibberish, keyboard smashes,
     foreign spam, phone-number entries, person names, CV bios, and non-opinion fragments.
3. Performs Unicode NFKC & curly-apostrophe normalization, Ethiopic punctuation cleanup,
   Amharic Fidel homophone unification, negation-preserving stop-word removal, and stemming.
4. Saves data/processed/telebirr_cleaned.csv and EDA summaries/figures.
"""

from __future__ import annotations

import json
import re
import unicodedata
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from langdetect import DetectorFactory, LangDetectException, detect
from nltk.stem import SnowballStemmer

DetectorFactory.seed = 42

BASE_DIR = Path(__file__).resolve().parent.parent
RAW_PATH = BASE_DIR / "data" / "raw" / "telebirr_raw_combined.csv"
PROC_DIR = BASE_DIR / "data" / "processed"
FIG_DIR = BASE_DIR / "outputs" / "figures"
TAB_DIR = BASE_DIR / "outputs" / "tables"

for d in (PROC_DIR, FIG_DIR, TAB_DIR):
    d.mkdir(parents=True, exist_ok=True)

stemmer = SnowballStemmer("english")

AMHARIC_HOMOPHONE_MAP = str.maketrans(
    {
        "ሐ": "ሀ", "ሑ": "ሁ", "ሒ": "ሂ", "ሓ": "ሃ", "ሔ": "ሄ", "ሕ": "ህ", "ሖ": "ሆ",
        "ኀ": "ሀ", "ኁ": "ሁ", "ኂ": "ሂ", "ኃ": "ሃ", "ኄ": "ሄ", "ኅ": "ህ", "ኆ": "ሆ",
        "ሃ": "ሀ",
        "ሠ": "ሰ", "ሡ": "ሱ", "ሢ": "ሲ", "ሣ": "ሳ", "ሤ": "ሴ", "ሥ": "ስ", "ሦ": "ሶ",
        "ዐ": "አ", "ዑ": "ኡ", "ዒ": "ኢ", "ዓ": "አ", "ዔ": "ኤ", "ዕ": "እ", "ዖ": "ኦ",
        "ኣ": "አ",
        "ፀ": "ጸ", "ፁ": "ጹ", "ፂ": "ጺ", "ጻ": "ጻ", "ፄ": "ጼ", "ፅ": "ጽ", "ፆ": "ጾ",
    }
)

ENGLISH_STOPWORDS = {
    "i", "me", "my", "myself", "we", "our", "ours", "ourselves", "you", "your", "yours",
    "yourself", "yourselves", "he", "him", "his", "himself", "she", "her", "hers", "herself",
    "it", "its", "itself", "they", "them", "their", "theirs", "themselves", "what", "which",
    "who", "whom", "this", "that", "these", "those", "am", "is", "are", "was", "were", "be",
    "been", "being", "have", "has", "had", "having", "do", "does", "did", "doing", "a", "an",
    "the", "and", "but", "if", "or", "because", "as", "until", "while", "of", "at", "by",
    "for", "with", "about", "against", "between", "into", "through", "during", "before",
    "after", "above", "below", "to", "from", "up", "down", "in", "out", "on", "off", "over",
    "under", "again", "further", "then", "once", "here", "there", "when", "where", "why",
    "how", "all", "any", "both", "each", "few", "more", "most", "other", "some", "such",
    "only", "own", "same", "so", "than", "too", "very", "s", "t", "can", "will", "just",
    "now", "d", "ll", "m", "o", "re", "ve", "y", "im", "ive", "also", "get", "got", "one",
    "use", "using", "app", "application", "telebirr", "tele", "birr", "ethio", "telecom",
}

AMHARIC_STOPWORDS = {
    "ነው", "ነዉ", "ናቸው", "ናቸዉ", "ነበር", "ነበረ", "ነኝ", "ነሽ", "ነን", "ናት", "ሆነ", "ሆኖ", "ይሆናል",
    "እና", "ወይም", "ግን", "ነገር", "ላይ", "ውስጥ", "ዉስጥ", "ወደ", "ከ", "ለ", "በ", "የ", "እስከ",
    "ስለ", "እንደ", "ይህ", "ይሄ", "ያ", "እነዚህ", "እነዚያ", "እኔ", "እኛ", "አንተ", "አንቺ",
    "እናንተ", "እሱ", "እሷ", "እነሱ", "ሁሉ", "ብቻ", "ምን", "እንዴት", "ለምን", "መቼ", "የት",
    "ጋር", "ዘንድ", "ብሎ", "ብላ", "ብለው", "አለ", "አሉ", "ያለ", "ሆይ", "እስኪ", "ደግሞ",
    "ቴሌብር", "ቴሌ", "ብር", "አፕ", "አፕሊኬሽን",
}

OROMO_STOPWORDS = {
    "kan", "kun", "kuni", "sun", "suni", "isa", "isaa", "isii", "isaan", "ani", "nuti",
    "ati", "isin", "akka", "irra", "irraa", "keessa", "keessaa", "itti", "fi", "ykn",
    "moo", "waan", "naaf", "nuuf", "kana", "sana", "asi", "achi", "yeroo", "osoo",
    "telebirr", "app", "application",
}

OROMO_MARKERS = re.compile(
    r"\b(?:akkam|baayyee|bayyee|gaarii|gariidha|galatoomi|galatooma|hojjeta|hojjatu|"
    r"fayyadama|fayyadamu|tajaajila|qarshii|maallaqa|babbareedaa|bareeda|rakkoo|"
    r"jabaadha|miti|kuni|keessa|irraa|waan|garuu|dhugaa|jaalladhe|milkaa|"
    r"kheenya|keenya|yaa|namni|akkaataa|guutuu|jalladhaa|uffoytaye)\b",
    re.IGNORECASE,
)

AMHARIC_LATIN_MARKERS = re.compile(
    r"\b(?:betam|konjo|ameseginalehu|ameseginalew|ayseram|ayiseram|ayisram|yemigerim|selam|"
    r"indet|endet|lemin|lemn|neger|melkam|egziabher|meles|alew|negn|gn|eko|iko|"
    r"wededkut|arif|temechegn|tiru|des|yemil|alseram|meserat|lemetekem|tekem|"
    r"bertu|desylale|nachu|nachew|hzbun|hizbun|newu|nwu|birri|leboch|zerafi|andegna)\b",
    re.IGNORECASE,
)

COMMON_ENGLISH_HINTS = {
    "good", "nice", "best", "bad", "work", "works", "working", "worked", "not", "no",
    "slow", "fast", "app", "application", "update", "updated", "problem", "problems",
    "error", "errors", "love", "loved", "like", "great", "poor", "worst", "service",
    "services", "thanks", "thank", "easy", "perfect", "amazing", "wow", "job", "jobs",
    "wallet", "issue", "issues", "lagging", "useful", "helpful", "excellent", "awesome",
    "super", "superapp", "very", "cant", "dont", "cannot", "doesnt", "didnt", "isnt",
    "broken", "crash", "crashes", "crashing", "open", "login", "register", "loan",
    "transfer", "money", "account", "network", "connection", "safe", "secure", "reliable",
    "friendly", "wonderful", "fantastic", "terrible", "horrible", "useless", "trash",
    "cool", "fine", "ok", "okay", "add", "dark", "mode", "please", "fix", "solve",
}

OFFICIAL_REPLY_PATTERNS = re.compile(
    r"(?:dear\s+(?:customer|\w+)|daer\s+\w+|(?:ውድ|ዉድ)\s+ደንበኛች[ንነ]|^ውድ\s+\S+|^ዉድ\s+\S+|"
    r"ሰላም\s+\S+\s*[፤:,]|have a wonderful time!|መልካም ጊዜ ይሁንልዎ|thank you for your feedback|"
    r"thank you for reaching out|thank you for using telebirr!\s*[A-Z]|"
    r"thank you for your (?:kind words|comment)!\s*(?:good day|have)|\^[A-Z][a-z]|"
    r"894\s*ይደውሉ|127\s*ሲደውሉ|በቴሌብር የፌስቡክ ገጽ በመልዕክት)",
    re.IGNORECASE,
)

YOUTUBE_CONTENT_META_PATTERNS = re.compile(
    r"(?:video|tutorial|youtube|subscribe|unsubscribe|sub\s*አድር|ሰብስክራይብ|"
    r"ሸልሙ|ሽልማት|shilimat|ጊፍት|gift|prize|እጣ|10\s*g(?:b)?|10ጊባ|"
    r"በዓል|ትንሳ|መልካም\s*በዓል|welcome|nur\s*memihr|ኑር\s*መምህር|"
    r"make\s*a\s*video|show\s*us\s*in\s*coding|techemari|comments?\s+in\s+the\s+video|"
    r"glazz|be\s+orominya|af\s*somali|tigrigna|english\s*version|amharic\s*version|"
    r"second\s+liker|first\s+liker|thanks?\s+for\s+sharing|good\s+morning|"
    r"happy\s+(?:new\s+year|easter|holiday)|good\s+info|tiru\s+mikir|ጠቃሚ\s*መረጃ|"
    r"nice\s+presentation|thank\s*you\s+for\s+info|thanks?\s+for\s+info|like\s+naaf|anaatu\s+laale|"
    r"አሳየን|አሳዩኝ|እከታተላለሁ|እንኳን\s*(?:አብሮ\s*)?ደስ\s*አለ|"
    r"good\s+luck|you\s+have\s+a\s+talent|\bbroo*\b|wendeme|please\s+elaborate\s+your\s+question|"
    r"ችግሩን\s+እባክህ\s+አብራርተህ|ስለ\s+መግቢያ\s+ፈተና|national\s+graduate\s+admission)",
    re.IGNORECASE,
)

YOUTUBE_NON_TELEBIRR_VIDEO_TITLE = re.compile(
    r"(?:ev\s+charging|ባትሪ\s*መሙያ|great\s+ethiopian\s+run|ታላቁ\s*ሩጫ|teachers.?\s*day|መምህራን\s*ቀን|"
    r"mwc\s+barcelona|zemen\s*gebeya|ዘመን\s*ገበያ|መልካም\s*የትንሣኤ|hacking\s+competition)",
    re.IGNORECASE,
)

TELEBIRR_EXPLICIT_ENTITY = re.compile(
    r"(?:telebirr|tele\s*birr|ethio\s*telecom|ethiotelecom|ቴሌ\s*ብር|ቴሌብር|ኢትዮ\s*ቴሌኮም|ኢቲዮ\s*ቴሌኮም|superapp|super\s*app)",
    re.IGNORECASE,
)

YOUTUBE_EVAL_PATTERN = re.compile(
    r"(?:good|great|best|nice|love|like|awesome|amazing|excellent|fast|easy|wonderful|"
    r"fantastic|delightful|reliable|secure|proud|choice|1st|first\s+one|number\s+one|"
    r"forever|thank|thanks|appreciate|helpful|useful|bad|worst|poor|slow|error|issue|"
    r"problem|fail|broken|useless|scam|crash|not\s+work|doesn.?t\s+work|cannot|can.?t|"
    r"unable|deduct|charge|fee|interest|expensive|annoy|frustrat|disappoint|complain|"
    r"fix|trash|terrible|horrible|ጥሩ|ጡሩ|ምርጥ|አሪፍ|ቀላል|ምቹ|ፈጣን|አስተማማኝ|መልካም|"
    r"በርቱ|ምርጫ|አንደኛ|1ኛ|ቆንጆ|ተመቸኝ|ደስ|ጠቀመኝ|እናመሰግናለን|አመሰግናለሁ|ኩራት|ችግር|"
    r"አይሰራም|መጥፎ|ዘገምተኛ|ቀርፋፋ|ውሸት|ሌባ|አልሰራም|ተበላሸ|እየተበላሸ|አልተሳካም|ስህተት|"
    r"ቆሟል|አያስገባም|አይከፍትም|አይከፈትም|አሰልቺ|ከባድ|ውድ|አስቸገረ|እንቢ|አይመጣልንም|ፍቱልን|"
    r"መስራት\s*አቁሟል|ገቢ\s*አሎነም|አልቻልኩም|አይሰራ|gaarii|gariidha|galatoom|bareeda|"
    r"rakkoo|ayseram|ayisram|alchal|betam|konjo|tiru|melkam|amesegin|des\s*yel|"
    r"jeginoch|kebad|aschemari|uffoyta|andegna|profit)",
    re.IGNORECASE,
)

STORE_OPINION_OR_SERVICE = re.compile(
    r"(?:app|ap|apk|tele|birr|telebirr|ethiotele|telecom|good|gud|gude|nice|nyce|nic|noce|"
    r"best|bast|bad|worst|poor|slow|fast|fatest|easy|esey|great|gr8|love|loved|like|wow|"
    r"super|cool|ok|okay|fine|work|works|working|not|no|never|fix|error|eror|issue|problem|"
    r"crash|crush|open|update|login|pin|otp|pass|password|wifi|data|network|sim|loan|credit|"
    r"money|pay|payment|transfer|bank|bill|fayda|service|setvice|use|useful|helpful|helfull|"
    r"useless|trash|garbage|scam|fake|thank|tnx|thanks|thx|amazing|amaizing|awesome|"
    r"excellent|exellent|fantastic|wonderful|perfect|brilliant|smooth|reliable|safe|secure|"
    r"happy|enjoy|recommend|pls|please|need|want|add|why|how|what|can|cant|cannot|fail|bug|"
    r"lag|hang|freeze|charge|fee|star|favorite|favourite|expensive|greedy|suke|suck|stack|"
    r"stuck|stunning|interesting|friendly|wallet|satisfied|bright|attractive|simple|convenient|"
    r"advantage|number\s*1|top\s*1|100%|well|interested|delete|block|account|balance|receipt|"
    r"save|saving|127|894|ussd|አፕ|ኣፕ|ኣፕሊኬሽን|መተግበሪያ|መተግበሪ|ቴሌ|ብር|ጥሩ|ጡሩ|ደና|ምርጥ|"
    r"አሪፍ|ቀላል|ምቹ|ፈጣን|ቆንጆ|መልካም|በጣም|ችግር|አይሰራም|አይስራም|መጥፎ|አልሰራም|አልከፍትም|"
    r"አይከፈትም|እንቢ|አስቸገረ|ኣስቸገሩን|እናመሰግናለን|አመሰግናለሁ|አወዳቸዋለዉ|ብድር|ፋይዳ|ባንክ|"
    r"ዘራፊ|ሌባ|ውድ|ይማቻቹ|የሚገርም|ሁሉን|በቂ|መሻሻል|ምርጫ|አንደኛ|ደስ|በርቱ|ፓስወርድ|ፓኬጅ|"
    r"ጥቅል|ኖትፊኬሺን|ሎተሪ|ዳታ|ስህተት|ቆሟል|አያስገባም|አሰልቺ|ከባድ|ኩራት|ጠቀመኝ|አስተማማኝ|"
    r"ጠፍቶ|አይመጣልንም|ዘመናዊ|ፅፉፍ|gaarii|gariidha|bayyee|baayyee|baaye|galatoom|"
    r"galtofadhaa|bareeda|baredaadha|rakkoo|ayseram|ayisram|alchal|konjo|betam|tiru|"
    r"arif|nachu|naw|new|kelale|yemigerim|leboch|zerafi|fayadamaa|namatti\s*tola|chemir|"
    r"wudinet|maamileeysu|jalladhaa|jaalladhe|salphisa|jabaadha|anfici)",
    re.IGNORECASE,
)

ETHIOPIC_RE = re.compile(r"[\u1200-\u135F]")
ETHIOPIC_PUNCT_RE = re.compile(r"[\u1360-\u1368]")
URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
MENTION_RE = re.compile(r"@[A-Za-z0-9_]+")
NON_TEXT_RE = re.compile(r"[^\w\u1200-\u135F\s']")
MULTISPACE_RE = re.compile(r"\s+")


def normalize_contracted_negations(text: str) -> str:
    """Normalize common English negative contractions so stemming keeps negation signal."""
    replacements = [
        (r"\bcan't\b", "cannot"),
        (r"\bwon't\b", "will not"),
        (r"\bdon't\b", "do not"),
        (r"\bdoesn't\b", "does not"),
        (r"\bdidn't\b", "did not"),
        (r"\bisn't\b", "is not"),
        (r"\baren't\b", "are not"),
        (r"\bwasn't\b", "was not"),
        (r"\bweren't\b", "were not"),
        (r"\bcouldn't\b", "could not"),
        (r"\bwouldn't\b", "would not"),
        (r"\bshouldn't\b", "should not"),
        (r"\bhaven't\b", "have not"),
        (r"\bhasn't\b", "has not"),
        (r"\bain't\b", "is not"),
    ]
    out = text
    for pat, rep in replacements:
        out = re.sub(pat, rep, out, flags=re.IGNORECASE)
    return out


def identify_language(text: str) -> str:
    """Hybrid language detector tailored for Ethiopian social media comments."""
    eth_chars = len(ETHIOPIC_RE.findall(text))
    latin_words = re.findall(r"[A-Za-z']{2,}", text)
    latin_lower = {w.lower().strip("'") for w in latin_words}

    if eth_chars >= 3:
        if len(latin_words) >= 4:
            return "Mixed (Amharic-English)"
        return "Amharic (Ge'ez)"

    if OROMO_MARKERS.search(text):
        return "Afaan Oromoo"

    if AMHARIC_LATIN_MARKERS.search(text):
        return "Amharic (Transliterated)"

    if latin_lower & COMMON_ENGLISH_HINTS:
        return "English"

    clean_latin = " ".join(latin_words)
    if len(clean_latin) < 4:
        return "Other / Unclassified"
    try:
        lang = detect(clean_latin)
    except LangDetectException:
        return "Other / Unclassified"

    if lang == "en":
        return "English"
    return "Other / Unclassified"


def light_amharic_stem(token: str) -> str:
    """Conservative Amharic prefix/suffix normalization preserving root meaning."""
    t = token.translate(AMHARIC_HOMOPHONE_MAP)
    for pref in ("የተ", "በተ", "ለተ", "ከተ", "እንደ", "ስለ", "የ", "በ", "ለ", "ከ"):
        if t.startswith(pref) and len(t) - len(pref) >= 3:
            t = t[len(pref):]
            break
    for suf in ("አቸው", "ናቸው", "ዎች", "ነው"):
        if t.endswith(suf) and len(t) - len(suf) >= 3:
            t = t[: -len(suf)]
            break
    return t


def preprocess_text(text: str) -> tuple[str, str]:
    """Return (clean_display_text, model_processed_text)."""
    s = unicodedata.normalize("NFKC", str(text))
    s = s.replace("\u200b", "").replace("\u200c", "").replace("\u200d", "")
    s = s.replace("\u2019", "'").replace("\u2018", "'").replace("\u201c", '"').replace("\u201d", '"')
    s = URL_RE.sub(" ", s)
    s = MENTION_RE.sub(" ", s)
    s = normalize_contracted_negations(s)
    s = s.replace("\n", " ").replace("\r", " ")
    clean_display = MULTISPACE_RE.sub(" ", s).strip()

    s_lower = ETHIOPIC_PUNCT_RE.sub(" ", clean_display.lower())
    s_lower = NON_TEXT_RE.sub(" ", s_lower)
    s_lower = s_lower.replace("'", "")
    s_lower = re.sub(r"\b\d+\b", " ", s_lower)
    s_lower = MULTISPACE_RE.sub(" ", s_lower).strip()

    processed_tokens: list[str] = []
    for tok in s_lower.split():
        if ETHIOPIC_RE.search(tok):
            norm_tok = tok.translate(AMHARIC_HOMOPHONE_MAP)
            if norm_tok in AMHARIC_STOPWORDS or len(norm_tok) < 2:
                continue
            stemmed = light_amharic_stem(norm_tok)
            if stemmed not in AMHARIC_STOPWORDS and len(stemmed) >= 2:
                processed_tokens.append(stemmed)
        else:
            if tok in ENGLISH_STOPWORDS or tok in OROMO_STOPWORDS or len(tok) < 2:
                continue
            if tok in {"not", "no", "never", "nor", "neither", "cannot", "without", "hin", "miti"}:
                processed_tokens.append(tok)
            else:
                processed_tokens.append(stemmer.stem(tok))

    return clean_display, " ".join(processed_tokens)


def is_structural_noise(clean_display: str) -> str | None:
    """Detect gibberish, keyboard smashes, foreign/PUA script spam, and CV/promo fragments."""
    s = clean_display.strip()
    letters = re.findall(r"[A-Za-z\u1200-\u135F]", s)
    if len(letters) < 4:
        return "few_letters"
    if re.search(r"[\u4e00-\u9fff\u0400-\u04ff\u0600-\u06ff\ue000-\uf8ff]", s):
        return "foreign_or_pua_script"
    for tok in s.split():
        if len(tok) >= 16 and len(set(tok)) / len(tok) < 0.43:
            return "keyboard_smash"
    if len(re.findall(r"[^\w\s\u1200-\u135F\.,!\?\'\"]", s)) > 6 and len(letters) < 15:
        return "symbol_spam"
    if re.search(
        r"(?:follow me in instagram|marketing and sales management student|invoice date:\[|"
        r"describe your experience operation done|\b(?:i am worker|am hydrologist|"
        r"year(?:s)? (?:military )?experi[ae]nce|actual diploma in a university)\b|"
        r"^galaxy\s+[a-z0-9]+$|^pro max$|^dawlod\s+1\s+1$|^saka\s+\d+$|^0s\s+0$|"
        r"^tele\s*birr\s*(?:super\s*app|supper\s*app)?$|^ay\s+tele$|^super\s*app\s+agent$|"
        r"^sdfyye|^at if tu i p$|^g\.nmv)",
        s,
        re.IGNORECASE,
    ):
        return "spam_bio_or_fragment"
    if len(s.split()) <= 4 and not ETHIOPIC_RE.search(s) and not re.search(r"[aeiouy]", s, re.IGNORECASE):
        return "no_vowels"
    return None


def main() -> None:
    df = pd.read_csv(RAW_PATH)
    stats: dict[str, int | dict] = {"raw_total": int(len(df))}

    # 1. Remove official Ethio Telecom / telebirr agent customer-service replies
    mask_official = df["comment_text"].astype(str).str.contains(OFFICIAL_REPLY_PATTERNS, regex=True)
    stats["removed_official_replies"] = int(mask_official.sum())
    df = df[~mask_official].copy()

    # 2. Preprocess text first so audit inspects normalized clean display text
    clean_displays = []
    processed_texts = []
    for txt in df["comment_text"].astype(str):
        cd, pt = preprocess_text(txt)
        clean_displays.append(cd)
        processed_texts.append(pt)
    df["clean_text"] = clean_displays
    df["processed_text"] = processed_texts

    norm_key = (
        df["clean_text"]
        .str.lower()
        .str.replace(NON_TEXT_RE, " ", regex=True)
        .str.replace(MULTISPACE_RE, " ", regex=True)
        .str.strip()
    )
    df["norm_key"] = norm_key
    df["char_len"] = norm_key.str.len()
    df["word_count"] = norm_key.str.split().str.len()
    df["proc_word_count"] = df["processed_text"].str.split().str.len()

    # 3. Remove empty / emoji-only / <2 word fragments / structural noise / keyboard smashes
    noise_reasons = [is_structural_noise(t) for t in df["clean_text"]]
    mask_short = (df["char_len"] < 4) | (df["word_count"] < 2) | (df["proc_word_count"] < 1) | norm_key.str.fullmatch(r"\d+")
    mask_noise = mask_short | pd.Series([r is not None for r in noise_reasons], index=df.index)
    stats["removed_noise_short_empty_gibberish"] = int(mask_noise.sum())
    df = df[~mask_noise].copy()

    # 4. Strict Institutional Relevance Audit:
    #    - YouTube: remove video/tutorial/giveaway/presenter/holiday meta comments and non-telebirr
    #      event comments; retain only comments directly evaluating Ethio Telecom or telebirr services.
    #    - Google Play & Apple App Store: remove short <=4-word person-name/non-opinion fragments.
    yt_mask = df["source_platform"] == "YouTube"
    yt_text = df["clean_text"].astype(str)
    yt_title = df["post_title"].astype(str)

    yt_drop_content_meta = yt_mask & yt_text.str.contains(YOUTUBE_CONTENT_META_PATTERNS, regex=True)
    yt_drop_non_telebirr_event = (
        yt_mask
        & yt_title.str.contains(YOUTUBE_NON_TELEBIRR_VIDEO_TITLE, regex=True)
        & ~yt_text.str.contains(TELEBIRR_EXPLICIT_ENTITY, regex=True)
    )
    yt_drop_non_eval = yt_mask & ~yt_text.str.contains(YOUTUBE_EVAL_PATTERN, regex=True)
    mask_yt_irrelevant = yt_drop_content_meta | yt_drop_non_telebirr_event | yt_drop_non_eval

    store_mask = df["source_platform"].isin(["Google Play", "Apple App Store"])
    mask_store_non_opinion = (
        store_mask
        & (df["word_count"] <= 4)
        & ~df["clean_text"].astype(str).str.contains(STORE_OPINION_OR_SERVICE, regex=True)
    )

    stats["removed_youtube_content_meta_or_non_eval"] = int(mask_yt_irrelevant.sum())
    stats["removed_store_names_and_non_opinion"] = int(mask_store_non_opinion.sum())
    df = df[~(mask_yt_irrelevant | mask_store_non_opinion)].copy()

    # 5. Deduplicate normalized comment text
    before_dedup = len(df)
    df = df.drop_duplicates(subset=["norm_key"]).copy()
    stats["removed_duplicates"] = int(before_dedup - len(df))

    # 6. Language identification
    df["detected_language"] = [identify_language(t) for t in df["clean_text"]]

    parsed_dt = pd.to_datetime(df["published_at"], errors="coerce", utc=True)
    df["published_year"] = parsed_dt.dt.year
    df["published_month"] = parsed_dt.dt.tz_localize(None).dt.to_period("M").astype(str)

    df = df.drop(columns=["norm_key"]).reset_index(drop=True)
    stats["cleaned_total"] = int(len(df))
    stats["by_platform"] = df["source_platform"].value_counts().to_dict()
    stats["by_channel"] = df["channel_or_app"].value_counts().to_dict()
    stats["by_language"] = df["detected_language"].value_counts().to_dict()

    out_csv = PROC_DIR / "telebirr_cleaned.csv"
    df.to_csv(out_csv, index=False)
    with open(TAB_DIR / "preprocessing_summary.json", "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2, ensure_ascii=False)

    print("=== AUDITED PREPROCESSING SUMMARY ===")
    print(json.dumps(stats, indent=2, ensure_ascii=False))

    # EDA Visualizations
    sns.set_theme(style="whitegrid")
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    plat_counts = df["source_platform"].value_counts()
    sns.barplot(x=plat_counts.index, y=plat_counts.values, ax=axes[0], palette="viridis", hue=plat_counts.index, legend=False)
    axes[0].set_title("Audited Relevant Comments by Source Platform", fontsize=12, fontweight="bold")
    axes[0].set_ylabel("Number of Comments")
    axes[0].set_xlabel("")
    for idx, val in enumerate(plat_counts.values):
        axes[0].text(idx, val + 60, f"{val:,}", ha="center", fontweight="bold")

    lang_counts = df["detected_language"].value_counts().head(6)
    sns.barplot(y=lang_counts.index, x=lang_counts.values, ax=axes[1], palette="mako", hue=lang_counts.index, legend=False)
    axes[1].set_title("Detected Language Distribution", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("Number of Comments")
    axes[1].set_ylabel("")
    for idx, val in enumerate(lang_counts.values):
        axes[1].text(val + 40, idx, f"{val:,}", va="center", fontweight="bold")

    plt.tight_layout()
    plt.savefig(FIG_DIR / "eda_platform_language.png", dpi=200)
    plt.close()

    yr_counts = df["published_year"].dropna().astype(int).value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(8, 4.2))
    sns.barplot(x=yr_counts.index.astype(str), y=yr_counts.values, ax=ax, color="#2a7b88")
    ax.set_title("Audited telebirr Comments by Publication Year", fontsize=12, fontweight="bold")
    ax.set_xlabel("Year")
    ax.set_ylabel("Number of Comments")
    for idx, val in enumerate(yr_counts.values):
        ax.text(idx, val + 40, f"{val:,}", ha="center", fontsize=9, fontweight="bold")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "eda_yearly_distribution.png", dpi=200)
    plt.close()


if __name__ == "__main__":
    main()
