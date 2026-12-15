"""Round 2 of the training data: the meaning errors the COMET labels hardly ever contain.

The first commercial model (configs/tqe_comet.yaml) ranked translations well but let some plain errors
through: an untranslated copy of the source scored above 0.9 every time, and a wrong number or person
usually did too. Its training data is opus-mt output, which almost never makes those mistakes, so the
model had no reason to look for them. This script adds them:

    venv/bin/python src/add_meaning_errors.py      # reads tqe-comet-v1.tsv, writes tqe-comet-v2.tsv

What gets added (the `system` column says which):
  copy        the source sentence handed back untranslated
  unrelated   a good translation of some other sentence
  neighbour   a good translation of a very similar sentence ("Tom is tired" for "Tom is hungry")
  number      one number changed
  negation    a "not" added or taken away
  person      he for she, I for we, brother for sister
  number-ok, negation-ok, person-ok
              the same change made in BOTH languages, so the translation is still right

The part worth understanding is how the edits are placed. If only translations were edited, and always
the same way, a model could learn the look of an edited sentence and never compare the two languages. So:
  - the edit goes into the source or into the translation, at random. The other side is untouched, so
    nothing in either sentence alone says which pair is wrong;
  - every edit goes both ways (he to she, she to he; "not" added, "not" removed);
  - the "-ok" rows carry the same edited sentences with a HIGH score. The only thing that separates
    them from the errors is whether the two sides agree.

Scores. COMET can't label these: it is nearly as blind to them as our model was. They are set by rule:
  copy, unrelated        0.1, nothing of the meaning came across
  neighbour, number, negation, person
                         half the score of the translation the pair was made from (so about 0.45),
                         below a clumsy translation that keeps the meaning (the damaged-input ones
                         average 0.74)
  the "-ok" rows         the score of the translation they were made from

Spanish drops its subject, so "Quiere ir" is he, she or formal you. A person edit is only made where
the Spanish rules the new reading out: an explicit él or ella, a first or third person plural verb
against I/we/they, or a family word.

Every row keeps the split of the pair it came from, and no edited sentence may equal a source in
another split or a sentence of the two hand-made tests (data/register, data/meaning). The round 1 rows
are kept as they are, except for a few dozen in training and validation that give a high score to one
of these very errors (see `contradicts`) or contain a sentence of the hand-written pairs.
"""
import argparse
import csv
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from make_labels import norm, register_sentences  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
COLUMNS = ["id", "lp", "source_set", "system", "src", "mt", "ref", "comet", "chrf", "split", "score"]
ERRORS = ("copy", "unrelated", "neighbour", "number", "negation", "person")
GOOD = 0.88             # edits start from translations COMET scored at least this
NOTHING_RIGHT = 0.1     # score of a copy or an unrelated sentence
HALF_RIGHT = 0.5        # a meaning error keeps this share of the original's score
TIMES = {"number": 3, "negation": 1, "person": 2}     # examples per source sentence; few sentences have a number
# at most this many rows of each kind, over all splits and both directions
PLAN = {"copy": 2000, "unrelated": 1500, "neighbour": 1500, "number": 1500, "negation": 2500, "person": 2500,
        "number-ok": 1500, "negation-ok": 2500, "person-ok": 1500}


def words(pattern: str, flags=re.I) -> re.Pattern:
    return re.compile(r"\b(?:" + pattern + r")\b", flags)


def like(model: str, word: str) -> str:
    """`word` with the capital letter of the word it replaces."""
    return word[0].upper() + word[1:] if model[:1].isupper() else word


def swap_all(text: str, table: dict) -> str:
    """Replace every word of `text` that is in the table, in one pass (so he/she don't swap back)."""
    return words("|".join(map(re.escape, sorted(table, key=len, reverse=True)))).sub(
        lambda m: like(m[0], table[m[0].lower()]), text)


# ---------------------------------------------------------------------------
# Numbers
# ---------------------------------------------------------------------------
EN_NUM = dict(zip("two three four five six seven eight nine ten twelve fifteen twenty thirty forty fifty sixty".split(),
                  (2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 15, 20, 30, 40, 50, 60)))
ES_NUM = dict(zip("dos tres cuatro cinco seis siete ocho nueve diez doce quince veinte treinta cuarenta cincuenta sesenta".split(),
                  (2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 15, 20, 30, 40, 50, 60)))
SMALL, LARGE = [2, 3, 4, 5, 6, 7, 8, 9, 10], [12, 15, 20, 30, 40, 50, 60]
NUMBER = {lang: re.compile(r"(?<![\w.,/:-])(?:\d+(?:[.,]\d+)*|" + "|".join(table) + r")(?![\w/:-]|[.,]\d)", re.I)
          for lang, table in (("en", EN_NUM), ("es", ES_NUM))}


def numbers(text: str, lang: str) -> dict:
    """{digits of the number: match} for the numbers that occur once ("10,000" and "10.000" are both 10000)."""
    found = defaultdict(list)
    for m in NUMBER[lang].finditer(text):
        value = {"en": EN_NUM, "es": ES_NUM}[lang].get(m[0].lower())
        found[str(value) if value else re.sub(r"\D", "", m[0])].append(m)
    return {k: v[0] for k, v in found.items() if len(v) == 1}


def put_number(text: str, m: re.Match, new: str, lang: str) -> str:
    """Write the number `new` where m is, in the same form: a word for a word, separators kept."""
    if m[0].isalpha():
        table = {str(v): k for k, v in (EN_NUM if lang == "en" else ES_NUM).items()}
        out = like(m[0], table[new])
    else:
        digits = iter(new)
        out = re.sub(r"\d", lambda _: next(digits), m[0]) if len(new) == len(re.sub(r"\D", "", m[0])) else new
    return text[:m.start()] + out + text[m.end():]


def edit_number(en: str, es: str, rng: random.Random):
    """Change one number that both sides have. Like every edit here, returns the new English, the new
    Spanish (None if only the English could be changed), whether the two new sentences still translate
    each other, and what was changed into what. None if there is nothing to change."""
    in_en, in_es = numbers(en, "en"), numbers(es, "es")
    shared = [v for v in in_en if v in in_es and v not in ("0", "1") and not v.startswith("0")]
    if not shared:
        return None
    old = rng.choice(shared)
    a, b = in_en[old], in_es[old]
    group = next((g for g in (SMALL, LARGE) if int(old) in g), None)
    if group:
        new = str(rng.choice([n for n in group if str(n) != old and str(n) not in in_en and str(n) not in in_es]))
    elif a[0].isalpha() or b[0].isalpha():
        return None
    else:  # change one digit, so 1962 becomes 1932 or 1967 rather than 5962
        i = rng.randrange(1 if len(old) > 1 else 0, len(old))
        new = old[:i] + rng.choice([d for d in "23456789" if d != old[i]]) + old[i + 1:]
    return put_number(en, a, new, "en"), put_number(es, b, new, "es"), True, ("number", "number")


# ---------------------------------------------------------------------------
# Negation
# ---------------------------------------------------------------------------
# base form: (third person, past). Enough everyday verbs for do-support to come out grammatical.
VERBS = {"like": ("likes", "liked"), "want": ("wants", "wanted"), "know": ("knows", "knew"), "think": ("thinks", "thought"),
         "need": ("needs", "needed"), "have": ("has", "had"), "speak": ("speaks", "spoke"), "live": ("lives", "lived"),
         "work": ("works", "worked"), "understand": ("understands", "understood"), "believe": ("believes", "believed"),
         "go": ("goes", "went"), "come": ("comes", "came"), "see": ("sees", "saw"), "eat": ("eats", "ate"),
         "buy": ("buys", "bought"), "say": ("says", "said"), "tell": ("tells", "told"), "give": ("gives", "gave"),
         "take": ("takes", "took"), "make": ("makes", "made"), "find": ("finds", "found"), "lose": ("loses", "lost"),
         "read": ("reads", "read"), "write": ("writes", "wrote"), "play": ("plays", "played"), "remember": ("remembers", "remembered"),
         "agree": ("agrees", "agreed"), "support": ("supports", "supported"), "help": ("helps", "helped"),
         "call": ("calls", "called"), "leave": ("leaves", "left"), "arrive": ("arrives", "arrived"), "study": ("studies", "studied"),
         "love": ("loves", "loved"), "drink": ("drinks", "drank"), "look": ("looks", "looked"), "seem": ("seems", "seemed"),
         "feel": ("feels", "felt"), "get": ("gets", "got"), "keep": ("keeps", "kept"), "sleep": ("sleeps", "slept"),
         "win": ("wins", "won"), "learn": ("learns", "learned"), "hear": ("hears", "heard"), "meet": ("meets", "met")}
THIRD, PAST = {t: b for b, (t, _) in VERBS.items()}, {p: b for b, (_, p) in VERBS.items() if p != b}
BE = r"(is|are|was|were|am|can|could|will|would|should)"
# words that change or lose their meaning when a negation comes or goes ("I don't have any", "not only")
EN_POLAR = words(r"any|anything|anyone|anybody|anywhere|ever|yet|either|neither|nor|but|only|just|no|nothing|nobody|none|"
                 r"nowhere|never|still|already|some|something|someone|somebody|too|also|until|unless|without|anymore|"
                 r"at all|all|every|everyone|everything|everybody|hardly|both|must|may|might|whether|if")
ES_POLAR = words(r"nunca|nada|nadie|ni|ningún|ninguno|ninguna|tampoco|sino|pero|solo|sólo|solamente|todavía|aún|ya|algo|"
                 r"alguien|algún|alguno|alguna|algunos|algunas|también|hasta|sin|más que|jamás|todo|todos|todas|toda|"
                 r"cada|obstante|apenas|si|ambos|siempre")
ES_VERB = (r"(?:es|son|era|eran|fue|fueron|soy|somos|está|están|estaba|estaban|estoy|estamos|será|serán|sería|puedo|puede|"
           r"pueden|podemos|podía|podría|quiero|quiere|quieren|queremos|quería|tengo|tiene|tienen|tenemos|tenía|tuvo|sé|"
           r"sabe|saben|sabemos|sabía|gusta|gustan|gustaba|gustó|hay|había|hubo|habla|hablo|hablan|vive|vivo|viven|creo|cree|"
           r"creen|creemos|necesito|necesita|necesitamos|entiendo|entiende|he|ha|han|hemos|voy|va|van|vamos|iba|debemos|"
           r"debe|deben|debería|deberías|trabaja|trabajo|conozco|conoce|quiso|pudo|fui|dijo|fuma|bebe|come|recuerdo)")
ES_ADD = re.compile(r"\b((?:(?:me|te|le|les|nos|lo|la|los|las|se) ){0,2})(" + ES_VERB + r")\b", re.I)
EN_WHO = r"(I|you|we|they|he|she|it|Tom|Mary)"


def negate_en(text: str):
    """(edited sentence, "add" or "remove"), or None where there isn't exactly one safe place to do it."""
    if "?" in text or EN_POLAR.search(text) or re.search(r"\blet's\b", text, re.I):
        return None
    nots = re.findall(r"\bnot\b|n't\b|\bcannot\b", text, re.I)
    if len(nots) > 1:
        return None
    if nots:
        for pattern, fix in (
                (r"\bcan(?:not|'t)\b", lambda m: like(m[0], "can")),
                (r"\bwon't\b", lambda m: like(m[0], "will")),
                (r"\b(is|are|was|were|could|would|should|has|had|have)(?:n't| not)\b", lambda m: m[1]),
                (r"\b(am|will|can|'m|'re|'ll) not\b|('m|'re|'ll) not\b", lambda m: m[1] or m[2]),
                (r"\b(?:don't|do not) (\w+)", lambda m: m[1]),
                (r"\b(?:doesn't|does not) (\w+)", lambda m: VERBS.get(m[1], ("", ""))[0]),
                (r"\b(?:didn't|did not) (\w+)", lambda m: VERBS.get(m[1], ("", ""))[1])):
            m = re.search(pattern, text, re.I)
            if m:
                new = fix(m)
                if not new or (m.start() == 0 and re.match(r"do", m[0], re.I)):  # unknown verb, or a command
                    return None
                return text[:m.start()] + new + text[m.end():], "remove"
        return None
    places = list(re.finditer(r"\b" + BE + r"\b(?!')", text))
    if len(places) == 1:
        m = places[0]
        return text[:m.end()] + " not" + text[m.end():], "add"
    if places:
        return None
    m = re.match(EN_WHO + r" (\w+)\b", text, re.I)
    if m:
        who, verb = m[1].lower(), m[2]
        # have, has or had before another verb is part of a longer tense ("has decided")
        if verb in ("have", "has", "had", "got") and re.match(r" (?:\w+ly )?(?:\w+ed|\w+en|to|been|gone|better|had|made|done|lost|found|"
                                                              r"got|come|become|read|said|told|just|long)\b", text[m.end():]):
            return None
        if verb in VERBS and who in ("i", "you", "we", "they") and VERBS[verb][1] != verb:
            return f"{m[1]} don't {verb}{text[m.end():]}", "add"
        if verb in THIRD and who not in ("i", "you", "we", "they"):
            return f"{m[1]} doesn't {THIRD[verb]}{text[m.end():]}", "add"
        if verb in PAST:
            return f"{m[1]} didn't {PAST[verb]}{text[m.end():]}", "add"
    return None


def negate_es(text: str):
    """The same for Spanish: "no" goes before the verb and its pronouns (no me lo dijo)."""
    if re.search(r"[¿?]", text) or ES_POLAR.search(text):
        return None
    nos = list(re.finditer(r"\bno\b ?", text, re.I))
    if len(nos) > 1:
        return None
    if nos:
        m = nos[0]
        rest = text[m.end():]
        if not m[0].endswith(" ") or not re.match(ES_ADD, rest):   # "no" the answer, "no haber ido"
            return None
        if re.match(r"(?:me |te |le |se )?\w+ (?:\w+ )?que\b", rest, re.I) and not re.match(r"(?:sé|sab\w+|teng\w+|tien\w+) ", rest, re.I):
            return None    # "no creo que sea" needs its subjunctive changed as well
        return text[:m.start()] + like(m[0], rest), "remove"
    places = list(ES_ADD.finditer(text))
    # two verbs in a row (puede ser, he ido) are one clause; anything else with two verbs is ambiguous
    if len(places) != 1 or re.search(r"\b(?:el|la|los|las|un|su|mi|tu|de|del|por|para|con|en|a|al)$", text[:places[0].start()].strip(), re.I):
        return None
    m = places[0]
    phrase = m[0] if m.start() else m[0][0].lower() + m[0][1:]
    return text[:m.start()] + like(m[0], "no ") + phrase + text[m.end():], "add"


def edit_negation(en: str, es: str, rng: random.Random):
    """Both sides must agree to begin with, and change the same way. None if either can't be edited."""
    a, b = negate_en(en), negate_es(es)
    if not a or not b or a[1] != b[1]:
        return None
    way = ("add", "remove") if a[1] == "add" else ("remove", "add")
    return a[0], b[0], len(en.split()) <= 20, way      # in a long sentence the two might negate different clauses


# ---------------------------------------------------------------------------
# Who
# ---------------------------------------------------------------------------
HE, SHE = words("he|him|his|himself"), words("she|her|hers|herself")
EL, ELLA = words("él"), words("ella")
TO_SHE = {"he": "she", "him": "her", "his": "her", "himself": "herself"}
TO_HE = {"she": "he", "hers": "his", "herself": "himself"}
# "her" is "him" at the end of a phrase and "his" before a noun
HER_OBJECT = re.compile(r"\bher\b(?=\s*(?:[.,!?;:]|$)|\s+(?:to|and|or|in|on|at|with|for|from|that|as|by|about|a|an|the|if|when|because|"
                        r"again|yesterday|today|tomorrow|now|out|up|so|very|until|than|how|what|why|not|into|off|go|be)\b)", re.I)
COPULA = words(r"es|está|era|estaba|fue|será|parece|parecía|ha sido|había sido|siendo|sea|esté|soy|somos|son|están|eran|"
               r"estaban|sintió|siente|quedó|puso|se \w+|mismo|misma|sol[oa]|junt[oa]s|tan|muy|como")
# (I, we, they): pronouns and the verbs that change with them
PLURALS = {"i": ("we", "they"), "me": ("us", "them"), "my": ("our", "their"), "mine": ("ours", "theirs"),
           "myself": ("ourselves", "themselves")}
ES_PERSON = [t.split() for t in (
    "quiero queremos quieren|tengo tenemos tienen|soy somos son|estoy estamos están|puedo podemos pueden|voy vamos van|"
    "necesito necesitamos necesitan|sé sabemos saben|creo creemos creen|vivo vivimos viven|hablo hablamos hablan|"
    "fui fuimos fueron|hice hicimos hicieron|compré compramos compraron|vi vimos vieron|comí comimos comieron|"
    "tuve tuvimos tuvieron|he hemos han|encontré encontramos encontraron|perdí perdimos perdieron|iré iremos irán|"
    "conozco conocemos conocen|llegué llegamos llegaron|decidí decidimos decidieron|recibí recibimos recibieron|"
    "espero esperamos esperan|pienso pensamos piensan|apoyo apoyamos apoyan|trabajo trabajamos trabajan|"
    "pedí pedimos pidieron|dije dijimos dijeron|leí leímos leyeron|entiendo entendemos entienden").split("|")]
FAMILY = [p.split() for p in ("mother father madre padre|brother sister hermano hermana|son daughter hijo hija|uncle aunt tío tía|"
                              "husband wife marido mujer|grandmother grandfather abuela abuelo|boyfriend girlfriend novio novia").split("|")]


def he_she(en: str, es: str):
    """Only where the Spanish says él or ella: without it, "Quiere ir" is both he and she."""
    if bool(EL.search(es)) == bool(ELLA.search(es)) or bool(HE.search(en)) == bool(SHE.search(en)):
        return None
    if bool(EL.search(es)) != bool(HE.search(en)):
        return None
    if HE.search(en):
        new_en = swap_all(en, TO_SHE)
    else:
        new_en = swap_all(HER_OBJECT.sub(lambda m: like(m[0], "him"), en), {**TO_HE, "her": "his"})
    new_es = None
    if not COPULA.search(es) and not re.search(r"\b\w+(?:ad|id)[oa]\b", es):  # "ella está cansada" would need two edits
        new_es = swap_all(es, {"él": "ella"} if EL.search(es) else {"ella": "él"})
    return new_en, new_es, bool(new_es), ("he", "she") if HE.search(en) else ("she", "he")


def i_we_they(en: str, es: str, rng: random.Random):
    """I, we and they, which a Spanish verb always tells apart. "You" is left alone: "quieren" is also you."""
    sets = [words("I|me|my|mine|myself"), words("we|us|our|ours|ourselves"), words("they|them|their|theirs|themselves")]
    present = [i for i, p in enumerate(sets) if p.search(en)]
    subject = re.match(r"(I|We|They)\b", en)
    if len(present) != 1 or not subject or re.search(r"\b(?:se|hay|uno|yo|nosotros|nosotras|ellos|ellas)\b|\b[mn]os\b", es, re.I):
        return None
    old = present[0]
    new = rng.choice([i for i in range(3) if i != old])
    if words(r"both|all|each other|together|one another|a couple|family|between").search(en):
        return None
    if re.search(r"\b(?:I(?:'m| am| was| became)|as|like|be|become|becoming|being) (?:an?|the) ", en) or \
            re.search(r"\b(?:we|they)(?:'re| are| were) (?:\w+ )?\w+s\b", en, re.I):
        return None        # "we're a translator", "I am doctors"
    table = {}
    for one, (us, them) in PLURALS.items():
        forms = (one, us, them)
        table[forms[old]] = forms[new]
    be = [{"am": "are", "'m": "'re", "was": "were"}, {"are": "am", "'re": "'m", "were": "was"}]
    out = en
    if (old == 0) != (new == 0):
        fix = be[0] if old == 0 else be[1]
        out = re.sub(rf"\b({subject[0]})( am| are| was| were|'m|'re)\b",
                     lambda m: m[1] + (" " if m[2][0] == " " else "") + fix.get(m[2].strip(), m[2].strip()), out, flags=re.I)
    out = words("|".join(table)).sub(lambda m: (lambda w: "I" if w == "i" else w)(
        table[m[0].lower()] if m.start() else like(m[0], table[m[0].lower()])), out)
    if new != 0:
        out = re.sub(r"^i\b", "I", out)
    # the Spanish only when one verb from the table carries the person, and nothing else does
    hits = [(m, forms) for forms in ES_PERSON for m in words(forms[old]).finditer(es)]
    new_es = None
    if len(hits) == 1 and not re.search(r"\b(?:mi|mis|me|nuestr\w+|su|sus|nos|les|ser|como|junt[oa]s)\b|"
                                        r"\b(?:el|un|al|del|su|mi) (?:trabajo|apoyo)\b|\b\w+(?:[aeií]r(?:me|nos|se)|(?:ad|id)[oa]s?)\b", es, re.I):
        m, forms = hits[0]
        # after ser and estar an adjective would have to agree; "estoy leyendo" and "soy de Cuba" are safe
        if forms[0] not in ("soy", "estoy", "fui") or re.match(r" (?:\w+ndo|a|de|en)\b(?! (?:los|las) )", es[m.end():]):
            new_es = es[:m.start()] + like(m[0], forms[new]) + es[m.end():]
    # only one Spanish verb was changed, so a second one ("they said they'd come") would be left behind
    single = sum(len(p.findall(en)) for p in sets) == 1
    ok = bool(new_es) and single and not re.search(r"\b(?:que|y|e|o|pero|porque|cuando|si|mientras|tod[oa]s)\b|[,;:]", es, re.I)
    return out, new_es, ok, (("I", "we", "they")[old], ("I", "we", "they")[new])


def family(en: str, es: str, rng: random.Random):
    if HE.search(en) or SHE.search(en) or EL.search(es) or ELLA.search(es):
        return None
    for a_en, b_en, a_es, b_es in rng.sample(FAMILY, len(FAMILY)):
        for old_en, new_en, old_es, new_es in ((a_en, b_en, a_es, b_es), (b_en, a_en, b_es, a_es)):
            if not (words(old_en).search(en) and words(old_es).search(es)) or words(new_en).search(en) or words(new_es).search(es):
                continue
            out_es = None
            if not COPULA.search(es) and re.search(rf"\b(?:mi|tu|su) {old_es}\b", es, re.I) \
                    and not re.search(rf"\b\w+(?:ad|id)[oa]\b|\ba (?:mi|tu|su) {old_es}|\b{old_es} \w+[oa]\b", es, re.I):
                out_es = swap_all(es, {old_es: new_es})
            return swap_all(en, {old_en: new_en}), out_es, bool(out_es), (old_en, new_en)
    return None


def edit_person(en: str, es: str, rng: random.Random):
    return he_she(en, es) or family(en, es, rng) or i_we_they(en, es, rng)


EDITS = {"number": edit_number, "negation": edit_negation, "person": edit_person}


# ---------------------------------------------------------------------------
# Whole-sentence errors
# ---------------------------------------------------------------------------
SMALL_WORDS = set("a an the to of in on at for and or is are was were be been do does did i you he she it we they my your his her "
                  "their our this that there me him them us not with de la el los las un una en a y o que es son se su sus mi mis tu "
                  "lo le por para con no del al me te nos muy ha he don t s re ll ve d m doesn didn isn aren won can couldn "
                  "wasn what qué how where when there here está es son eso esto as if so just very will would".split())


def content(text: str) -> frozenset:
    return frozenset(w for w in norm(text).split() if w not in SMALL_WORDS)


def neighbours(rows: list[dict], rng: random.Random) -> list[tuple[dict, dict]]:
    """Pairs of rows (one split, one direction) whose sources share at least half their content words
    and whose translations each have a content word the other lacks: alike, but not paraphrases. Only
    Tatoeba, whose sentences are short and concrete; two Europarl thank-yous mean the same."""
    rows = [r for r in rows if r["source_set"] == "tatoeba"]
    bags = [(content(r["src"]), content(r["mt"]), content(r["ref"])) for r in rows]
    by_word = defaultdict(list)
    for i, (s, _, _) in enumerate(bags):
        for w in s:
            by_word[w].append(i)
    out = []
    for i in rng.sample(range(len(rows)), len(rows)):
        s, m, ref = bags[i]
        if not 2 <= len(s) <= 12:
            continue
        # sorted, because a set's order changes from run to run and this file must come out the same
        shared = Counter(j for w in sorted(s) if len(by_word[w]) < 400 for j in by_word[w] if j != i)
        best = [j for j, n in shared.most_common(20)
                if n / len(s | bags[j][0]) >= 0.5 and s != bags[j][0]
                and (m - bags[j][1]) and (bags[j][1] - m) and (ref - bags[j][2]) and (bags[j][2] - ref)]
        if best:
            out.append((rows[i], rows[best[0]]))
    return out


# ---------------------------------------------------------------------------
# Putting it together
# ---------------------------------------------------------------------------

def sides(row: dict) -> tuple[str, str]:
    """(English, Spanish) of a row, whichever way it was translated."""
    return (row["mt"], row["src"]) if row["lp"] == "es-en" else (row["src"], row["mt"])


def straight(text: str) -> str:
    """"don’t" as "don't", so the patterns need only one apostrophe."""
    return re.sub(r"(?<=\w)’(?=\w)", "'", text)


def from_sides(row: dict, en: str, es: str) -> tuple[str, str]:
    """(source, translation) again."""
    return (es, en) if row["lp"] == "es-en" else (en, es)


def contradicts(row: dict) -> bool:
    """A round 1 row that gives a high score to an error this script labels low: he for an explicit
    ella, or a short sentence that lost its only negation."""
    if row["comet"] < 0.8:
        return False
    en, es = sides(row)
    en = straight(en)
    el, ella, he, she = (bool(p.search(t)) for p, t in ((EL, es), (ELLA, es), (HE, en), (SHE, en)))
    if (ella and not el and he and not she) or (el and not ella and she and not he):
        return True
    if len(row["src"].split()) > 10 or re.search(r"[?¿,]", en + es):
        return False
    negative_en = re.search(r"\b(?:no|not|never|nothing|nobody|none|neither|nor|without|cannot|nowhere|hardly|barely|stop|"
                            r"out|gone|but|seldom|rarely|ignor\w*|\w+less|non|refuse\w*|fail\w*|lack\w*|miss\w*|doubt\w*|"
                            r"hate\w*|only|until|long|un\w+|dis\w+|im\w+|in\w+|ir\w+)\b|n't\b", en, re.I)
    negative_es = re.search(r"\b(?:no|nunca|nada|nadie|ni|ningun\w*|ningún|tampoco|sin|jamás|apenas|solo|sólo|hasta|dej\w+|falt\w+|"
                            r"neg\w+|odi\w+|dud\w+|des\w+|in\w+|im\w+|ir\w+)\b", es, re.I)
    return bool(re.search(r"\bno\b", es, re.I) and not negative_en) or \
        bool(re.search(r"\bnot\b|n't\b", en, re.I) and not negative_es)


def balanced(pool: list[dict]) -> list[dict]:
    """Every change as often as its reverse. Most sentences say "I", so without this the edited ones are
    full of "they", and "they" alone would look like an error. Only the person edits need it: nearly
    every number and negation edit has its "-ok" twin, which balances them already."""
    count = Counter(r["way"] for r in pool)
    left = {way: min(n, count[way[::-1]]) for way, n in count.items()}
    out = []
    for r in pool:
        if left[r["way"]]:
            left[r["way"]] -= 1
            out.append(r)
    return out


def pair_sentences() -> set:
    """Every sentence of the hand-written test (src/meaning_eval.py), normalised."""
    with open(ROOT / "data/meaning/pairs.tsv", encoding="utf-8") as f:
        return {norm(r[k]) for r in csv.DictReader(f, delimiter="\t") for k in ("src", "right", "wrong")}


def build(rows: list[dict], held: set, seed: int) -> list[dict]:
    """The new rows. `held` is the sentences of both hand-made tests (normalised)."""
    rng = random.Random(seed)
    home = {norm(r["src"]): r["split"] for r in rows}                  # which split a source belongs to
    taken = {(norm(r["src"]), norm(r["mt"])) for r in rows}
    good = [r for r in rows if r["comet"] >= GOOD and r["system"] != "noisy"]
    rng.shuffle(good)
    made = defaultdict(list)

    def add(kind: str, row: dict, src: str, mt: str, score: float, way: tuple = ("", "")) -> None:
        key = (norm(src), norm(mt))
        if key in taken or home.get(key[0], row["split"]) != row["split"] or held & set(key):
            return
        taken.add(key)
        made[kind].append({**row, "system": kind, "src": src, "mt": mt, "comet": "", "chrf": "", "score": round(score, 4), "way": way})

    used = Counter()
    for r in good:
        en, es = sides(r)
        curly = straight(en) != en
        for kind, edit in EDITS.items():
            for _ in range(TIMES[kind]):
                if used[kind, norm(r["src"])] == TIMES[kind]:
                    break
                new = edit(straight(en), es, rng)
                if not new:
                    break
                used[kind, norm(r["src"])] += 1
                new_en, new_es, both, way = new
                if curly:
                    new_en = new_en.replace("'", "’")
                add(kind, r, *from_sides(r, *rng.choice([(new_en, es)] + [(en, new_es)] * bool(new_es))), HALF_RIGHT * r["comet"], way)
                if both:
                    add(kind + "-ok", r, *from_sides(r, new_en, new_es), r["comet"])

    once = list({norm(r["src"]): r for r in good}.values())
    for r in once:
        # a copy is only wrong where a translation was needed: not for names, "OK" or a web address
        if len(r["src"].split()) >= 4 and len(content(r["src"]) & content(r["ref"])) <= 0.34 * len(content(r["ref"])):
            add("copy", r, r["src"], r["src"], NOTHING_RIGHT)
    groups = defaultdict(list)
    for r in once:
        groups[r["lp"], r["split"]].append(r)
    for group in groups.values():
        by_length = sorted(group, key=lambda r: (len(r["src"]), r["src"]))     # so length gives nothing away
        for i, r in enumerate(by_length):
            other = by_length[(i + rng.randint(5, 40)) % len(by_length)]
            if not content(r["src"]) & content(other["src"]) and not content(r["mt"]) & content(other["mt"]):
                add("unrelated", r, r["src"], other["mt"], NOTHING_RIGHT)
        for r, other in neighbours(group, rng):
            add("neighbour", r, r["src"], other["mt"], HALF_RIGHT * r["comet"])

    out = []
    for kind, most in PLAN.items():
        pool = made[kind]
        rng.shuffle(pool)
        out += (balanced(pool) if kind == "person" else pool)[:most]
    for n, r in enumerate(out):
        r["id"] = f"M{n:06d}"
        r.pop("way", None)
    return out


def read(path: Path) -> list[dict]:
    with open(path, encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE, escapechar="\\"))
    for r in rows:
        r["comet"] = float(r["comet"])
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--labels", default=str(ROOT / "data/processed/tqe-comet-v1.tsv"), help="round 1, from make_labels.py")
    ap.add_argument("--out", default=str(ROOT / "data/processed/tqe-comet-v2.tsv"))
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    rows = read(Path(args.labels))
    held, pairs = register_sentences() | pair_sentences(), pair_sentences()
    kept = [{**r, "score": r["comet"]} for r in rows if r["split"] == "test"
            or not (contradicts(r) or {norm(r["src"]), norm(r["mt"])} & pairs)]
    new = build(rows, held, args.seed)
    with open(args.out, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS, delimiter="\t", quoting=csv.QUOTE_NONE, escapechar="\\")
        w.writeheader()
        w.writerows(kept + new)
    print(f"{len(rows)} round 1 rows, {len(rows) - len(kept)} left out, {len(new)} added:")
    for kind in PLAN:
        c = Counter((r["lp"], r["split"]) for r in new if r["system"] == kind)
        print(f"  {kind:12} {sum(c.values()):5}   " + "  ".join(f"{lp} {s} {c[lp, s]}" for lp in ("es-en", "en-es") for s in ("train", "validation", "test")))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
