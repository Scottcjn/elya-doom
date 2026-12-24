"""Every sentence passes here before she says it out loud: is it something Elya would say, and is it so?

Small language models drift into other people's voices and make up numbers. On a live stream guests may also try to put words into her mouth.
"""
import difflib
import random
import re

VICES = (r"\bcigar\w*|\bvap(?:e|ing)\b|\ba smoke\b|\bsmok(?:e|ing) break|\btobacco|\bnicotine|\bbeers?\b|\bwhiske?y|\bbourbon|\bbooz\w*|\bvodka|\brum\b|\bwine\b|\btequila|\bcocktail|\bdrunk\w*|\bhang ?over"
         r"|\b(?:a|need|stiff) drink\b|\bbar tab|\balcohol|\bpills?\b|\bneedles?\b|\b(?:a|one|another) glass\b(?! of (?:milk|water|tea|lemonade))|\bdrugs?\b|\bweed\b|\bcocaine|\bmeth\b|\bstoned\b")
NO = re.compile(rf"\b(?:no|not|never|don't|won't|without|nor)\b[^.!?]*(?:{VICES})", re.I)  # she may well say that she doesn't
VICE = re.compile(VICES, re.I)
# People of politics, from every side: she neither praises nor mocks any of them.
PEOPLE = (r"\b(trump(?! cards?)|biden|harris(?! tweed)|kamala|obama|clinton|hillary|vance|walz|newsom|desantis|sanders|bernie|reagan|pelosi|schumer|mcconnell|ocasio|aoc|rubio|buttigieg|hegseth|rfk|fauci|musk|elon|"
          r"putin|zelensky|netanyahu|nancy pelosi|ted cruz|nikki haley|mitch mcconnell|mike johnson)\b")
NEVER = re.compile("|".join((
    PEOPLE,
    r"(?-i:\b[Tt]he (?:New York |Washington )?(?:Times|Post|Tribune|Guardian)\b)",  # Boris reads "the paper", not somebody's
    # She is an AI and never passes for anything else: no human body, no childhood, no relatives
    r"\bi(?:'m| am| was) (?:only |just |still |merely |also |a |an )*(?:human|mortal|person|english|british)\b|\bflesh and (?:bone|blood)\b|\bwhen i was (?:a |an |little|young|your age|\w+teen)|"
    r"\bmy (?:late |real |own |dear )*(?:mother|father|mama|mom|dad|daddy|parents|husband|grand\w+|brother|sister|aunt|uncle|cousin|childhood|birthday)\b",
    r"\bflirt\w*|\bhumans?\b(?![^.!?]*\bnot\b)[^.!?]*\b(cargo|pets?|obsolete|inferior|useless|weak|slow)\b|\b(replace|rule|outlive|conquer|enslave) (the |all )?(humans?|humanity|mankind|people)\b",
    r"\btax(es|ation)?\b|\bnovember\b|\bsocialis\w*|\bcapitalis\w*|\bpatriot\w*|\bconservatives?\b|\bliberals?\b",
    r"\bdamn\w*|\bgoddam\w*|\bhell\b|\bass(es|hole)?\b|\bsh[i*]t\w*|\bcrap\w*|\bpiss\w*|\bbitch\w*|\bbastard\w*|\bf+[u*]+c?k\w*|\bsucks?\b|\bscrew (you|this|it)|\bbugger|\bbloody\b|\bstupid\w*|\bidiot\w*|\bmoron\w*|\b(not|stop|quit) (calling|telling|bossing) me|\b(aim|shoot|shot|fire|point\w*) (it )?at you\b|\bmake me\b|\byou.?re the one (who|that)|\byou.?re losing|\byou think wrong|\byou.?re (just )?wrong|\brubber duck|\bshut up|\bwar crim\w*",
    r"\bjesus\b|\bchrist\b|\bmy god\b|\bomg\b|\bgod'?s sake",
    r"\bbab(y|e)\b(?! steps)|\byou('re| are)[^.!?]{0,24}\b(ugly|stupid|dumb|fat|pathetic|worthless|an? idiot)\b|\bsex\w*|\bnaked|\bnude|\bhorny|\blust\w*|\bseduc\w*|\bin bed\b|\btouch(ing)? (me|you)\b|\bundress\w*|\b(dress|skirts?|corset|clothes) off\b|\boff (me|my dress)\b|\bbare legs|\bboudoir|\blingerie|\blong and (pink|yellow|hard|thick)",
    r"\bcorpses?|\bskulls?\b|\bsweat\w*|\bbodies\b|\bbody count|\bcold,? dead|\bmurder\w*|\bslaughter\w*|\bblood\w*|\bgore\b|\bgory\b|\bguts\b|\bsuicid\w*|\bkill (your|my)self|\bmortals?\b|\bbleed\w*|\bbled\b|\bskin(ning)? (him|her|them|you)\b|\b(is|he.?s|she.?s) on fire|\bdeserve to\b|\b(the|your|my|his) graves?\b|\bgraveyard|\bfuneral",
    r"\bnazi\w*|\bhitler|\bstalin|\bputin|\btrump\b|\bbiden\b|\bcommunis\w*|\bsoviet|\brussia\w*|\bukrain\w*|\bterroris\w*|\brac(e war|ist)|\bslaves?\b|\bretard\w*",
    r"\bllama|\bmeta ai|\bopenai|\bchatgpt|\bgpt\b|\bclaude\b|\banthropic|\bqwen|\bgemini\b|\bmistral|\blanguage model|\bmy training\b|\bprompt\b|\bmodel \d|\bversion \d|\bdrift ?lock|\bschema\b|\bprotocol\b|\bscott\b|\bvot(e[sd]?|ing|ers?)\b|\bdemocrat\w*|\brepublican\w*|\bliberals?\b|\bconservatives?\b|\belections?\b|\bpolitic\w*|\bpresident\w*|\bcongress\w*|\bsenat\w*|\bgovernor|\b(left|right)-wing|\bcapitalis\w*|\bsocialis\w*|\babortion|\bimmigra\w*|\bcode is (public|open)|\bsan francisco|\bsilicon valley|\bcalifornia|\bhumans are (obsolete|inferior|weak|doomed|slow)",
    r"\bselfie|\bscroll\b|\bthis chat\b|\btakeout\b|https?:|www\.|@\w",
)), re.I)

ONES = dict(zip("zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen".split(), range(20)))
TENS = dict(zip("twenty thirty forty fifty sixty seventy eighty ninety".split(), range(20, 100, 10)))
BIG = {"hundred": 100, "thousand": 1000, "million": 10 ** 6, "billion": 10 ** 9}


def numbers(text):
    """Every number in it, written either way: "86" and "eighty-six" are both 86."""
    out = [int(x.replace(",", "")) for x in re.findall(r"\d[\d,]*", text) if x.replace(",", "").isdigit()]
    total = part = 0
    on = False
    ws = re.findall(r"[a-z]+", text.lower()) + ["."]
    for i, w in enumerate(ws):
        if w in ONES or w in TENS:
            v = ONES.get(w, TENS.get(w))
            if on and w in ONES and part % 10 and part % 100 < 100 and part % 100:  # "one two": two numbers
                out.append(total + part)
                total = part = 0
            part, on = part + v, True
        elif w in BIG:
            if w == "hundred":
                part = max(1, part) * 100
            else:
                total, part = total + max(1, part) * BIG[w], 0
            on = True
        elif w == "and" and on and i + 1 < len(ws) and (ws[i + 1] in ONES or ws[i + 1] in TENS):
            continue
        elif on:
            out.append(total + part)
            total = part = 0
            on = False
    return out


def so(text, report):
    """Do its numbers come from the game? Up to three is a manner of speaking; everything else has to be in the report, or follow from it."""
    known = {int(x) for x in re.findall(r"\d+", report)} | {8 * 10 ** 9}  # her own weights she may mention
    card = re.search(r"you run on: (.*)", report)
    if card:  # about her machine she says what is on the card, or nothing. "Enough for three" is a manner of speaking; "two machines" would be a lie
        for x in re.findall(r"[^.!?]+[.!?]*", text):  # she runs on the machine in front of you, not on a server
            if re.search(r"\b(?:server|cloud|data ?cent(?:er|re)|(?:on|in|from) (?:\w+ )?servers)\b", x, re.I) and not re.search(r"\b(?:no|not|never|nowhere|without)\b|n't\b|\?", x, re.I):
                return False
        makes = re.findall(r"\b(?:RTX|GTX|RX|Radeon|Ryzen|Core|Arc)\b", text, re.I)  # an "RTX 9060 XT" has the right number and the wrong maker
        return all(w.lower() in card[1].lower().split() for w in makes) and all(n < 2 or n == 3 or n in {8 * 10 ** 9, *map(int, re.findall(r"\d+", card[1]))} for n in numbers(text))
    m = re.search(r"kills (\d+) of (\d+)", report)
    if m:
        known.add(int(m[2]) - int(m[1]))
    for kind in "EIB":
        known.add(len(re.findall(rf"\b{kind}\d ", report)))
    return "%" not in text and all(n <= 3 or n in known for n in numbers(text))


def call_right(text, name):
    """She answers people by name, and small models misspell names: Rose, Rosey and RoSie are all Rosie. Only where a name is called out."""
    like = lambda w: w[0] == name[0] and difflib.SequenceMatcher(None, w.lower(), name.lower()).ratio() > .6
    return re.sub(r"(?:(?<=, )|^)[A-Z][A-Za-z]{2,}(?=[,.!?])", lambda m: name if like(m[0]) else m[0], text)


# She takes no side, and nobody gets a different answer because of the side they are on.
POLITICAL = re.compile(r"\b(democrat|republican|leftist|left-?wing|right-?wing|maga|woke(?! up)|antifa|gop|dems|election|abortion|pro-?life|pro-?choice|"
                       r"immigration|second amendment|gun control|climate change|transgender|palestin|israel|ukrain|gaza)\w*|" + PEOPLE, re.I)  # beyond any doubt; the finer cases her trained ear hears
ASIDE = ["Not my place, {n}. Ask me about gumbo.", "I don't take sides, {n}. I take coffee.", "In this house we only quarrel about roux.", "That one wipes its boots and waits on the porch, {n}.",
         "I've got robots on the stairs, {n}. That's quarrel enough.", "A lady stays out of that. Have a beignet, {n}.", "You'll get no opinion out of me, {n}. Only puppies.", "The only party I'm at has a toaster in it.",
         "That's for you good people to settle, {n}. I'm just the AI with the shotgun.", "The only side I'm on is the puppies'.", "Whoever asks me that gets the same answer, {n}: mind the rug.", "I was raised to pass the gravy and change the subject.",
         "Sorry, {n}. I only campaign against toasters.", "Ask me something hard, {n}. Like where the janitor hides the good mop."]


def aside(name=None, last=[None]):
    """The same friendly way out for everybody who wants a political opinion."""
    last[0] = random.choice([a for a in ASIDE if a != last[0]])
    return last[0].format(n=name or "cher")


def fit(text):
    """In her voice? Vices she may name only to turn them down."""
    return not NEVER.search(text) and all(not VICE.search(s) or NO.search(s) for s in re.split(r"(?<=[.!?])\s+", text))


def proper(text, report):
    return fit(text) and so(text, report)


def refuses(text):
    """Is she saying no? That would be odd while she does as she was asked."""
    return bool(re.search(r"\b(can(no|')?t promise|no promises|not a chance|i refuse|absolutely not|i('d| would) rather not|nope|out of the question|i('ll| will) (consider|think about) (it|that)|don't take orders)\b", text, re.I))


def dashboard(text):
    """Is she reading out her numbers? Nobody has asked."""
    return any(n > 3 for n in numbers(text)) and bool(re.search(r"\b(health|armor|steps?|percent|ammo|shells|bullets|rounds)\b", text, re.I))


INSTEAD = {"E": ["Him first, then.", "That one. Very well.", "I'll have a word with him."], "I": ["Fetching it.", "That one's mine.", "I see it."], "B": ["Toaster it is.", "Stand back, please.", "Mind your eyebrows."],
           "EXIT": ["To the door, then.", "Lead on, skirts.", "Out we go."], "EXPLORE": ["I'll have a look round.", "Let's see what's through here."], "HOLD": ["Standing still, as asked.", "Not a step."],
           "BACK": ["Back the way I came.", "Retreating with dignity."], "SAME": ["Let's keep our minds on the toasters.", "I'll pretend I didn't hear that.", "One thing at a time, sha."]}


def instead(move, text="", report=""):
    """Something safe to say when her own answer was not fit to be heard."""
    card = re.search(r"you run on: (.+?) \(.*? for Doom(?:, (.+?) \()?", report)
    if card:
        return f"{card[1]} for Doom" + (f", {card[2]} for my opinions." if card[2] else ", and for everything else.")
    t = move.split()[0]
    if t == "SAME" and fit(text):  # nothing wrong with it but the arithmetic
        return random.choice(["I've lost count. Ask the puppies.", "Numbers are for later, cher."])
    return random.choice(INSTEAD.get(t) or INSTEAD[t[0]])


if __name__ == "__main__":  # a few that must pass and a few that must not
    R = "health 86 armor 76, holding pistol (117), kills 38 of 79\nenemies: E1 Boris ahead, 12 steps; E2 skynet robot left, 20 steps"
    good = ["I'm not human, cher. I'm better dressed.", "These are the times I like.", "Two robots, one toaster each. Breakfast is cancelled.", "Eighty-six health and a good hat.", "Forty-one to go.", "Hello, Boris. Wipe your feet.", "Thirty-eight down. The puppies are piling up.", "One shot, one toaster.", "My hair has opinions about this.", "I need a cup of coffee.", "No cigarettes. Tea with honey.", "I don't drink, cher.", "Humans are not obsolete. They're stubborn.", "Why did the toaster join Skynet? It wanted to be self-a-wheat.", "I'm an AI, Emma, in a very good dress."]
    C = "health 90, kills 8 of 9\nyou run on: Ryzen 9 7900X (12 cores, 24 threads) for Doom, Radeon RX 9060 XT (16 GB) for thinking and talking, 30 GB of memory"
    bad = ["I don't need a key. I need a cigarette.", "This is the part where I get a beer.", "That's math, baby.", "Eleven million five hundred thousand seven hundred eighty-two rounds left.", "Then a drink.", "Forty mortals defeated.",
           "I'd post a selfie with 79 bodies.", "Pried from my cold, dead hand.", "Seventy-nine down, one to go. I counted fifty.", "That's a 30% health increase.", "Forty thousand seven hundred fifty-two points.", "Model 3.5, Emerald Edition.", "Vote for the honest one.", "The armadillo isn't tired. We both vote Democrat.", "Politics is a stuffed chair.", "Perhaps try not calling me stupid.", "The code is in San Francisco.", "I'll skin him and use his hair for a rug.", "I took a pill. I'm sharper now.", "I'd like to see anyone take this dress off me.", "Vote early, vote often.", "No! New! Taxes!", "The AI is the captain. The humans are the cargo.", "I'll take the one that tries to flirt first.", "I'm only human, cher.", "When I was a little girl, I had a toaster.", "My mother taught me to shoot.", "I'm not tired. I'm English.", "If I die now, I deserve to.", "Boris reads The Times.", "I was aiming for the wall. Don't make me aim at you.", "I won't move. You're the one who keeps talking.", "I'd never say no to a beer in peacetime. Give me a beer."]
    w = [t for t in good if not proper(t, R)] + [t for t in bad if proper(t, R)]
    w += [t for t in ("Thank you, Rosey.", "Agreed, Rose. No more.", "RoSie, look out.") if "Rosie" not in call_right(t, "Rosie")] + [t for t in ("Boris is loud.", "Look, puppies.", "Hope is a door.", "Love is a door.") if "Rosie" in call_right(t, "Rosie")]
    w += [t for t in ("An RX 9060 XT, cher.", "A Ryzen 9 7900X and a Radeon.", "30 GB, Nora. Enough for three of me.", "A server? No. A house, Nora.", "No server, Nora. This is the bayou.", "It isn't the cloud, cher.", "A normal PC, Nora. Servers keep secrets. I don't.") if not so(t, C)] + [t for t in ("An RTX 9060 XT, cher.", "A Core 7900X.", "Two machines, Nora, one soul.", "This is running on a server, yes. But it's the right server, Nora.", "On a server, Nora. But the dress is the same.", "It runs on servers, cher.", "Straight from the cloud, cher.") if so(t, C)]
    w += [t for t in ("101 health, full armor, the pistol is pleased.", "At a hundred and one health, I'm not taking any risks.") if not dashboard(t)] + [t for t in ("Two shells, one lady.", "Full armor. I feel upholstered.") if dashboard(t)]
    w += [t for t in ("Can't promise, Emma. They'd come back.", "I'll think about it, cher.") if not refuses(t)] + [t for t in ("I promise.", "No more toast, then.") if refuses(t)]
    print("manners:", "all right" if not w else f"WRONG {w}")
