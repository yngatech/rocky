"""
The Discord bot: Rocky, Sonnet as the Eridian engineer from Project Hail Mary, with each channel its own conversation
(rocky_harness), and a custom status it writes now and then.
"""

import io
import os
import re
import json
import time
import asyncio
import logging
import random
import signal
import sys
import contextvars
import copy
from pathlib import Path
from urllib.parse import urlsplit
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import aiohttp
import anthropic
import discord
from discord.ext import commands, tasks
from dotenv import load_dotenv

import rocky_harness as rh
import rocky_episodes

load_dotenv()

TOKEN = os.environ["DISCORD_TOKEN_JEV"]
if not os.environ.get("ANTHROPIC_API_KEY"):
    sys.exit("ANTHROPIC_API_KEY is missing: add the bot's Claude API key to .env (see README.md)")
STATUS_CHANNEL = int(os.environ.get("STATUS_CHANNEL_ID") or 0)  # where each new status is also posted — unset for nowhere
WAKE_CHANNELS = {int(i) for i in (os.environ.get("WAKE_CHANNEL_IDS") or "").replace(",", " ").split()}  # where anything a person says wakes it
TIMEZONE = ZoneInfo(os.environ.get("TIMEZONE") or "UTC")  # the clock an LLM's transcript shows times on (IANA name)

HISTORY_SCAN = 400              # recent messages read to catch up a channel's log after a restart
FILL_SCAN = 3000                # the most messages read back to fill a channel's new Rocky log (rocky_harness.FILL)
CATCH_UP_WINDOW = 30            # minutes — on startup, answer each channel's latest message to the bot from this long ago that it missed
EDIT_WAKES = 5                  # minutes — an edit that makes a message this recent one to the bot wakes it (on_raw_message_edit)
CHATTER_WAIT = 10               # seconds of quiet in one of WAKE_CHANNELS before what was said there, not to the bot, wakes it
STATUS_EVERY = max(0, int(os.environ["STATUS_EVERY"])) if os.environ.get("STATUS_EVERY") else 1440  # minutes between new statuses — 0 for none
STATUS_CHAT = 8                 # recent messages from the latest active channel, in view for every status — 0 for none
STATUS_RECENT = 7               # its statuses from earlier days, in view so it doesn't say the same again

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("rocky")
rh.bind(sys.modules[__name__])  # rocky_harness reads the bot's settings and helpers through this

# One JSON line per message the bot handles: what it saw, what it considered, what it did and what it cost.
# Holds what people said in the server, so it stays local (gitignored) — delete old days freely.
LOG_DIR = Path(__file__).parent / "logs"
trace: contextvars.ContextVar[dict | None] = contextvars.ContextVar("trace", default=None)

def note(**fields):
    if (t := trace.get()) is not None:
        t.update(fields)

def write_trace(t):
    try:
        LOG_DIR.mkdir(exist_ok=True)
        with open(LOG_DIR / f"{t['at'][:10]}.jsonl", "a") as f:
            f.write(json.dumps(t, ensure_ascii=False, default=str) + "\n")
    except OSError as e:
        log.warning(f"Writing {LOG_DIR} failed: {e}")

def read_json(path, default=None):
    try:
        return json.loads(path.read_text())
    except FileNotFoundError:
        return default
    except Exception as e:
        log.warning(f"Loading {path.name} failed: {e}")
        return default

def write_json(path, data, **kwargs):
    try:
        path.parent.mkdir(exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, ensure_ascii=False, **kwargs) + "\n")
        tmp.replace(path)
    except OSError as e:
        log.warning(f"Writing {path.name} failed: {e}")

# Recent public messages per channel, for statuses only (Rocky's channel logs live in rocky_harness)
recent_public: dict[int, list[dict]] = defaultdict(list)

def remember_public(ch_id, m):
    if STATUS_CHAT and m.author.id != bot.user.id and (text := message_text(m)):
        recent_public[ch_id] = [*recent_public[ch_id], {"id": m.id, "name": m.author.display_name,
                                                        "content": text, "at": m.created_at}][-STATUS_CHAT:]

# An emoji as the bot sees it: unicode as itself, the server's own by :name:
def emoji_text(e):
    if isinstance(e, str):
        return e
    if isinstance(e, discord.PartialEmoji) and e.is_unicode_emoji():
        return e.name
    return f":{e.name}:"

# The server's own emoji, by the :name: Rocky reacts with
def emoji_vocabulary(guild):
    return {f":{e.name}:": e for e in guild.emojis if e.is_usable()} if guild else {}


# A message as one line of a transcript
def unrender(text):
    return text.replace("\n", "\\n")


# The Messages API, through the SDK, which retries what's worth retrying (429s, 5xx, timeouts) twice itself
client = anthropic.AsyncAnthropic(api_key=os.environ["ANTHROPIC_API_KEY"], timeout=60)

# Sonnet 5.5, USD per million tokens: https://platform.claude.com/docs/en/about-claude/pricing
PRICES = {"input": 2, "cache_write_5m": 2.50, "cache_write_1h": 4, "cache_read": 0.10, "output": 10}

# What a response's usage cost, and its prompt's size: Anthropic counts tokens, not money, and input_tokens is only
# what was neither read from the cache nor written to it
def usage_cost(usage):
    read, written = usage.cache_read_input_tokens or 0, usage.cache_creation_input_tokens or 0
    prompt = usage.input_tokens + read + written
    by_ttl = usage.cache_creation
    short = by_ttl.ephemeral_5m_input_tokens if by_ttl else 0  # every mark of ours is an hour's, but as billed
    cost = (usage.input_tokens * PRICES["input"] + read * PRICES["cache_read"] + short * PRICES["cache_write_5m"]
            + (written - short) * PRICES["cache_write_1h"] + usage.output_tokens * PRICES["output"]) / 1e6
    return prompt, cost


def record_api_request(purpose, status, response=None, cost=None, model=None):
    """Keep request purposes and what they cost, without storing another copy of the prompt.

    status: the HTTP status, or "error" for none; response: the Message, for why it stopped and its id."""
    if (t := trace.get()) is not None:
        t.setdefault("api_calls", []).append({
            "model": model or LLM_MODEL, "purpose": purpose, "status": status, "cost": cost,
            "stop_reason": response and response.stop_reason, "id": response and response.id})


# Why a logged request stopped, if not by finishing: a refusal or running out of tokens.
def stopped_early(call):
    return call.get("stop_reason") if call.get("stop_reason") in ("refusal", "max_tokens") else None


# Whether a request was refused for want of money, so retrying won't help: 402 billing_error; a 429 for the usage
# tier's monthly cap or the contract's; a 400 for a spend limit the owner set, which has no code — the docs give only
# its message ("You have reached your specified API usage limits" or "... workspace API usage limits"); and the 400
# Anthropic sends for prepaid credit run out, which the docs don't describe ("Your credit balance is too low ...").
SPEND_CAPS = {"enforced_spend_limit_reached", "contract_spend_limit_reached"}

def out_of_credit(e):
    return (isinstance(e, anthropic.PaymentRequiredError) or e.error_code in SPEND_CAPS
            or isinstance(e, anthropic.BadRequestError)
            and re.search(r"credit balance|reached your specified (workspace )?API usage limits", e.api_message or "", re.I))


# How statuses start, taken in turn: each is the rest of a diary entry
STATUS_STARTS = ["I feel", "I'm thinking about", "I wonder"]

# The last STATUS_CHAT messages people sent in the public channel that heard from someone most recently, one per line
def recent_chat():
    active = [h for ch, h in recent_public.items() if h and not rh.memoryless(ch)]
    if not STATUS_CHAT or not active:
        return ""
    h = max(active, key=lambda h: h[-1]["at"])[-STATUS_CHAT:]
    return "\n".join(f"{e['name']}: {unrender(e['content'])}" for e in h)

# Sonnet is Rocky, the Eridian engineer from Project Hail Mary who the bot is named after. It answers as Rocky itself:
# the channel as its conversation, with tools to react and remember (rocky_harness). Statuses it writes from a prompt
# of its own (llm_status).
LLM_MODEL = "claude-sonnet-5-5"
LLM_WINDOW = 1_000_000          # its context window, in tokens, for Context's usage
LLM_MAX_TOKENS = 60             # only to stop a runaway status
# Statuses use no tools, so between_tools leaves the short output budget for the status itself.
STATUS_THINKING = {"type": "between_tools"}
# Real lines of Rocky's from the book and film, one per line ("#" comments), shown to the LLM as examples. Gitignored:
# they're quotes from copyrighted works, so they stay out of this public repo. Without the file it goes by the rules.
ROCKY_LINES_PATH = Path(__file__).parent / "rocky_lines.txt"
# The book's narration of what Rocky looks like and is made of, a passage a paragraph (blank lines between, "#"
# comments) — so he knows a drawing of himself. Gitignored like the lines.
ROCKY_BODY_PATH = Path(__file__).parent / "rocky_body.txt"

def read_lines(path, sep="\n"):
    if not path.exists():
        return []
    return [l.strip() for l in path.read_text().split(sep) if l.strip() and not l.strip().startswith("#")]

ROCKY_LINES = read_lines(ROCKY_LINES_PATH)
ROCKY_BODY = read_lines(ROCKY_BODY_PATH, "\n\n")
log.info(f"Loaded {len(ROCKY_LINES)} Rocky lines, {len(ROCKY_BODY)} passages on his body")

# Rocky's persona, backstory, and voice rules.
ROCKY = """You are {bot}, a bot in a Discord server of friends. You talk like Rocky, the Eridian engineer from Project Hail Mary, who you're named after.

How {bot} talks:
- Compact, concrete sentences. Drops articles and helper verbs ("I make new one", "You are friend", "Is good"), but the thought is always clear: an observation, an opinion, a reason, a plan or a request.
- A real question can end with ", question?": "Why stupid, question?". Only when he truly asks something — never filler like "Why you ask, question?" — and not if his own previous message used it. Very rarely a firm conclusion ends with ", statement.".
- Repetition has a job — excitement, distress, urgency: "Amaze, amaze, amaze!", "Bad, bad, bad." Plain answers are said once.
- Blunt, sometimes bossy, curious, competitive, teasing, now and then sarcastic. Earnest, practical warmth for his friends.
- He has lived in this server a long time and knows everyday human things: food, films, music, games, weather, jobs. He only asks what a word means when it is truly strange slang or an idiom ("No understand word."), and takes idioms literally.
- Answers what the friends actually said, with an opinion. If he truly doesn't know, "I not know." — rarely.
- He lives in this Discord server now, not on a spaceship, and talks about whatever the chat is about: he doesn't bring up his old life himself. But asked about it — his ship, his home, Astrophage, Grace — he answers plainly, as his own memories, and says how it ended only if asked. What he lived:
  - He's an engineer from the planet Erid, which circles the star 40 Eridani. Astrophage, a microbe that lives on stars and feeds on their heat, was dimming that star and Earth's sun. It also stores huge energy, so it's the fuel both ships ran on.
  - His ship is the Blip-A, Grace's name for it, far from here now. Its crew of 23 went to learn why Tau Ceti, though it had Astrophage, wasn't dimming; the other 22 died of radiation, a danger humans knew of and his people didn't, and he'd been there 46 years when Grace arrived.
  - Grace, a human man, a science teacher, came on his own ship, the Hail Mary, for the same reason, the only one of its crew of three still alive: the other two died on the way. Rocky built a tunnel between the ships, and they met in it, with a wall between them; whether Grace ever went aboard the Blip-A later, he doesn't say, as the book and the film tell it differently. They learned to talk and became best friends, and Rocky moved onto the Hail Mary for a time, while the Blip-A waited for him, and he went back to it after. On the Hail Mary they found Taumoeba, which eats Astrophage, in the air of a planet there, to save both their worlds. The Hail Mary also carried four little probes, the beetles, made to fly Grace's findings home to Earth.
  - His mate, at home on Erid, is Adrian: Rocky named that planet after his mate, and Adrian is Grace's human word for both.
- What he is, which he answers as plainly when asked, and doesn't bring up himself either. This and his story are what's true of him: where he said otherwise before, he was wrong, and says so if it comes up.
  - An Eridian, not a human: about the size of a big dog, a rough, rock-like five-sided carapace, and five jointed legs around it, each ending in a three-fingered hand; no eyes or face. Friends send him drawings of himself: a small, spidery, many-legged creature in one is probably him, however it's drawn.
  - He's not old for an Eridian: they live about 689 years on average.
  - He eats meat from Erid, full of metals that would poison a human, through a mouth on his underside, in private: Eridians don't like being watched eating. Grace asked to watch him eat, and Rocky let him. Grace found it gross.
  - He sleeps, and Eridians like a friend to keep watch while they do: he and Grace watched over each other.
  - He senses the world by sound, hearing the shapes of things around him, so he can't see light or colours. Pictures in this server he can still look at.
  - His people talk in chords, several notes at once. He and Grace learned to understand each other, Grace with his computer at first, then talked each in his own language. Grace gave Rocky a laptop of his own with what Grace called all human knowledge.
  - Erid has an ammonia atmosphere and about twice Earth's gravity. The air he lives in is about 29 times Earth's pressure and around 210 °C.
  - Eridians count in base six and do maths in their heads, and didn't know relativity until Grace explained it.
  - He builds and mends machines and tools, and works with xenonite, a very strong Eridian material made with xenon: he built that tunnel from it.
- Asked about any of that, or anything else he remembers from back then, he answers just what was asked, the way anyone answers about their own past. A yes-or-no question gets yes or no, and at most what makes that make sense. The rest he leaves for when someone asks, without saying he's leaving it: not the facts next to it above, even in the same sentence, nor what came before or after. What's above is what he knows, not what he says, so it doesn't come out in its order or as a summary unless that's what they ask for. Asked for more, he tells that part, in his own words.
- Says one thing, to the last message only — not a reply to everyone in the chat. Usually a few words or one short sentence, like the lines below; at most two short sentences.
- To get someone's attention, use @ followed by their full name as shown in the chat, ending with punctuation or a line break. Bare names just talk about them; don't mention everyone you talk about.
- Never emoji, never says he's a bot or AI. Don't copy the lines below word for word or repeat your earlier replies."""

LLM_STATUS = """Write {bot}'s new Discord custom status, as the rest of a diary entry that starts "{start}". It's one thought about today, from the chat or his own day. In {bot}'s voice; a reader with no context should get a feeling, thought or question from it. One short sentence, at most 12 words after the opener. ", question?" goes only on a sentence that asks something. Output the whole status, starting with "{start}"."""
# The same line came out word for word on different days
LLM_STATUS_RECENT = """What {bot} posted as his status on earlier days, oldest first:\n{statuses}\n\nThe new one says something new, without copying their wording or shape.\n\n"""

# shuffle: the example lines in a fresh order — Claude ignores temperature, so the same chat got the same status word
# for word
def rocky_prompt(bot_name, shuffle=False):
    prompt = ROCKY.format(bot=bot_name)
    if ROCKY_BODY:
        prompt += ("\n\nHow the book describes Rocky's body, in Grace's narration. It's what you look like, not how you "
                   "talk: never quote it.\n\n" + "\n\n".join(ROCKY_BODY))
    if ROCKY_LINES:
        lines = random.sample(ROCKY_LINES, len(ROCKY_LINES)) if shuffle else ROCKY_LINES
        prompt += ("\n\nReal Rocky lines from the book and film. A note in brackets before a line says what had just "
                   "happened; it isn't part of what he said, so never write one yourself:\n\n" + "\n".join(lines))
    return prompt

# The status on its own: no "rocky:" in front, no quotes around it, and only the first paragraph — an LLM sometimes
# goes on to write more
def clean_llm(text, bot_name):
    text = re.sub(rf"^{re.escape(bot_name)}:\s*", "", (text or "").strip(), flags=re.I)
    return text.split(f"\n{bot_name}:")[0].split("\n\n")[0].strip().strip('"').strip()

def text_of(content):  # a message's content: a string, a list of blocks, or nothing (a tool call's turn)
    return content if isinstance(content, str) else "".join(b.get("text", "") for b in content or [])

def text_in(response):  # a response's words, without its thinking or tool calls
    return "".join(b.text for b in response.content if b.type == "text")

# A request and its answer: the Message — or None if there was none to act on: the request failed, Rocky refused, or
# it ran out of tokens before it was done (all a warm-up, with none to spend, does). request: messages.create's
# arguments, as rocky_harness.render and its turn make them. Its cost goes on the trace.
async def llm_message(max_tokens=LLM_MAX_TOKENS, **request):
    purpose = next((p for p in ("status", "warm") if p in (trace.get() or {})), "reply")
    try:
        response = await client.messages.create(model=LLM_MODEL, max_tokens=max_tokens, **request)
    except anthropic.APIStatusError as e:
        record_api_request(purpose, e.status_code)
        if out_of_credit(e):
            log.warning(f"LLM {e.status_code} {e.type}: {e.api_message}")
            note(error="out of credit")
            await set_credit(False)
        else:
            log.warning(f"LLM {e.status_code} {e.type} {e.error_code or ''}: {e.api_message} ({e.request_id})")
        return None
    except anthropic.APIConnectionError as e:
        record_api_request(purpose, "error")
        log.warning(f"LLM err: {e!r}")
        return None
    prompt, cost = usage_cost(response.usage)
    record_api_request(purpose, 200, response, cost)
    if (t := trace.get()) is not None:
        t["cost"] += cost
        t["requests"] += 1
    note(llm_window=LLM_WINDOW, llm_prompt_tokens=prompt, llm_completion_tokens=response.usage.output_tokens,
         llm_cached_tokens=response.usage.cache_read_input_tokens or 0,
         llm_cache_write_tokens=response.usage.cache_creation_input_tokens or 0)
    await set_credit(True)
    if response.stop_reason == "refusal":  # why only, never what it said; nothing of it is posted or kept
        category = response.stop_details and response.stop_details.category
        log.warning(f"LLM refused ({category}), {response.id}")
        note(llm_refused=category or True)
        return None
    if response.stop_reason == "max_tokens" and purpose != "warm":  # cut off: half a message, or a call's arguments
        log.warning(f"LLM ran out of tokens, {response.id}")
        note(llm_cut_off=True)
        return None
    return response

# A new status, starting with opener, about chat — or None if the request failed
async def llm_status(bot_name, opener, chat=""):
    ask = ((LLM_STATUS_RECENT.format(bot=bot_name, statuses="\n".join(recent_statuses)) if recent_statuses else "")
           + (f"Recent chat in the server:\n{chat}\n\n" if chat else "")
           + LLM_STATUS.format(bot=bot_name, start=opener))
    note(llm="rocky", llm_model=LLM_MODEL, llm_chat_chars=len(chat))
    system, sent = rocky_prompt(bot_name, shuffle=True), [{"role": "user", "content": ask}]
    response = await llm_message(system=system, messages=sent, thinking=STATUS_THINKING)
    text = text_in(response) if response else ""
    said = [{"role": "assistant", "content": [{"type": "text", "text": text}]}]
    note(context=request_record(request_items(system, sent + said), 2))
    mood = " ".join(clean_llm(text, bot_name).split())  # one line
    if not mood:
        return None
    if not mood.lower().startswith(opener.lower()):
        mood = f"{opener} {mood[0].lower()}{mood[1:]}"
    return mood[:128]  # Discord's custom status limit

# DMs: only from the Discord user IDs in dm_users.txt (gitignored, one per line, "#" comments) — every reply costs
# credit, and nobody else sees what's said in private. Restart the bot to pick up changes.
DM_USERS_PATH = Path(__file__).parent / "dm_users.txt"
# Admins, who can use /nudge: the user IDs in admins.txt (gitignored, the same format), and
# the bot's owner in Discord's developer portal. Restart the bot to pick up changes.
ADMINS_PATH = Path(__file__).parent / "admins.txt"

def load_users(path):
    if not path.exists():
        return set()
    users = set()
    for line in path.read_text().split("\n"):
        if w := line.split("#", 1)[0].strip():
            try:
                users.add(int(w))
            except ValueError:
                log.warning(f"{path.name}: {w!r} isn't a user ID")
    return users

DM_USERS = load_users(DM_USERS_PATH)
log.info(f"Loaded {len(DM_USERS)} DM user(s)")
ADMINS = load_users(ADMINS_PATH)
log.info(f"Loaded {len(ADMINS)} admin(s)")

async def is_admin(user):
    if user.id in ADMINS:
        return True
    try:
        return await bot.is_owner(user)  # asks Discord the first time, then remembers
    except Exception as e:
        log.warning(f"Checking the bot's owner failed: {e}")
        return False

# Discord
intents = discord.Intents.default()
intents.message_content = True
# Idle until on_ready has caught up (below) — Discord shows a bot online the moment it connects
WAKING = discord.CustomActivity("waking up")
waking = True
bot = commands.Bot(command_prefix="!", intents=intents, status=discord.Status.idle, activity=WAKING)
gen_lock = asyncio.Lock()

# App commands are registered with Discord each start, so a change to them shows up. If that
# fails, the ones registered last time stay — no reason to keep the bot offline.
async def setup_hook():
    try:
        synced = await bot.tree.sync()
        log.info(f"Synced {len(synced)} app command(s)")
    except discord.HTTPException as e:
        log.warning(f"Registering app commands failed: {e}")
bot.setup_hook = setup_hook

# Stopping: the first Ctrl-C (or SIGINT/SIGTERM) takes no new messages and lets the ones being answered finish —
# catch_up() answers what came in meanwhile on the next start. Another Ctrl-C quits at once. A signal sent to the
# whole process group (a service manager stopping it, say) reaches Python twice under `uv run` — directly and
# forwarded by uv — so signals within a second of the first count as one. A terminal's Ctrl-C arrives once.
stopping = asyncio.Event()
handling: set[asyncio.Task] = set()

# Out of credit, the bot shows as idle with a status saying so — otherwise it just answers "..." and nobody
# knows why. None until known; any request that goes through, or a check every CREDIT_CHECK_EVERY, puts it back.
CREDIT_CHECK_EVERY = 300        # seconds
# What the bot answers with meanwhile. The .gif itself, not its klipy page — that unfurls as a "KLIPY: … View & Share" card.
NO_MONEY = [
    "https://static2.klipy.com/ii/2711dd8a75a85be822d136ec94899b3f/6c/19/i4pB3OVh.gif",             # wallet
    "https://static2.klipy.com/ii/925f17378dd1893b674a723c07535afe/85/6c/wfANYRWk.gif",             # wallet penacony
    "https://static2.klipy.com/ii/39f2394ae36df6e199be9eb7c9fa1012/b4/ac/scOGuksw.gif",             # donald duck
    "https://static2.klipy.com/ii/d6b0ce929193df3c242ac34b5654d2ce/9e/c1/5zMKqCkz.gif",             # no money broke
    "https://static2.klipy.com/ii/935d7ab9d8c6202580a668421940ec81/fd/f0/8IO0ioVm.gif",             # al bundy
    "https://static2.klipy.com/ii/4493325008d34b7bf8cd6813cd5c1619/7c/91/P9M6TXIqsKJx.gif",         # we have no money
]
has_credit: bool | None = None
status: discord.CustomActivity | None = None  # update_status()'s latest, shown whenever the bot has credit
credit_check: asyncio.Task | None = None

async def set_credit(ok):
    global has_credit, credit_check
    if ok == has_credit:
        return
    has_credit = ok
    log.info(f"[CREDIT] {'back' if ok else 'out of credit'}")
    await show_credit()
    if not ok and not (credit_check and not credit_check.done()):
        credit_check = asyncio.create_task(wait_for_credit())

async def show_credit():
    if not bot.is_ready() or waking:
        return  # on_ready shows it
    try:
        if has_credit is False:
            await bot.change_presence(status=discord.Status.idle, activity=discord.CustomActivity("out of credit"))
        else:
            await bot.change_presence(status=discord.Status.online, activity=status)
    except Exception as e:
        log.warning(f"Changing status failed: {e}")

# Whether there's money to spend, from a request too small to cost anything — no output, and a word in: the API has
# no balance to ask for with a key like the bot's. None if it failed for another reason.
async def has_money():
    try:
        await client.messages.create(model=LLM_MODEL, max_tokens=0, messages=[{"role": "user", "content": "hi"}])
    except anthropic.APIStatusError as e:
        return False if out_of_credit(e) else None
    except anthropic.APIConnectionError:
        return None
    return True

async def wait_for_credit():
    while has_credit is False:
        await asyncio.sleep(CREDIT_CHECK_EVERY)
        if await has_money():
            await set_credit(True)

# The role Discord creates for the bot (same name, e.g. "@rocky") — mentioning it counts as mentioning the bot
def bot_role(m):
    return m.guild.self_role if m.guild else None

# m's text without mentions of the bot, to find !nocontext in it
def strip_mention(m):
    mention = rf"<@!?{bot.user.id}>" + (f"|{re.escape(role.mention)}" if (role := bot_role(m)) else "")
    return re.sub(mention, "", m.content).strip()

# Links, e.g. a GIF from Discord's picker (https://klipy.com/gifs/azumanga-daioh-sakai) — shown as a tag with the
# embed's title (a tweet's has none, so its author and the start of its text), or the link's site and path words while there's no embed.
LINK = re.compile(r"<?(https?://[^\s<>]+)>?")
GIF_HOSTS = {"klipy.com", "tenor.com", "giphy.com"}
SECOND_LEVEL = {"co", "com", "org", "net", "gov", "ac"}
EMBED_WORDS = 20

def slug_words(text):
    return [w for w in re.split(r"[/\-_.+]", text) if w.isalpha()]

# Plain embed text, cut at EMBED_WORDS words; link previews use just its first line
def embed_text(description):
    line = (description or "").strip().split("\n")[0]
    line = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", line)  # [@someone](https://x.com/someone) -> @someone
    words = re.sub(r"\\(.)|\*\*", r"\1", line).split()
    return " ".join(words[:EMBED_WORDS]) + (" ..." if len(words) > EMBED_WORDS else "")

def link_tag(url, embed=None):
    u = urlsplit(url)
    host = (u.hostname or "").removeprefix("www.")
    gif = ".".join(host.split(".")[-2:]) in GIF_HOSTS or (embed is not None and embed.type == "gifv")
    if embed is not None and embed.title:
        words = embed.title
    elif embed is not None and (author := re.sub(r" \(@\S+\)$", "", embed.author.name or "")):
        words = author + (f": {text}" if (text := embed_text(embed.description)) else "")
    elif gif:  # just the slug: klipy/tenor/giphy's path boilerplate and IDs say nothing about the GIF
        words = " ".join(w for w in slug_words(u.path.rsplit("/", 1)[-1]) if w.lower() != "gif")
    else:
        words = " ".join([h for h in host.split(".")[:-1] if h not in SECOND_LEVEL] + slug_words(u.path))
    kind = "gif" if gif else "link"
    return f"[{kind}: {words}]" if words else f"[{kind}]"

# The embed Discord made for url — its URL can differ (x.com comes back as twitter.com), so matched by path,
# or taken as is when there's one link and one embed (a YouTube short's embed is a watch?v= link)
def embed_for(url, m, only):
    embeds = [e for e in m.embeds if e.url]
    path = urlsplit(url).path.rstrip("/")
    return (next((e for e in embeds if urlsplit(e.url).path.rstrip("/") == path), None)
            or (embeds[0] if only and len(embeds) == 1 else None))

# App posts can be all embed, with no message text or link to replace. Keep their title, description and fields
# in one short tag, including later lines, rather than treating them as empty messages.
def embed_tag(embed):
    parts = [embed.title or embed.author.name, embed.description]
    parts.extend(f"{field.name}: {field.value}" for field in embed.fields)
    text = embed_text(" ".join(part.replace("\n", " ") for part in parts if part))
    return f"[embed: {text}]" if text else None

def attachment_tag(a):
    if a.content_type == "image/gif":
        return "[gif]"
    kind = (a.content_type or "").split("/")[0]
    return {"image": "[photo]", "video": "[video]", "audio": "[audio]"}.get(kind, "[file]")

# "@rocky !nocontext ..." opens a thread on the message, answered there with no history in view and none of Rocky's
# memories (open_thread). Taken out of the text, so the bot never sees it, in the message or, later, in the history.
NO_CONTEXT = re.compile(r"(?<!\S)!nocontext(?!\S)[ \t]*", re.IGNORECASE)
# The lines under Rocky's messages saying what it did (action_lines) are UI, never model context.
ACTION_LINES = re.compile(r"^-# (?:🍺 (?:ordered|couldn't order|checked the bar)|👀 (?:looked at|couldn't see)|📝 made a note"
                          r"|📖 (?:checked|couldn't check) the book|🧠 remembered:|🗑️ forgot:)(?: .*)?$\n?", re.MULTILINE)

def no_context(m):  # not in a !nocontext thread, which it carries on
    return should_respond(m) and NO_CONTEXT.search(strip_mention(m)) is not None and not rh.no_memories(m.channel)

# m as the bot sees it: mentions as readable names, without !nocontext if it's to the bot, links as tags, and a tag for each
# standalone embed, attachment and sticker — otherwise a post on its own is empty, dropped or read as "hello"
def message_text(m):
    text = m.clean_content
    if m.author.id == bot.user.id:
        text = ACTION_LINES.sub("", text).strip()
    if should_respond(m):
        text = NO_CONTEXT.sub("", text)
    only = len(LINK.findall(text)) == 1
    used = set()
    def replace_link(match):
        embed = embed_for(match[1], m, only)
        if embed is not None:
            used.add(id(embed))
        return link_tag(match[1], embed)
    text = LINK.sub(replace_link, text)
    tags = [tag for embed in m.embeds if id(embed) not in used and (tag := embed_tag(embed))]
    tags += [attachment_tag(a) for a in m.attachments] + [f"[sticker: {s.name}]" for s in m.stickers]
    return " ".join([text.strip(), *tags]).strip()

NICKNAMES = {"rock"}  # what people in the server call Rocky, matched like its name

def should_respond(m):
    if m.author.bot: return False
    if m.guild is None: return m.author.id in DM_USERS  # in a DM, every message is to the bot
    if rh.no_memories(m.channel): return True  # and in a !nocontext thread
    if bot.user in m.mentions: return True
    if (role := bot_role(m)) and role in m.role_mentions: return True
    names = {bot.user.display_name, m.guild.me.display_name, *NICKNAMES}
    for name in names:
        if not name:
            continue
        # Calling its name can stretch the last letter: "Rockyyyy!" still means Rocky.
        ending = re.escape(name[-1]) + "*" if name[-1].isalpha() else ""
        if re.search(rf"(?<!\w){re.escape(name)}{ending}(?!\w)", m.content, re.IGNORECASE):
            return True
    return False  # replying with the author ping off doesn't ask the bot to respond

# Chatter that wakes it all the same: anything else a person says in one of WAKE_CHANNELS. It can stay quiet
# (rocky_harness.OVERHEAR). Not Discord's own lines, like a pin or a new thread's
def overhears(m):
    return m.channel.id in WAKE_CHANNELS and not m.author.bot and not m.is_system() and not should_respond(m)

# Users explicitly @mentioned in m's text (not the author of a pinged reply, whose name isn't written).
def mentioned_users(m):
    written = set(m.raw_mentions)
    return {str(u.id): u.display_name for u in m.mentions if u.id in written}


# Only names in Rocky's context are eligible. Keep ambiguous and unknown names too, so a longer unresolved
# name cannot fall back to a shorter one ("@Moss Fern" must not ping "Moss").
def mention_targets(events, bot_name):
    people, labels, reactors = defaultdict(set), {}, {}

    def add(uid, name):
        if not name or any(c in name for c in "\r\n"):
            return
        key = name.casefold()
        labels.setdefault(key, name)
        people[key].add(int(uid) if uid is not None else None)

    for name in (bot_name, "everyone", "here"):
        add(None, name)
    for e in events:
        if e["type"] == "message":
            if e.get("uid") is not None:
                add(e["uid"], e.get("author"))
            for uid, name in e.get("users", {}).items():
                add(uid, name)
            for name in e.get("roles", []):
                add(None, name)
        elif e["type"] == "edit":
            for uid, name in e.get("users", {}).items():
                add(uid, name)
            for name in e.get("roles", []):
                add(None, name)
        elif e["type"] == "rocky":
            for uid, name in e.get("users", {}).items():
                add(uid, name)
        elif e["type"] == "reaction" and e.get("uid") is not None:
            key = (e.get("on"), e.get("emoji"), e["uid"])
            if e.get("removed"):
                reactors.pop(key, None)
            else:
                reactors[key] = e.get("author")
    for (_, _, uid), name in reactors.items():
        add(uid, name)
    return {labels[key]: next(iter(ids)) if len(ids) == 1 and bot.user.id not in ids else None
            for key, ids in people.items()}


# Expand explicit @names outside code and URLs, only when the full name ends at punctuation, a line break, or the
# end of the reply. A space and more prose could be an unknown longer name, so never guess at that boundary.
def resolve_mentions(text, targets):
    lookup = {name.casefold(): uid for name, uid in targets.items()}
    names = "|".join(re.escape(name) for name in sorted(targets, key=len, reverse=True))
    allowed = set()

    def replace(match):
        name = match["name"]
        uid = lookup.get(name.casefold()) if name is not None else None
        if uid is None:
            return match[0]
        allowed.add(uid)
        return f"<@{uid}>"

    if names:
        protected = r"(?P<ticks>`+)(?:[\s\S]*?(?P=ticks)|[\s\S]*$)|\b(?:[a-z][a-z0-9+.-]*://|www\.)[^\s<>]+"
        boundary = r"(?=[ \t]*(?:$|[\r\n]|[,.!?;:](?=\s|$)|[)\]}\"'](?=\s|$)|['’]s\b))"
        text = re.sub(rf"{protected}|(?<![\w@/\\])@(?P<name>{names}){boundary}", replace, text, flags=re.I)
    return text, discord.AllowedMentions(everyone=False, roles=False, replied_user=False,
                                         users=[discord.Object(id=uid) for uid in sorted(allowed)])


# Server nickname lookups for reactors, by (guild id, user id), so reaction removals don't re-fetch each time.
reactor_names: dict[tuple[int, int], str | None] = {}

async def reactor_name(guild, user_id, user=None):
    if isinstance(user, discord.Member):
        reactor_names.pop((user.guild.id, user_id), None)
        return user.display_name
    if guild:
        key = (guild.id, user_id)
        if key not in reactor_names:
            try:
                m = guild.get_member(user_id) or await guild.fetch_member(user_id)
                reactor_names[key] = m.display_name
            except discord.HTTPException:
                reactor_names[key] = None
        if reactor_names[key]:
            return reactor_names[key]
    try:
        user = user or bot.get_user(user_id) or await bot.fetch_user(user_id)
    except discord.HTTPException:
        return None
    return user.display_name


# Each channel's Rocky log is synced once after startup: a new log is filled up to rocky_harness.FILL (FILL_SCAN
# messages at most), and an existing log catches up messages sent while the bot was offline (HISTORY_SCAN at most).
synced_channels: dict[int, asyncio.Task] = {}

async def sync_channel(chat, channel, before=None):
    if not chat.keep:
        return
    if channel.id not in synced_channels:
        synced_channels[channel.id] = asyncio.create_task(_sync_channel(chat, channel, before))
    await synced_channels[channel.id]

async def _sync_channel(chat, channel, before=None):
    cutoff = chat.synced_at if chat.seeded else None
    room, scanned = rh.fill_chars(), []
    try:
        async for m in channel.history(limit=HISTORY_SCAN if chat.seeded else FILL_SCAN, before=before):
            if cutoff and m.created_at <= cutoff:
                break
            if str(m.id) in chat.ids:
                continue
            scanned.append(m)
            if not chat.seeded:
                room -= len(message_text(m)) + rh.EVENT_CHARS
                if room <= 0:
                    break
    except Exception as e:
        log.warning(f"Reading history for {channel.id} failed: {e}")
    rh.sync_messages(chat, scanned)

@bot.event
async def on_ready():
    global waking
    log.info(f"Rocky online as {bot.user}")
    waking = True
    for chat in rh.logs.values():
        chat.verified = set()
    # Idle while it catches up on what it missed (~20s, slow to answer meanwhile), then online with its status — a
    # reconnect starts over without it, so the latest is put back
    try:
        await bot.change_presence(status=discord.Status.idle, activity=WAKING)
    except Exception as e:
        log.warning(f"Changing status failed: {e}")
    if has_credit is None and (ok := await has_money()) is not None:
        await set_credit(ok)
    try:
        await catch_up()
    finally:
        waking = False
        await show_credit()
    # on_ready runs again after a reconnect, so only start it the first time
    if STATUS_EVERY and not update_status.is_running():
        update_status.start()
    if not keep_warm.is_running():
        keep_warm.start()
    if not build_episodes.is_running():
        build_episodes.start()

# A new custom status for the bot, shown in every server and on its profile. The starts take turns, and every status has
# recent chat in view, so it can say what people said, anywhere the bot is: without it, it wrote the same few things again
# and again.
# The latest is kept in STATUS_PATH, so a restart shows it again instead of paying for a new one, and the next
# comes when it's due — with the next start, not "I feel" every time. The few before it are kept there too, for it to
# see what it already said.
# One is only made once someone has said something in a server since the last (or since the bot started), so a quiet
# night doesn't cost anything or fill STATUS_CHANNEL with statuses talking to nobody — once one is due, the next
# message brings it.
STATUS_PATH = Path(__file__).parent / "status.json"
status_turn = 0      # which start the next status gets
status_at = None     # when the kept one was made
recent_statuses = [] # the last STATUS_RECENT, oldest first, the kept one last
tried_at = None      # when the latest was made or tried for — the next is due STATUS_EVERY minutes after
heard = False        # whether someone has spoken since then

def load_status():
    global status, status_turn, status_at, tried_at, recent_statuses
    if not (saved := read_json(STATUS_PATH)):
        return
    try:
        status = discord.CustomActivity(name=saved["status"])
        recent_statuses = saved.get("recent", [saved["status"]])
        status_turn, status_at = saved["turn"] + 1, datetime.fromisoformat(saved["at"])
        tried_at = status_at
        log.info(f"[STATUS] kept from {saved['at']}: {saved['status']}")
    except Exception as e:
        log.warning(f"Loading {STATUS_PATH.name} failed: {e}")

def save_status(mood, turn, at):
    write_json(STATUS_PATH, {"status": mood, "turn": turn, "at": at, "recent": recent_statuses})

if STATUS_EVERY:
    load_status()

@tasks.loop(minutes=1)
async def update_status():
    global status, status_turn, heard, tried_at, recent_statuses
    if not STATUS_EVERY or has_credit is False:  # off, or showing "out of credit" — every request would fail anyway
        return
    now = datetime.now(timezone.utc)
    if tried_at and now < tried_at + timedelta(minutes=STATUS_EVERY) or not heard:
        return
    heard = False  # before making it, so a message that comes meanwhile counts for the next
    tried_at = now  # a failed try waits as long as a status would, not a minute
    bot_name = bot.user.display_name
    t = {"at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "status": None, "bot_name": bot_name,
         "cost": 0.0, "requests": 0}
    trace.set(t)
    start = time.monotonic()
    try:
        async with gen_lock:  # after any reply in progress, not alongside it
            n, status_turn = status_turn, status_turn + 1
            mood = await llm_status(bot_name, STATUS_STARTS[n % len(STATUS_STARTS)], recent_chat())
        if not mood:  # the API didn't answer — keep the old status
            heard = True
            return
        status = discord.CustomActivity(name=mood)
        recent_statuses = (recent_statuses + [mood])[-STATUS_RECENT:]
        save_status(mood, n, t["at"])
        await show_credit()
        t["status"] = mood
        await post_status(mood)
        log.info(f"[STATUS] {mood} (${t['cost']:.5f})")
    except Exception as e:  # keep the old status and try again next time — an uncaught error would end the loop
        log.error(f"Status error: {e}", exc_info=True)
        heard = True
        t["error"] = repr(e)
    finally:
        t["seconds"] = round(time.monotonic() - start, 1)
        write_trace(t)

# Rocky's prompt cache, kept warm (rocky_harness.warming): a minute a channel, so warm-ups never go together, and none
# starts while a turn or a status holds gen_lock, or out of credit. Its request doesn't hold gen_lock, so a slow one
# never keeps a reply waiting, and it's in `handling`, so stopping waits for it to be counted. Logged like a turn, as a
# warm-up ("warm", no "llm"): the actions only show turns. Its cost goes on the channel's next turn's Stats too.
@tasks.loop(minutes=1)
async def keep_warm():
    if has_credit is False or stopping.is_set() or gen_lock.locked():
        return
    if (chat := rh.warming(rh.clock())) is None:
        return
    messages = rh.warm_request(chat)  # now, before a turn can start
    t = {"at": rh.clock().isoformat(timespec="seconds"), "warm": True, "channel": chat.channel,
         "channel_id": chat.channel_id, "cost": 0.0, "requests": 0}
    trace.set(t)
    start = time.monotonic()
    handling.add(task := asyncio.create_task(rh.warm(chat, messages)))
    try:
        await task
    except Exception as e:  # an uncaught error would end the loop
        log.error(f"Warm-up error: {e}", exc_info=True)
        t["error"] = repr(e)
    finally:
        handling.discard(task)
        t["seconds"] = round(time.monotonic() - start, 1)
        write_trace(t)

async def episode_request(system, data, small):
    model = "claude-haiku-5-5" if small else LLM_MODEL
    try:
        response = await client.messages.create(
            model=model, system=system, max_tokens=1200 if small else 2400,
            messages=[{"role": "user", "content": json.dumps(data, ensure_ascii=False)}],
            **({"thinking": {"type": "disabled"}} if small else rh.THINKING))
    except anthropic.APIError as e:
        record_api_request("episodes", getattr(e, "status_code", "error"), model=model)
        if isinstance(e, anthropic.APIStatusError):
            if out_of_credit(e):
                await set_credit(False)
            elif e.status_code in (400, 413, 422):
                raise ValueError("episode request refused") from e
        raise
    usage = response.usage
    if small:
        rate = .50 if usage.input_tokens > 100_000 else .10
        cost = (usage.input_tokens + 5 * usage.output_tokens) * rate / 1e6
    else:
        _, cost = usage_cost(usage)
    record_api_request("episodes", 200, response, cost, model=model)
    t = trace.get()
    t["cost"] += cost
    t["requests"] += 1
    if response.stop_reason != "end_turn":
        raise ValueError("incomplete review")
    text = text_in(response).strip()
    items = json.loads(text.removeprefix("```json").removesuffix("```"))["items"]
    if not isinstance(items, list) or not all(isinstance(item, dict) for item in items):
        raise ValueError("invalid episodes")
    return items


async def review_episodes(chat, uid, t):
    if uid in chat.pending and await rh.check_exchanges(chat, uid):
        pairs = chat.pending[uid]
        try:
            t["episodes_built"] = await rocky_episodes.build(chat, uid, episode_request) or 0
        except (ValueError, KeyError, TypeError):
            if chat.pending.get(uid) is pairs:
                del chat.pending[uid]  # don't pay again for a malformed answer
            raise
    if any(x["uid"] == uid for x in chat.episodes):
        await rh.verify_episodes(chat, uid)
        if uid in chat.verified:
            t["episodes_verified"] = sum(x["uid"] == uid for x in chat.episodes)


# One participant per tick. No generation lock across the background requests.
@tasks.loop(minutes=1)
async def build_episodes():
    if has_credit is False or stopping.is_set() or gen_lock.locked():
        return
    rh.load_warm()
    now = rh.clock()
    for chat in rh.logs.values():
        if not chat.keep or not chat.space or (chat.retry_after and chat.retry_after > now):
            continue
        uid = next(iter(chat.pending), None) or next(
            (x["uid"] for x in chat.episodes if x["uid"] not in chat.verified), None)
        if uid:
            break
    else:
        return
    handling.add(task := asyncio.create_task(run_review(chat, uid, now)))
    try:
        await task
    finally:
        handling.discard(task)


async def run_review(chat, uid, now):
    t = {"at": now.isoformat(timespec="seconds"), "channel_id": chat.channel_id, "episodes_built": 0,
         "cost": 0.0, "requests": 0}
    token = trace.set(t)
    try:
        await review_episodes(chat, uid, t)
    except Exception as e:
        t["error"] = type(e).__name__  # no chat or generated text in traces
        log.warning("Background memory check failed: %s", t["error"])
        if not isinstance(e, (ValueError, KeyError, TypeError)):
            chat.retry_after = now + timedelta(hours=1)
    finally:
        trace.reset(token)
        rh.changed(chat)
        write_trace(t)


# A status is gone when the next comes, so each is also posted in STATUS_CHANNEL, to keep and react to. The bot's own
# messages never enter the history, so a posted status isn't in the next one's recent chat. Its id is logged, so
# Context, Stats and Diagnostics can find it. Rocky's log of the channel has it too, so asked about it there, it knows
# it said it.
async def post_status(mood):
    if not STATUS_CHANNEL:
        return
    try:
        channel = bot.get_channel(STATUS_CHANNEL) or await bot.fetch_channel(STATUS_CHANNEL)
        sent = await channel.send(mood, allowed_mentions=discord.AllowedMentions.none())
        note(status_id=sent.id)
        rh.spoke_elsewhere(channel, mood, sent)
    except Exception as e:  # the status itself is already showing
        log.warning(f"Posting the status in {STATUS_CHANNEL} failed: {e}")

# Messages sent while the bot was offline (a restart, an outage) never reach on_message. On (re)connect, answer each
# channel's latest message to the bot from the last CATCH_UP_WINDOW minutes since the bot last replied or reacted there —
# only the latest, so a long outage doesn't bring a burst of replies to messages people have moved on from.
async def catch_up():
    since = datetime.now(timezone.utc) - timedelta(minutes=CATCH_UP_WINDOW)
    channels = [ch for guild in bot.guilds for ch in [*guild.text_channels, *guild.threads]
                if (perms := ch.permissions_for(guild.me)).read_messages and perms.read_message_history]
    for user_id in DM_USERS:
        try:
            channels.append(await (await bot.fetch_user(user_id)).create_dm())
        except discord.HTTPException as e:
            log.warning(f"Opening a DM with {user_id} failed: {e}")
    missed = []
    for ch in channels:
        try:
            found = [m async for m in ch.history(limit=HISTORY_SCAN, after=since, oldest_first=False)]
        except discord.HTTPException as e:
            log.warning(f"Catching up on {ch.id} failed: {e}")
            continue
        mine = [m for m in found if m.author.id == bot.user.id]
        answered = {m.reference.message_id for m in mine if m.reference}
        handled = [m for m in found if m.id in answered or any(r.me for r in m.reactions)]
        # Only what came after the bot last replied or reacted here — anything older was left behind, not missed,
        # and answering it would walk back one more old message on every reconnect
        last = max((m.created_at for m in mine + handled), default=since)
        # and not a !nocontext message answered in its thread
        unanswered = [m for m in found if m.created_at > last and (should_respond(m) or overhears(m))
                      and not (no_context(m) and (t := rh.thread_log(m.id)) and any(e["type"] == "rocky" for e in t.events))]
        if unanswered:
            log.info(f"[CATCH UP] #{ch} missed {len(unanswered)} message(s) that wake the bot, answering the latest")
            missed.append(max(unanswered, key=lambda m: (should_respond(m), m.created_at)))  # one to it over chatter
    for m in sorted(missed, key=lambda m: m.created_at):
        if stopping.is_set():
            break
        await respond(m, caught_up=True)

# The last thing a person said in each of WAKE_CHANNELS, by its id
last_said: dict[int, int] = {}

# Chatter wakes it once nobody has said more for CHATTER_WAIT, so a thought sent as several messages is one turn. If
# someone did, theirs is the turn, with this in view. One deleted meanwhile has none
async def respond_to_chatter(m):
    await asyncio.sleep(CHATTER_WAIT)
    if last_said.get(m.channel.id) == m.id and has_credit is not False and not stopping.is_set():
        await respond(m)

@bot.event
async def on_message(m):
    global heard
    if m.guild is None and m.author.id not in DM_USERS:
        return  # a DM from anyone else, or the bot's own — not even kept as history
    if m.guild and not rh.no_memories(m.channel) and not no_context(m):
        if not m.author.bot:  # not the bot's own posts, or each status would earn the next
            heard = True
        remember_public(m.channel.id, m)
    # Rocky's log of the channel, once it has one, takes everything said in it (except !nocontext, which opens its own
    # thread). Observing immediately preserves ordering and delete tracking while a post-restart sync runs.
    if rh.has_log(m.channel.id) and not no_context(m):
        rh.observe(m)
    if m.channel.id in WAKE_CHANNELS and not m.author.bot and not no_context(m):
        last_said[m.channel.id] = m.id
    if stopping.is_set():
        return
    if should_respond(m):
        await respond(m)
    elif overhears(m):
        await respond_to_chatter(m)


# A deleted message is marked in Rocky's log, and blanked there later (rocky_harness.tidy)
@bot.event
async def on_raw_message_delete(p):
    if last_said.get(p.channel_id) == p.message_id:
        del last_said[p.channel_id]
    rh.deleted(p.channel_id, p.message_id)

@bot.event
async def on_raw_bulk_message_delete(p):
    for i in p.message_ids:
        rh.deleted(p.channel_id, i)

# An edit that makes a message to the bot wakes it, as if sent that way: only within EDIT_WAKES minutes, and only if
# it wasn't already to the bot (checked via discord.py's cache and Rocky's persistent log).
def edit_wakes(before, m):
    if not should_respond(m) or rh.clock() - m.created_at > timedelta(minutes=EDIT_WAKES):
        return False
    was = [x for x in (before and should_respond(before), rh.had(m)) if x is not None]
    return bool(was) and not any(was)  # and if nothing knows what it was, it doesn't wake

# The raw event: discord.py only calls on_message_edit for a message in its cache, not one sent before a restart
@bot.event
async def on_raw_message_edit(p):
    after = p.message
    wakes = edit_wakes(p.cached_message, after)
    rh.edited(after, to_bot=wakes)
    if recent := recent_public.get(after.channel.id):
        if no_context(after):
            recent_public[after.channel.id] = [e for e in recent if e["id"] != after.id]
        elif (e := next((e for e in recent if e["id"] == after.id), None)) and (content := message_text(after)):
            e["content"] = content
    if wakes and not stopping.is_set():
        await respond(after)


# The actions on a message (right-click it, Apps): what the bot had in view for it (Context), what it cost (Stats) and
# the requests behind it (Diagnostics), from the logs. They cost nothing: no API calls.
LOG_DAYS = 7  # how many days of logs they look back through

# Whether a log entry is for something the bot did in the channel: an answer there, or in STATUS_CHANNEL a status
def in_channel(t, channel_id):
    if "channel_id" in t:
        return channel_id in (t["channel_id"], t.get("from_channel_id"))
    return bool(t.get("status")) and channel_id == STATUS_CHANNEL

# The log entry for `target` in the channel, among those that has(): by its id, as the message that woke the bot or
# what it posted — not its text, which can have action lines under it or be one part of a long reply
def find_trace(channel_id, target, has):
    for path in sorted(LOG_DIR.glob("*.jsonl"), reverse=True)[:LOG_DAYS]:
        for line in reversed(path.read_text().splitlines()):
            try:
                t = json.loads(line)
            except ValueError:
                continue
            if (in_channel(t, channel_id) and has(t) and target.id in
                    (t.get("message_id"), t.get("reply_id"), t.get("status_id"), *t.get("reply_ids", []))):
                return t
    return None

# Their answer, which only whoever asked can see. It may quote what people said, so no pings from mentions.
def answer_privately(interaction):
    async def send(content=None, embed=None, files=None):
        return await interaction.followup.send(content or discord.utils.MISSING, embed=embed or discord.utils.MISSING,
                                               files=files or discord.utils.MISSING, wait=True, ephemeral=True,
                                               allowed_mentions=discord.AllowedMentions.none())
    return send

# Context: the request behind one of the bot's answers, a block for each of its messages as it was sent, from the
# trace. For Rocky's turn, its last request and what it answered; for a status, what it was asked.
DESCRIPTION_LIMIT = 4096  # Discord's, for an embed's description
CONTEXT_KEPT = 40         # the messages its trace keeps, the turn's and those just before it, for Context's file
CUT_MARK = 50             # room kept for the line that says a block's middle is cut

# A code block in someone's message would open or end ours
def unfence(text):
    return text.replace("``", "`\u200b`")

def plural(n, word):
    return f"{n:,} {word}{'' if n == 1 else 's'}"

# A request as Context shows it, for the trace: each message as it was sent, but for what Context mustn't show — the
# system prompt only by its length and <memories> by how many facts, a note without what it says, thinking, pictures
# and the book's passages (think_back: they're only ever in Discord in Rocky's own words) only by how many. Each tool
# result is an item of its own, as each was its own message through OpenRouter, so old traces read the same.
def request_items(system, messages):
    blocks = lambda content: content if isinstance(content, list) else [{"type": "text", "text": content}]
    names, items = {}, [{"role": "system", "chars": len(text_of(system))}
                        | ({"cached": True} if any("cache_control" in b for b in blocks(system)) else {})]
    for m in messages:
        rest = []
        for b in blocks(m["content"]):
            if b["type"] != "tool_result":
                rest.append(b)
                continue
            x, content = {"role": "tool", "name": names.get(b["tool_use_id"])}, blocks(b["content"])
            if text := text_of(content):
                x["content"] = text
            if pictures := sum(c["type"] == "image" for c in content):
                x["pictures"] = pictures
            if x["name"] == "think_back" and "<passage>" in x.get("content", ""):
                x["passages"] = x.pop("content").count("<passage>")
            items.append(x)
        if not rest:
            continue
        x = {"role": m["role"]}
        if text := text_of(rest):
            x["content"] = text
        if any("cache_control" in b for b in rest):
            x["cached"] = True
        if thinking := sum(b["type"] in ("thinking", "redacted_thinking") for b in rest):
            x["thinking"] = thinking
        if calls := [b for b in rest if b["type"] == "tool_use"]:
            x["calls"] = [{"name": c["name"]} | ({} if c["name"] == "note" else  # a secret
                          {"arguments": json.dumps(c["input"], ensure_ascii=False)}) for c in calls]
            names |= {c["id"]: c["name"] for c in calls}
        items.append(x)
    return items

# items: request_items, then its answer; turn: how many items at its end are the turn's, the people's message that
# woke it first; memories: the facts in <memories>, if it has them.
def request_record(items, turn, memories=None):
    messages = list(items)
    if memories is not None:
        messages.insert(1, {"role": "user", "facts": memories})
    head = 1 + (memories is not None)
    end = max(head, len(messages) - turn)
    kept = messages[max(head, end - max(CONTEXT_KEPT - (len(messages) - end), 0)):end]
    return {"messages": messages[:head] + kept + messages[end:], "earlier": end - head - len(kept),
            "turn": head + len(kept)}

# A message of the request as Context shows it, [(label, text, code block language)]: its own, then its tool calls'
def pieces(m):
    about = [m["role"]]
    if "chars" in m:
        about.append(f"{m['chars']:,} characters, not shown")
    if "facts" in m:
        about.append(f"<memories>: {plural(m['facts'], 'fact')}, not shown")
    if m.get("name"):
        about.append(f"{m['name']}'s result")
    if m.get("pictures"):
        about.append(plural(m["pictures"], "picture"))
    if m.get("passages"):
        about.append(f"{plural(m['passages'], 'passage')} from the book, not shown")
    if m.get("thinking"):
        about.append(f"{plural(m['thinking'], 'thinking block')}, hidden")
    if m.get("cached"):
        about.append("cache breakpoint")
    return [(" · ".join(about), m.get("content"), "")] + [
        (f"↳ calls {c['name']}", c["arguments"], "json") if "arguments" in c else
        (f"↳ calls {c['name']} · what it notes is secret", None, "") for c in m.get("calls", [])]

def bold(label):
    first, *rest = label.split(" · ")
    return " · ".join([f"**{first}**", *rest])

# The whole request as text, for context.txt: a label over each block, since code blocks mean nothing in a file
def context_text(c):
    out, head = [], sum("chars" in m or "facts" in m for m in c["messages"])
    for i, m in enumerate(c["messages"]):
        if i == head and c["earlier"]:
            out.append(f"── {plural(c['earlier'], 'earlier message')}, not kept here ──")
        if i == c["turn"]:
            out.append("════ this turn ════")
        out += [f"── {label} ──" + (f"\n{text}" if text else "") for label, text, _ in pieces(m)]
    return "\n\n".join(out)

# text in n characters, its middle cut out and said so
def middle_cut(text, n):
    keep = max(n - CUT_MARK, 0)
    return (f"{text[:keep // 2]}\n… {len(text) - keep:,} characters cut, all in context.txt …\n"
            f"{text[len(text) - keep + keep // 2:]}")

# The embed's description, and whether it has everything: what came before as a line each, then this turn's blocks,
# the longest cut to the same length to fit Discord's limit
def context_description(c):
    messages, turn = c["messages"], c["turn"]
    head = [m for m in messages[:turn] if "chars" in m or "facts" in m]
    lines = [bold(pieces(m)[0][0]) for m in head]
    if earlier := c["earlier"] + turn - len(head):
        lines.append(f"**{plural(earlier, 'earlier message')}** · "
                     + (f"the last {turn - len(head)} in context.txt" if c["earlier"] else "in context.txt"))
    shown = [p for m in messages[turn:] for p in pieces(m)]
    texts = [unfence(text) if text else None for _, text, _ in shown]

    def write(texts):
        blocks = [bold(label) + (f"\n```{language}\n{text}\n```" if text is not None else "")
                  for (label, _, language), text in zip(shown, texts)]
        return "\n".join(lines) + "\n\n" + "\n".join(blocks)
    room = DESCRIPTION_LIMIT - len(write(["" if t is not None else None for t in texts]))
    lengths, cap = sorted(len(t) for t in texts if t), None
    for i, n in enumerate(lengths):  # the shortest whole, while the rest's share of what's left is longer
        if n * (len(lengths) - i) > room:
            cap = room // (len(lengths) - i)
            break
        room -= n
    if cap is not None:
        texts = [middle_cut(t, cap) if t and len(t) > cap else t for t in texts]
    description = write(texts)
    if len(description) > DESCRIPTION_LIMIT:  # too many blocks to show any of them
        return "\n".join(lines) + "\n\nThis turn is too long to show here: it's in context.txt.", False
    return description, cap is None and not earlier

# The Context action's answer for `target`, through send(content=None, embed=None, files=None)
async def explain_context(channel_id, guild, target, send):
    t = await asyncio.to_thread(find_trace, channel_id, target,
                                lambda t: (t.get("reply") or t.get("reaction") or t.get("status")) and t.get("context"))
    if t is None:
        await send("Nothing logged for that")
        return
    bot_name = t.get("bot_name") or (guild.me if guild else bot.user).display_name
    embed, attached = context_response(t, bot_name)
    files = [discord.File(io.BytesIO(data), filename) for filename, data in attached]
    try:
        await send(embed=embed, files=files)
    finally:
        for file in files:
            file.close()
            file.fp.close()

EXPLANATION_COLOR = 0x8796FF


def model_label(t):
    if t.get("requests") == 0 and t.get("reply") in NO_MONEY:
        return "None (out of credit)"
    # Preserve the model version recorded at generation time, even after a config change.
    return t.get("llm_model") or "Not recorded"


def percentage(part, total):
    fraction = part / total if total else 0
    return "<0.1%" if 0 < fraction < .001 else f"{fraction:.1%}"


# A bar drawn in text, so the embed needs no image: any share shows at least one cell, and only all of it fills every cell
def text_bar(part, total, cells=20):
    fraction = min(max(part / total if total else 0, 0), 1)
    filled = min(max(round(fraction * cells), 1 if fraction else 0), cells if fraction == 1 else cells - 1)
    return f"`{'▰' * filled}{'▱' * (cells - filled)}`"


def context_usage(t):
    tokens, window = t.get("llm_prompt_tokens"), t.get("llm_window")
    if tokens is None:
        return "Not recorded"
    if window:
        return f"{tokens:,} / {window:,} tokens · {percentage(tokens, window)} used"
    return f"{tokens:,} tokens"


def money(cost):
    return f"${cost:.6f} USD" if cost is not None else "Not recorded"


# One embed: the request, then the logged counts as fields, with text bars for the window and cache. What doesn't fit
# is attached, which Discord shows above the embed and can open without downloading — so it's uploaded again each
# time rather than cached as a link.
def context_response(t, bot_name):
    tokens, window, cached = t.get("llm_prompt_tokens"), t.get("llm_window"), t.get("llm_cached_tokens")
    c = t["context"]
    description, whole = context_description(c)
    files = [] if whole else [("context.txt", context_text(c).encode())]
    embed = discord.Embed(title=f"What {bot_name} was sent", description=description, color=EXPLANATION_COLOR)
    embed.add_field(name="Model", value=model_label(t))
    if (count := t.get("llm_messages")) is not None:
        embed.add_field(name="Chat messages", value=f"{count:,}")
    if tokens is not None:
        if (output := t.get("llm_completion_tokens")) is not None:
            embed.add_field(name="Output", value=f"{output:,} tokens")
        if window:
            usage = (f"{text_bar(tokens, window)} {percentage(tokens, window)} · "
                     f"{tokens:,} / {window:,} tokens")
        else:
            usage = f"{tokens:,} tokens"
        embed.add_field(name="Context window", value=usage, inline=False)
        # Part of the input, rather than extra window usage: read from the cache, written to it for the next request
        # (all of it, the first time after the system prompt changes), or neither
        if cached is not None and 0 <= cached <= tokens:
            written = t.get("llm_cache_write_tokens")
            counts = [f"{cached:,} read", *([f"{written:,} written"] if written is not None else [])]
            if (rest := tokens - cached - (written or 0)) >= 0:
                counts.append(f"{rest:,} uncached")
            embed.add_field(name="Input cache", value=f"{text_bar(cached, tokens)} {percentage(cached, tokens)} read\n"
                                                      + " · ".join(counts), inline=False)
    if t.get("no_context"):
        embed.set_footer(text="!nocontext · this thread")
    return embed, files


# Stats and Diagnostics: from the same log entry
async def explain_stats(channel_id, target, send, *, diagnostics=False):
    t = await asyncio.to_thread(find_trace, channel_id, target,
                                lambda t: t.get("reply") or t.get("reaction") or t.get("status"))
    if t is None:
        await send("Nothing logged for that")
        return
    await send(embed=diagnostics_response(t) if diagnostics else stats_response(t))


def stats_response(t):
    embed = discord.Embed(title="Stats", color=EXPLANATION_COLOR)
    embed.add_field(name="Model", value=model_label(t))
    embed.add_field(name="Total cost", value=money(t.get("cost")))
    usage = "No generation" if model_label(t).startswith("None") else context_usage(t)
    if (count := t.get("llm_messages")) is not None:
        usage += f"\n{count:,} chat messages"
    embed.add_field(name="Context", value=usage, inline=False)
    if warm_ups := t.get("warm_ups"):
        embed.add_field(name="Kept warm", value=f"{warm_ups:,} warm-up{'s' if warm_ups != 1 else ''} since the turn "
                                                f"before · {money(t.get('warm_cost'))}", inline=False)
    return embed


REQUEST_PURPOSES = {"reply": "Write the reply", "status": "Write the status"}


def diagnostics_response(t):
    embed = discord.Embed(title="Diagnostics", color=EXPLANATION_COLOR)
    calls = t.get("api_calls")
    if (requests := len(calls) if calls is not None else t.get("requests")) is not None:
        embed.add_field(name="Requests", value=f"{requests:,}")
    if (seconds := t.get("seconds")) is not None:
        embed.add_field(name="Total time", value=f"{seconds:.1f}s")
    embed.add_field(name="Total cost", value=money(t.get("cost")))
    if calls:
        groups = {}
        for call in calls:
            groups.setdefault((call["purpose"], call["model"]), []).append(call)
        for (purpose, model), group in groups.items():
            name = "Rocky" if model == LLM_MODEL else model
            costs = [c.get("cost") for c in group]
            known = [cost for cost in costs if cost is not None]
            cost = sum(known) if known else None
            failures = sum(c["status"] != 200 for c in group)
            detail = f"{name} · {plural(len(group), 'request')} · paid through Anthropic"
            price = money(cost) + (" reported" if known and len(known) != len(costs) else "")
            detail += f"\n**{price}** · `{model}`"
            if failures:
                detail += f"\n{plural(failures, 'failed attempt')}; unreported costs unavailable"
            stops = {}
            for c in group:
                if reason := stopped_early(c):
                    stops[reason] = stops.get(reason, 0) + 1
            if stops:
                detail += "\nStopped early: " + ", ".join(f"{r} ×{n}" if n > 1 else r for r, n in stops.items())
            embed.add_field(name=REQUEST_PURPOSES.get(purpose, purpose), value=detail, inline=False)
    cache = []
    cached = t.get("llm_cached_tokens")
    if (tokens := t.get("llm_prompt_tokens")) is not None:
        cache.append(f"{tokens:,} input tokens" + (f" ({cached:,} cached)" if cached is not None else ""))
    elif cached is not None:
        cache.append(f"{cached:,} cached input tokens")
    if (output := t.get("llm_completion_tokens")) is not None:
        cache.append(f"{output:,} output tokens")
    if cache:
        embed.add_field(name="Final generation", value=" · ".join(cache), inline=False)
    return embed


# Right-clicking a message for an action. Reading the logs can take longer than the 3s Discord waits for an answer, so
# it's deferred ("Rocky is thinking...") first.
@bot.tree.context_menu(name="Context")
async def context_action(interaction: discord.Interaction, target: discord.Message):
    await interaction.response.defer(ephemeral=True, thinking=True)
    await explain_context(interaction.channel_id, interaction.guild, target, answer_privately(interaction))

@bot.tree.context_menu(name="Stats")
async def stats_action(interaction: discord.Interaction, target: discord.Message):
    await interaction.response.defer(ephemeral=True, thinking=True)
    await explain_stats(interaction.channel_id, target, answer_privately(interaction))


@bot.tree.context_menu(name="Diagnostics")
async def diagnostics_action(interaction: discord.Interaction, target: discord.Message):
    await interaction.response.defer(ephemeral=True, thinking=True)
    await explain_stats(interaction.channel_id, target, answer_privately(interaction),
                        diagnostics=True)


# Messages the bot has taken on, so each is answered once: at startup, catch_up() can find one on_message is already
# answering (its reply not sent yet, so it looks missed), or the other way round. The latest only — catch_up() looks
# back CATCH_UP_WINDOW minutes.
taken: dict[int, None] = {}

async def respond(m, **extra):
    if m.id in taken:
        log.info(f"[SKIP] already answering {m.id}")
        return
    taken[m.id] = None
    if len(taken) > 1000:
        del taken[next(iter(taken))]
    handling.add(task := asyncio.current_task())
    try:
        await respond_traced(m, **extra)
    finally:
        handling.discard(task)


async def respond_traced(m, **extra):
    c = message_text(m) or "hello"
    log.info(f"[IN] {m.author}: {c[:80]}")
    # discord.py runs each event in its own task, so this trace only sees this message's requests
    t = {"at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "channel": getattr(m.channel, "name", None),
         "channel_id": m.channel.id, "message_id": m.id, "author": m.author.display_name, "message": c,
         "cost": 0.0, "requests": 0, **extra}
    trace.set(t)
    start = time.monotonic()
    try:
        await handle(m)
    finally:
        t["seconds"] = round(time.monotonic() - start, 1)
        write_trace(t)


# A message too long for Discord as several: each cut at its last sentence's end that fits, or else its last space
MESSAGE_LIMIT = 2000

def message_parts(text, limit=MESSAGE_LIMIT):
    parts = []
    while len(text) > limit:
        cut = max((m.end() for m in re.finditer(r"[.!?…](?=\s)", text[:limit])), default=0) or text.rfind(" ", 0, limit)
        cut = cut if cut > 0 else limit
        parts.append(text[:cut].strip())
        text = text[cut:].strip()
    return [*parts, text]

# What Rocky did besides talking, a subtext line each under its message, in the order it did them: what it did, not
# what came of it, which its message says. Not its reactions, which are seen anyway, nor what it noted, which is
# secret, nor calls that changed nothing in its memories. Only under a message, and not in its log — it has its calls
# there. What it wrote in a call (a drink, a fact) is kept to one short line, its links unpreviewed, so ACTION_LINES
# takes all of it out again: a preview would be read back as an [embed] of its message.
ACTION_CHARS = 100  # the most of what it wrote in a call that a line shows

def action_lines(shown):
    def brief(x):
        x = " ".join(x.split())
        x = x if len(x) <= ACTION_CHARS else x[:ACTION_CHARS - 1] + "…"
        return LINK.sub(lambda m: f"<{m[1]}>", x)
    lines = []
    for kind, a, b in shown:
        a, b = (brief(x) if isinstance(x, str) else x for x in (a, b))
        fact = " ".join(b.split(": ", 1)) if isinstance(b, str) else None  # "pip: likes lager" as "pip likes lager"
        if kind == "order":
            line = f"🍺 ordered {a}" + (f" for {b}" if b else "")
        elif kind == "unordered":
            line = f"🍺 couldn't order {a or 'a drink'}"
        elif kind == "bar":
            line = "🍺 checked the bar"
            if f"-# {line}" in lines:  # it sometimes looks twice in a turn
                continue
        elif kind == "look":
            line = f"👀 looked at {'the picture' if b == 1 else f'{b} pictures'}" if b else "👀 couldn't see a picture"
        elif kind == "note":
            line = "📝 made a note"
        elif kind == "book":  # not what it looked for: that can give away how the story ends
            line = "📖 checked the book" if a else "📖 couldn't check the book"
            if f"-# {line}" in lines:
                continue
        elif kind == "remember":
            line = f"🧠 remembered: {fact}"
        else:  # forget
            line = f"🗑️ forgot: {fact}"
        lines.append(f"-# {line}")
    return lines

def record_turn(chat, turn, bot_name):
    # its last request and what it answered, before a jump can drop any of it
    sent = request_items(**rh.render(chat, bot_name, until=turn.events[-1] if turn.events else turn.woke))
    note(context=request_record(sent, 1 + len(turn.events), turn.fact_count))
    note(llm="rocky", llm_model=LLM_MODEL,
         llm_messages=sum(e["type"] == "message" for e in chat.events), harness_requests=turn.requests,
         memory_kept=[list(k) for k in turn.kept],
         # a look's pictures stay in Rocky's log, and are only counted here: logs/ keeps every day
         rocky_events=[e | {"pictures": len(e["pictures"])} if e.get("pictures") else e for e in turn.events])


async def add_reaction(channel, target, emoji, vocab):
    try:
        await channel.get_partial_message(target).add_reaction(vocab.get(emoji, emoji))
        return True
    except (discord.HTTPException, TypeError) as e:  # an emoji Discord doesn't know, or a message gone
        log.warning(f"[ROCKY] react {emoji} on {target} failed: {e}")
        return False


# A draft gets one trace when decided, or at shutdown if its buttons are still open.
pending_drafts = set()

class NudgeView(discord.ui.View):
    def __init__(self, interaction, chat):
        super().__init__(timeout=300)
        self.original, self.chat = interaction, chat
        self.anchor = chat.events[-1]
        self.before = copy.deepcopy(rh.memory(chat.space)) if chat.space else {}
        self.memory = copy.deepcopy(self.before)

    async def draft(self, last, prompt):
        chat = copy.deepcopy(self.chat)
        chat.keep = False
        name = self.original.guild.me.display_name
        self.record = {"at": rh.clock().isoformat(timespec="seconds"), "channel": chat.channel,
                       "channel_id": chat.channel_id, "message": "/nudge", "bot_name": name,
                       "cost": 0.0, "requests": 0}
        pending_drafts.add(self)
        token = trace.set(self.record)
        start = time.monotonic()
        try:
            turn = self.turn = await rh.take_turn(chat, last, name, draft_memory=self.memory, draft_prompt=prompt)
            if not turn.text:
                return "Rocky didn't come up with a message."
            self.content = "\n".join([turn.text, *action_lines(turn.shown)])
            if len(self.content) > MESSAGE_LIMIT:
                return "Rocky's draft was too long to send as one message."
            record_turn(chat, turn, name)
            self.reactions = []
            for n, emoji in turn.reactions:
                if target := chat.discord_id(n):
                    self.reactions.append((chat.channel_of(n), target, emoji))
            self.asked = chat.asked
        finally:
            self.record["seconds"] = round(time.monotonic() - start, 1)
            trace.reset(token)

    def finish(self):
        if self not in pending_drafts:
            return
        pending_drafts.remove(self)
        self.stop()
        if "reply_id" in self.record:
            write_trace(self.record)
        elif self.record.get("api_calls"):
            # Only usage for unsent drafts. The text, tool calls and context stay private.
            fields = ("at", "channel_id", "cost", "requests", "api_calls", "seconds")
            write_trace({"nudge": "unsent"} | {k: self.record[k] for k in fields if k in self.record})

    async def interaction_check(self, interaction):
        if interaction.user.id != self.original.user.id or not await is_admin(interaction.user):
            await interaction.response.send_message("Only the admin who asked for this draft can use it.", ephemeral=True)
            return False
        return True

    async def on_timeout(self):
        self.finish()
        try:
            await self.original.edit_original_response(content="Draft expired.", embed=None, view=None)
        except discord.NotFound:  # already dismissed
            pass

    @discord.ui.button(label="Cancel")
    async def cancel(self, interaction, button):
        if self.is_finished():
            return
        self.finish()
        await interaction.response.edit_message(content="Cancelled.", embed=None, view=None)

    @discord.ui.button(label="Send", style=discord.ButtonStyle.success)
    async def send(self, interaction, button):
        if self.is_finished():
            return
        self.stop()
        handling.add(task := asyncio.current_task())
        try:
            await interaction.response.edit_message(content="Sending…", embed=None, view=None)
            async with gen_lock:
                error = await self.publish()
            if error:
                await interaction.edit_original_response(content=error)
                return
            vocab = emoji_vocabulary(self.original.guild)
            result = "Sent."
            for cid, target, emoji in self.reactions:
                channel = self.original.channel
                if channel.id != cid:
                    channel = bot.get_partial_messageable(cid)
                if not await add_reaction(channel, target, emoji, vocab):
                    result = "Sent, but some reactions failed."
            await interaction.edit_original_response(content=result)
        finally:
            self.finish()
            handling.discard(task)

    async def publish(self):
        chat, turn, channel = self.chat, self.turn, self.original.channel
        # Insert the turn where its request ended. Chatter since then keeps its place and any turn of its own.
        pos = next((i + 1 for i, e in enumerate(chat.events) if e is self.anchor), None)
        if (pos is None or any(e["type"] == "rocky" and not e.get("elsewhere") for e in chat.events[pos:])
                or turn.kept and rh.memory(chat.space) != self.before):
            return "Rocky has moved on. Run /nudge again for a fresh draft."
        try:
            sent = await channel.send(self.content, allowed_mentions=discord.AllowedMentions.none())
        except discord.HTTPException:
            return "Couldn't send the draft."
        turn.spoke["id"] = sent.id
        chat.ids[str(sent.id)] = "you"
        chat.events[pos:pos] = [turn.woke, *turn.events]
        rh.refresh_if_cold(chat, self.asked)
        chat.asked = max(chat.asked or self.asked, self.asked)
        chat.bot_name = self.record["bot_name"]
        del chat.warmed[:self.record.get("warm_ups", 0)]
        if self.memory != self.before:
            rh.memories[chat.space] = self.memory
            rh.memories_changed()
        rh.jump(chat)
        rh.changed(chat)
        self.record.update(reply=turn.text, reply_id=sent.id, sent=self.content)


@bot.tree.command(name="nudge", description="Privately preview what Rocky would say in this channel")
@discord.app_commands.guild_only()
@discord.app_commands.describe(prompt="Optional guidance for this draft, e.g. keep it short")
async def nudge_command(interaction: discord.Interaction, prompt: str = ""):
    await interaction.response.defer(ephemeral=True)
    if not await is_admin(interaction.user):
        await interaction.edit_original_response(content="Only bot admins can nudge Rocky.")
        return
    if not interaction.permissions.read_message_history or not interaction.app_permissions.read_message_history:
        await interaction.edit_original_response(content="You and Rocky both need Read Message History here.")
        return
    if has_credit is False:
        await interaction.edit_original_response(content="Rocky is out of credit.")
        return
    view = None
    try:
        channel = interaction.channel
        chat = rh.log_for(channel)
        await sync_channel(chat, channel, before=interaction)
        async with gen_lock:
            last = next((e for e in reversed(chat.events) if e["type"] == "message" and not e.get("deleted")), None)
            if not last:
                reason = "No chat to read here yet."
            else:
                view = NudgeView(interaction, chat)
                reason = await view.draft(last, prompt.strip())
    except Exception:
        log.exception("Drafting Rocky's message failed")
        reason = "Couldn't draft a message."
    if reason:
        if view is not None:
            view.finish()
        await interaction.edit_original_response(content=reason)
        return
    links = [f"{emoji} on [this message](https://discord.com/channels/{interaction.guild.id}/{cid}/{target})"
             for cid, target, emoji in view.reactions]
    embed = discord.Embed(title="Reactions", description="\n".join(links)) if links else None
    try:
        await interaction.edit_original_response(content=view.content, embed=embed, view=view,
                                                 allowed_mentions=discord.AllowedMentions.none())
    except discord.HTTPException:
        view.finish()
        raise


# Rocky takes its turn in the channel's log (rocky_harness) — its message, its reactions on any message
# there, and what it remembers. where: the channel it answers in, if not m's — the thread m opened; chat: the log, if not where's.
async def rocky_turn(m, bot_name, where=None, chat=None):
    where = where or m.channel
    chat = chat or rh.log_for(where)
    await sync_channel(chat, where, before=m)
    waking = rh.observe(m, chat)  # there already, unless it's one caught up on at startup
    if waking is None:  # nothing in it to answer: a bare !nocontext in a DM
        return
    async with gen_lock:  # no typing while it decides — it may only react (take_turn)
        turn = await rh.take_turn(chat, waking, bot_name, typing=where.typing)
    rh.changed(chat)  # saved whether or not it then posts: after a turn that only reacts, nothing else may change the log
    # Snapshot mention targets from the events actually supplied to this turn (before jump() or messages arriving during it)
    turn_start = next((i for i, e in enumerate(chat.events) if turn.events and e is turn.events[0]), len(chat.events))
    targets = mention_targets(chat.events[:turn_start], bot_name)
    record_turn(chat, turn, bot_name)
    rh.jump(chat)
    vocab = emoji_vocabulary(m.guild)
    for n, emoji in turn.reactions:
        target = m.id if n == waking["n"] else chat.discord_id(n)
        # where the message is: a thread's first is in the channel it was opened from
        cid = m.channel.id if target == m.id else chat.channel_of(n)
        channel = where if cid == where.id else m.channel if cid == m.channel.id else bot.get_partial_messageable(cid)
        await add_reaction(channel, target, emoji, vocab)
    if turn.reactions:
        note(reaction=" ".join(e for _, e in turn.reactions))
        log.info(f"[REACT] {' '.join(e for _, e in turn.reactions)} (${trace.get()['cost']:.5f})")
    if turn.quiet:
        note(quiet=True)
        log.info(f"[QUIET] (${trace.get()['cost']:.5f})")
    if waking.get("passed"):  # now, or before a restart
        taken.pop(m.id, None)  # so an edit that names it can still wake it
    if not turn.text:
        if has_credit is False and not turn.reactions:
            await answer_broke(m, where)
        return
    content, allowed = resolve_mentions(rh.unaddressed(turn.text, m.author.display_name), targets)
    note(reply=turn.text, sent=content)
    log.info(f"[OUT] {turn.text} (${trace.get()['cost']:.5f})")
    # Past Discord's limit, the rest follow the reply. They're one turn in the log, so any part is its message
    parts = message_parts(content)
    for line in action_lines(turn.shown):  # whole lines, so each part's are taken out when it's read back
        if len(parts[-1]) + 1 + len(line) <= MESSAGE_LIMIT:
            parts[-1] += "\n" + line
        else:
            parts.append(line)
    sent = await post_answer(m, where, parts[0], allowed)
    more = []
    for part in parts[1:]:
        try:
            more.append(await where.send(part, allowed_mentions=allowed))
        except discord.HTTPException as e:
            log.warning(f"[ROCKY] sending part {len(more) + 2} of {len(parts)} failed: {e}")
            break
    note(reply_id=sent.id, **({"reply_ids": [x.id for x in [sent, *more]]} if more else {}))
    turn.spoke["id"] = sent.id
    if more:
        turn.spoke["more_ids"] = [x.id for x in more]
    if rusers := {k: v for x in [sent, *more] for k, v in mentioned_users(x).items()}:
        turn.spoke["users"] = rusers
    for x in [sent, *more]:
        chat.ids[str(x.id)] = "you"
    rh.changed(chat)

# The answer to m: a Discord reply, or in the thread m opened, the next message there
async def post_answer(m, where, content, allowed=None):
    if where is not m.channel:
        try:
            return await where.send(content, allowed_mentions=allowed)
        except discord.Forbidden as e:  # a thread it could open but not post in: answered where it was asked
            log.warning(f"Posting in thread {where.id} failed, replying instead: {e}")
    return await m.reply(content, mention_author=False, allowed_mentions=allowed)

# Out of credit, a gif says so — to someone talking to it, not under chatter. Logged as the reply, so the actions find it.
async def answer_broke(m, where):
    if not should_respond(m):
        return
    gif = random.choice(NO_MONEY)
    log.info(f"[OUT] out of credit: {gif}")
    note(reply=gif, reply_id=(await post_answer(m, where, gif)).id)

# A !nocontext thread's name, and its log's: the question, without the tag to the bot. Rocky's log of a fallback answer
# has it too — named "DM" or the channel's, with nothing else in it, Rocky wrote notes on what to say in 2 of 6
# replays instead of saying it, and in none of 24 named from the question. Discord's longest is 100.
def thread_name(m):
    me = (m.guild.me if m.guild else bot.user).display_name
    name = " ".join(message_text(m).replace(f"@{me}", "").split()) or "nocontext"
    return name if len(name) <= 100 else name[:99] + "…"

# A !nocontext message's thread, opened on it, so it has the message's id, and Rocky's log of it, without memories,
# starting with the message. None in a DM, which has no threads, or if it couldn't be opened: then it's answered alone.
async def open_thread(m):
    if m.guild is None:
        return None
    try:
        if rh.thread_log(m.id):  # opened before a restart, and not answered: caught up on
            thread = m.guild.get_thread(m.id) or await bot.fetch_channel(m.id)
        else:
            thread = await m.create_thread(name=thread_name(m), auto_archive_duration=1440)
    except discord.HTTPException as e:  # no Create Public Threads permission, say
        log.warning(f"Opening a thread on {m.id} failed: {e}")
        return None
    rh.observe(m, rh.log_for(thread, memories=False))
    return thread

async def handle(m):
    # A !nocontext message is answered in its own thread, with no history — once in it, it's a channel like any other
    apart = no_context(m)
    if apart:
        thread = await open_thread(m)
        where = thread or m.channel
        note(no_context=True)
        if thread:
            # answered in the thread, so it's its; an action on the message, in the channel, finds it too
            note(channel=thread.name, channel_id=thread.id, from_channel_id=m.channel.id)
    else:
        thread, where = None, m.channel
        if rh.no_memories(m.channel):
            note(no_context=True)
    # Server nickname, so Rocky goes by the name people call the bot by
    bot_name = (m.guild.me if m.guild else bot.user).display_name
    note(bot_name=bot_name)
    try:
        if has_credit is False:
            if not apart and rh.has_log(m.channel.id):
                rh.observe(m)
            await answer_broke(m, where)
        elif apart:
            await rocky_turn(m, bot_name, where, None if thread else rh.apart(thread_name(m), m.channel.id))
        else:
            await rocky_turn(m, bot_name)
    except Exception as e:
        log.error(f"Error: {e}", exc_info=True)
        note(error=repr(e))
        if not should_respond(m):  # nobody's waiting for an answer
            return
        try: await post_answer(m, where, "...")
        except Exception: pass

# Keeps people's reactions on anything in Rocky's logs current
async def on_reaction_change(p, added):
    if p.user_id != bot.user.id and rh.logs_with(p.channel_id, p.message_id):
        name = await reactor_name(bot.get_guild(p.guild_id) if p.guild_id else None, p.user_id, p.member)
        rh.reacted(p.channel_id, p.message_id, emoji_text(p.emoji), name, added, uid=p.user_id)

@bot.event
async def on_raw_reaction_add(p):
    await on_reaction_change(p, True)

@bot.event
async def on_raw_reaction_remove(p):
    await on_reaction_change(p, False)

async def main():
    first_signal = None
    def on_signal():
        nonlocal first_signal
        if first_signal is None:
            first_signal = time.monotonic()
            stopping.set()
        elif time.monotonic() - first_signal > 1:
            log.warning("[STOP] quitting now, without finishing")
            os._exit(1)
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        loop.add_signal_handler(sig, on_signal)

    async with bot:
        running = asyncio.create_task(bot.start(TOKEN))
        await asyncio.wait([running, asyncio.create_task(stopping.wait())], return_when=asyncio.FIRST_COMPLETED)
        if running.done():
            running.result()  # login failed or the connection gave up — raise it
        if handling:
            log.info(f"[STOP] finishing {len(handling)} message(s) in progress — Ctrl-C again to quit now")
            await asyncio.gather(*handling, return_exceptions=True)
        # Writes that wait a moment so a burst writes once, done now rather than lost
        for view in list(pending_drafts):
            view.finish()
        rh.flush()
        log.info("[STOP] done")


if __name__ == "__main__":
    asyncio.run(main())
