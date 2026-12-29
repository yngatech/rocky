"""
Rocky as an agent: an LLM is Rocky, the channel is its conversation, and what it writes is posted, in every channel. A !nocontext message opens a thread, a channel of its own with a log like any other, but without memories.

Each channel is an append-only log of events. People's messages, reactions and edits come in as user turns, written as
XML with who, when and what they reply to. Rocky's turns are the assistant's: it thinks, then its text is its message,
and its tool calls are kept with their results, except that recall excerpts only go to the turn that asked.
At a jump, posted text moves to the channel archive (rocky_history). Deleted messages are blanked at a jump,
a warm-up, or after CACHE_HOURS without a request.

A channel Rocky has taken a turn in lately has its cache kept warm: before it lapses, a request that reads the log up
to where the last one ended resets its hour (warm), so the next turn after a quiet hour isn't read in full.

rocky_bot hands itself over with bind() — run as a script it's __main__, so importing it here would load a second bot.
"""

import asyncio
import base64
import contextlib
import html
import io
import json
import random
import re
import subprocess
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

from PIL import Image

import rocky_book
import rocky_history
import rocky_episodes

j = None

def bind(bot_module):
    global j
    j = bot_module

LOG_TOKENS = 90_000         # a log's size before its oldest half goes
CHARS_PER_TOKEN = 2.2       # estimate for our chat — a log is measured in characters, LOG_TOKENS turned into them
EVENT_CHARS = 60            # what an event's tags and attributes add to its text, counting a log's characters
FILL = 0.5                  # a new log, filled from the channel's history up to this share of LOG_TOKENS
MAX_TOKENS = 8000           # its thinking, its message and its tool calls, only to stop a runaway: live, ≤300 a request
FOLLOW_UPS = 4              # requests after one with nothing to say yet, for what it then says — at the bar it has
                            # gone bar, react, bar, and at 2 ended its turn before speaking
CACHE = {"type": "ephemeral", "ttl": "1h"}
CACHE_HOURS = 1             # CACHE's lifetime — after this long without a request, the next is read in full anyway
KEEP_WARM_HOURS = 25        # cover a next-day return to a regular channel (0 disables warming)
FACT_CHARS = 100            # a remembered fact's longest
PICTURES = 4                # most pictures a look shows, from one message
PICTURE_SIDE = 1024         # a picture's longest side, shrunk to it — ~1400 tokens at most, square; text in a
                            # screenshot or meme still reads
PICTURE_BYTES = 20_000_000  # most of a picture downloaded
FRAMES = 9                  # a gif is seen as this many of its frames, evenly through it with the first and last,
                            # 3 to a row in one picture: a 640×358 gif's 9 are ~790 tokens, where its first frame was
                            # ~300 and a photo is ~1400. With 6, a mic drop's mic in the air fell between them
FRAME_PIXELS = 50_000_000   # most of a gif decoded, its frames × their size — each is decoded from the one before —
FRAME_COUNT = 1000          # and most of its frames: ~0.3s of CPU at most, and a gif bigger is seen up to there.
                            # Counting its frames still reads all of it: ~1s for 20MB of 1-pixel frames
PICTURE_CHARS = 1400 * 2.2  # a picture in the log, counted as text for its size (chars): its most tokens, in chars
SAVE_AFTER = 2              # seconds after a change before a log or the memories are written, so a burst writes once
# Adaptive thinking at low effort, with summaries kept in the log.
THINKING = {"thinking": {"type": "adaptive", "display": "summarized"}, "output_config": {"effort": "low"}}
LOG_DIR = Path(__file__).parent / "rocky_logs"          # a channel's log each, gitignored
MEMORY_PATH = Path(__file__).parent / "rocky_memories.json"
HERE = Path(__file__).parent
UPDATES_FROM = ["rocky_harness.py"]  # changes to Rocky: commits touching these come to its logs as <update>s
NO_UPDATE = "Rocky-update: none"     # a line of its own in a commit's message keeps it from them: plumbing he needn't hear of

HARNESS = """

This is #{channel} on Discord, as it happens. People's messages come to you as <message> elements: who sent it (from), when (at, {timezone} time), its number (id), and the message it replies to (reply_to). to="you" marks one sent to you — tagging you, or replying to you. woke_you="yes" marks each that woke you. The ones since your last turn are what you're answering now — several, when they came at once: answer them all in your one message, saying who's who. Older ones have had their turn. Reactions, edits and deletions show up as they happen: an <edit> marked to="you" made its message one to you. Your own earlier messages are your turns. An <update> is a change to you, like a new tool, at the point it happened: tell them about it when they ask what's new with you, or it's what's being talked about, but don't announce it out of nowhere.

Your turn is what you write: it's posted in the channel as your reply to the first message that woke you. So write only {bot}'s message, in his voice — never notes about the chat or about what {bot} would say — and don't start it with @ their name. You can also use tools. Your message can come before your calls, in the same response, or after them, once you've seen what they did. Wait to see what a tool did before you speak only to look{think_back} and at the bar (below):
- react: put an emoji on a message. When someone speaks to you, answer in words. A question to you always gets an answer in words, yes-or-no ones too, and so does a request. A reaction can go with your words, but on its own it reads as not answering, so it's only for when words would add nothing.
{memory_tools}- note: write something down for yourself.
- bar: see whether the bar is open, and what's on.
- order: order a drink at the bar, for you or for someone here.
- look: see the pictures in a message. A [photo], [gif] or [sticker], or a link, is all you know of a picture until you look — so when you're shown one, or asked about one, look and write nothing yet: you'll see it, and then answer. Never say what's in a picture you haven't looked at.
{book_tool}{memories}

The bar is {bar}, down the road, named after Grace's ship, and its drinks after things from your story too: a question about Astrophage, the Blip-A, Tau Ceti, Eridani, the Petrova line or xenonite themselves is about your life, not the bar, so answer it without calling bar. It keeps hours, and some days it doesn't open at all, or something's run out — so when you want a drink, or someone asks you to get one, call bar or order and write nothing yet: you'll see what the bar says, and then tell them in words what happened — open or not, ordered or not — not just a reaction.

Nobody sees your notes or your thinking: only your message and your reactions are seen. So when you're asked to keep something to yourself — a number you've picked, the answer in a guessing game — note the actual number or answer, and leave it out of your message. It's a game, so play it fair: check each guess against your note and say whether they've got it (yes, or no), and say the answer once they've got it or give up. Your notes stay with your turns, so you'll still know it later."""

# The parts of HARNESS for memories — a log without them (Log.space None) has neither, nor the tools
MEMORY_TOOLS = """- remember: keep a fact for later chats in this server — whenever a message to you has one, as well as answering it. About a person — food, pets, jobs, where they live, teams, trips, plans, big news, or anything someone asks you to remember — only from what they or a friend said. About {bot} — what you say you like or are — so you answer the same next time. One short fact each, written to follow its name ("is vegetarian"). Not small talk, not a summary of the chat, nothing already in <memories>.
- forget: drop a fact by its number, when someone says it's wrong, asks you to forget it, or it has changed — and then remember the new one in the same response.
"""
MEMORIES = "Your saved facts at the start of this turn are in <memories>. Never mention reacting, remembering, forgetting or noting in your message."
NO_MEMORIES = ("This thread is apart from the rest of the server: you have no memories here, and nothing said here is "
               "kept for later. Never mention reacting or noting in your message.")
MEMORY_CALLS = {"remember", "forget"}
# After HARNESS in the channels where everything people say wakes it (rocky_bot.WAKE_CHANNELS)
OVERHEAR = """In this channel you hear everything: any message can wake you, not only one to you. One with woke_you="yes" but no to="you" is something you overheard. Work out who it's for:
- You. People here often carry on talking with you without tagging you: a follow-up to what you just said, an answer to your question, a word about you or your status. Answer it as you would any message to you.
- Anyone, and you have something worth adding, like an answer or a joke. Join in, briefly, or just react.
- Someone else, or nobody. Call stay_quiet and write nothing. Two people talking to each other don't need you in the middle, and neither does a "lol", a link, or someone remarking on their day to nobody in particular ("ugh, so tired"), however kind your answer would be. If you're not sure, stay quiet.
Messages marked to="you" always get an answer in words, never stay_quiet. Never say that you're staying quiet, or that you overheard."""
# The part of HARNESS for think_back — only with the book (rocky_book.available)
BOOK_TOOL = """- think_back: remember something from your old life. Your story only covers part of it. When someone asks or tells you something about your past, your people or what you had, and your story and description don't settle it, think back and write nothing yet. Check even if you're sure you know, especially before telling someone they're wrong. Not for everyday chat or the bar. What comes back is Grace's telling of it: there "I" is Grace, and "Rocky" or "he" is you. It's what you lived, seen through your friend's eyes: answer from it as your own memory, in your own words: never quote it, not even a line someone says in it. Answer only what they asked, not everything it tells you. Don't remember what comes back: you can always think back again. How it all ended is still only for when they ask.
"""
BOOK_HEAD = "What you remember, as Grace told it: his \"I\" is Grace, and \"Rocky\" is you. Say it in your own words, never his."

TOOLS = [
    {"name": "react", "description": "Put an emoji on a message.",
        "input_schema": {"type": "object", "required": ["emoji"], "properties": {
            "emoji": {"type": "string", "description": "One emoji, or a server emoji by name, like :blobwave:"},
            "message": {"type": "integer", "description": "The message's id; leave out for the first that woke you"}}}},
    {"name": "remember", "description": "Keep a fact for later chats in this server.",
        "input_schema": {"type": "object", "required": ["about", "fact"], "properties": {
            "about": {"type": "string", "description": "The person's name as it is in the chat, your own name, or a short topic"},
            "fact": {"type": "string", "description": "Short, to follow the name: \"is vegetarian\""}}}},
    {"name": "forget", "description": "Drop a remembered fact.",
        "input_schema": {"type": "object", "required": ["number"], "properties": {
            "number": {"type": "integer", "description": "The fact's number in <memories>"}}}},
    {"name": "note", "description": "Write something down for yourself, like a secret you've been asked to keep. Nobody else sees it.",
        "input_schema": {"type": "object", "required": ["text"], "properties": {
            "text": {"type": "string", "description": "What to keep, like \"picked 4\""}}}},
    {"name": "bar", "description": "See whether the bar is open, and its menu.",
        "input_schema": {"type": "object", "properties": {}}},
    {"name": "order", "description": "Order a drink at the bar.",
        "input_schema": {"type": "object", "required": ["drink"], "properties": {
            "drink": {"type": "string", "description": "As it is on the menu"},
            "for": {"type": "string", "description": "Who it's for, by their name in the chat; leave out for you"}}}},
    {"name": "look", "description": "See the pictures in a message: photos, gifs, stickers and links' previews.",
        "input_schema": {"type": "object", "properties": {
            "message": {"type": "integer", "description": "The message's id; leave out for the first that woke you"}}}},
    {"name": "think_back", "description": "Remember something from your life before this server: the parts of Grace's telling where it happens.",
        "input_schema": {"type": "object", "required": ["what"], "properties": {
            "what": {"type": "string", "description": "What to remember, written as Grace would tell it in his story: a sentence with its names and the words it would use, like \"Rocky shows me the workshop on his ship, the Blip-A\""}}}},
]
STAY_QUIET = {"name": "stay_quiet", "description": "Say nothing this time, when what woke you wasn't for you.",
              "input_schema": {"type": "object", "properties": {}}}
# Calls whose result it needs before it speaks: what it wrote alongside one isn't posted
WAIT_FOR = {"recall", "bar", "order", "look", "think_back"}


# The bar: a pub with a menu and hours, in TIMEZONE. Some days it doesn't open, and some days a drink has run out —
# picked from the date, so a day is the same however often Rocky asks.
BAR = "The Hail Mary"
MENU = {  # drink: price
    "Astrophage Amber": 5.40, "Tau Ceti Pale Ale": 5.80, "Eridani Stout": 6.10, "Blip-A Lager": 4.90,
    "Petrova Line Sour": 6.50, "Xenonite Cider": 5.20, "Ammonia-Free Lemonade": 2.80,
}
HOURS = {0: (16, 23), 1: (16, 23), 2: (16, 23), 3: (16, 23), 4: (12, 24), 5: (12, 24), 6: (12, 22)}  # Monday's 0
SHUT = ["a taumoeba leak in the cellar", "a private party", "the landlord's at a wedding", "a staff shortage",
        "pest control", "the card machine's down and so is the till", "the Astrophage tank's being drained",
        "a xenonite refit"]
SHUT_DAYS = 0.15            # a day's chance it doesn't open
SOLD_OUT = 0.4              # a day's chance a drink has run out

def clock():  # now — the bar's, and when things happen in a log
    return datetime.now(timezone.utc)

def bar_today(day):
    pick = random.Random(day.isoformat())
    shut = pick.choice(SHUT) if pick.random() < SHUT_DAYS else None
    out = pick.choice(list(MENU)) if pick.random() < SOLD_OUT else None
    return shut, out

# (open, what the bar says): its menu if it's open, or why not and when it next opens
def bar_state(now=None):
    now = (now or clock()).astimezone(j.TIMEZONE)
    shut, out = bar_today(now.date())
    opens, closes = HOURS[now.weekday()]
    if shut:
        why = f"Closed today: {shut}."
    elif now.hour < opens:
        return False, f"Closed. Opens at {opens}:00."
    elif now.hour >= closes:
        why = "Closed for the night."
    else:
        menu = "; ".join(f"{d} £{p:.2f}" + (" (run out)" if d == out else "") for d, p in MENU.items())
        until = "midnight" if closes == 24 else f"{closes}:00"
        last = " Last orders!" if (now.hour, now.minute) >= (closes - 1, 45) else ""
        return True, f"{BAR} is open until {until}.{last} Menu: {menu}."
    for ahead in range(1, 8):  # when it next opens
        day = (now + timedelta(days=ahead)).date()
        if not bar_today(day)[0]:
            name = "tomorrow" if ahead == 1 else f"{day:%A}"
            return False, f"{why} Next open {name} from {HOURS[day.weekday()][0]}:00."
    return False, why

def menu_drink(asked):
    asked = re.sub(r"[^a-z]", "", asked.lower())
    return next((d for d in MENU if asked and (asked in re.sub(r"[^a-z]", "", d.lower()))), None)


# Memories: facts kept with remember, a list for each server (and each DM) — every channel of a server shares them.
# {space: {"next": the next number, "facts": [{"n", "about", "fact", "at"}]}}, in MEMORY_PATH.
memories: dict[str, dict] = {}
memories_loaded = False
memories_save = None

def memory(space):
    global memories_loaded
    if not memories_loaded:
        memories_loaded = True
        memories.update(j.read_json(MEMORY_PATH) or {})
    return memories.setdefault(space, {"next": 1, "facts": []})

def save_memories():
    global memories_save
    memories_save = None
    j.write_json(MEMORY_PATH, memories, indent=1)

def memories_changed():
    global memories_save
    if memories_save is None:
        try:
            memories_save = asyncio.get_running_loop().call_later(SAVE_AFTER, save_memories)
        except RuntimeError:  # no loop (a script) — now
            save_memories()


# What happened in a channel, oldest first. Events are dicts with a "type" and "at":
#   message:  {"n", "author", "uid", "text", "to_bot", "reply_to": n or "you", "you_said": that message of Rocky's,
#              "older": {"author": a name or "you", "text"} when what it replies to isn't in the log, "woke": it woke Rocky,
#              "passed": it wasn't to him, and he stayed quiet}
#   reaction: {"on": n or "you", "you_said", "emoji", "author", "removed"}
#   edit:     {"on": n, "text", "to_bot": it made the message one to Rocky, and woke him (rocky_bot), "woke"}
#   deleted:  {"on": n or "you", "you_said"}  — and the message gets "deleted"; tidy() then blanks it ("gone")
#   rocky:    {"text", "calls": [{"id", "name", "arguments"}], "reasoning", "id": its Discord message,
#              "more_ids": the messages after it, when it was too long for one}
#   result:   {"id", "content", "on": a look's message n, "pictures": a look's, as data: URLs}  — what came of a call,
#             right after its turn
#   nudge:    a chance to join in, without anyone addressing Rocky
#   update:   {"commit", "subject"}  — a change to Rocky, deployed: a commit to UPDATES_FROM
# ids: Discord message id to n, or to "you" for Rocky's own.
@dataclass
class Log:
    channel: str
    space: str = "test"                        # whose memories it has: a server's, or a DM's — None for none
    channel_id: int = 0
    events: list = field(default_factory=list)
    next_n: int = 1
    ids: dict = field(default_factory=dict)
    seeded: bool = False                       # filled from the channel's history, the first time it was needed
    asked: datetime = None                     # the last request, a turn's or a warm-up's, to know when the cache goes
    code: str = None                           # the last commit it was told about (updates)
    keep: bool = True                          # saved in LOG_DIR — not one for a single answer (apart)
    bot_name: str = None                       # its name at its last turn, in the system prompt: a warm-up's is the same
    warmed: list = field(default_factory=list) # what each warm-up since its last turn cost, for that turn's Stats
    archive: dict = field(default_factory=dict)
    pending: dict = field(default_factory=dict)   # archived pairs waiting for background review, by speaker
    episodes: list = field(default_factory=list)
    verified: set = field(default_factory=set)  # speakers checked this Discord session, never persisted
    retry_after: datetime = None
    synced_at: datetime = None                 # latest timestamp loaded from disk, so post-restart sync stops there

    def message(self, author, text, at, to_bot=False, reply_to=None, uid=None, discord_id=None, you_said=None,
                older=None, users=None, roles=None):
        e = {"type": "message", "n": self.next_n, "author": author, "uid": uid, "at": at, "text": text,
             "to_bot": to_bot, "reply_to": reply_to, "you_said": you_said}
        for k, v in (("older", older), ("users", users), ("roles", roles)):
            if v:
                e[k] = v
        self.next_n += 1
        self.events.append(e)
        if discord_id:
            self.ids[str(discord_id)] = e["n"]
        return e

    # after: an event to put it right after — its turn goes where its request ended, before what came meanwhile
    def add(self, type, after=None, **fields):
        e = {"type": type, "at": fields.pop("at", None) or clock(), **fields}
        i = next((i + 1 for i in range(len(self.events) - 1, -1, -1) if self.events[i] is after), len(self.events))
        self.events.insert(i, e)
        return e

    def discord_id(self, n):
        return next((int(i) for i, v in self.ids.items() if v == n), None)

    # The channel message n is in: the log's, but for a thread's first, the message it's on, in the channel
    def channel_of(self, n):
        return next((e.get("in") for e in self.events if e["type"] == "message" and e["n"] == n), None) or self.channel_id

    def rocky_text(self, discord_id):
        return next((e["text"] for e in reversed(self.events) if e["type"] == "rocky" and
                     (e.get("id") == discord_id or discord_id in e.get("more_ids", []))), "")


def attr(v):
    return html.escape(str(v), quote=True)

def when(at):
    return at.astimezone(j.TIMEZONE)

def snippet(text, n=40):
    return text if len(text) <= n else text[:n - 1] + "…"

# People's events since Rocky's last turn, as one user message: a <day> line when the date changes, then a line each
def people_turn(events, clock):
    lines = []
    for e in events:
        if e["type"] == "message":
            if (day := f"{when(e['at']):%a} {when(e['at']).day} {when(e['at']):%b}") != clock.get("day"):
                clock["day"] = day
                lines.append(f"<day>{day}</day>")
            to = (' to="you"' if e["to_bot"] else "") + (' woke_you="yes"' if e.get("woke") else "")
            reply = ""
            if e["reply_to"] == "you":
                reply = f' reply_to="your message: {attr(snippet(e.get("you_said") or ""))}"'
            elif e["reply_to"]:
                reply = f' reply_to="{e["reply_to"]}"'
            elif o := e.get("older"):
                whose = "your older message" if o["author"] == "you" else f'an older message from {o["author"]}'
                reply = f' reply_to="{attr(whose + ": " + o["text"])}"'
            head = f'<message id="{e["n"]}" from="{attr(e["author"])}" at="{when(e["at"]):%H:%M}"{to}{reply}'
            lines.append(f'{head} deleted="yes"/>' if e.get("gone") else
                         f'{head}>{html.escape(e["text"], quote=False)}</message>')
        elif e["type"] == "reaction":
            on = f'your message: {snippet(e.get("you_said") or "")}' if e["on"] == "you" else e["on"]
            removed = ' removed="yes"' if e.get("removed") else ""
            lines.append(f'<reaction from="{attr(e["author"])}" emoji="{attr(e["emoji"])}" on="{attr(on)}"{removed}/>')
        elif e["type"] == "edit":
            to = (' to="you" woke_you="yes"' if e.get("woke") else ' to="you"' if e.get("to_bot") else "")
            lines.append(f'<edit id="{e["on"]}"{to}>{html.escape(e["text"], quote=False)}</edit>')
        elif e["type"] == "deleted":
            on = f'your message: {snippet(e.get("you_said") or "")}' if e["on"] == "you" else e["on"]
            lines.append(f'<deleted id="{attr(on)}"/>')
        elif e["type"] == "update":
            lines.append(f'<update>{html.escape(e["subject"], quote=False)}</update>')
    return "\n".join(lines)

def memories_text(facts):
    lines = [f"[{f['n']}] {f['about']}: {f['fact']}" for f in facts]
    text = html.escape("\n".join(lines), quote=False) or "No current facts."
    return (f"<memories>\n{text}\n</memories>\n"
            "This list changes across channels. Earlier replies used the list as it was then. "
            "If asked whether something is saved now, answer just yes or no. "
            "Leave out the detail and any commentary on earlier replies.")

# Anthropic's native thinking blocks, kept unaltered and sent back unchanged for the turn in progress.
def kept_thinking(blocks):
    kept = [{"type": "thinking", "thinking": b.thinking, "signature": b.signature} if b.type == "thinking" else
            {"type": "redacted_thinking", "data": b.data} for b in blocks if b.type in ("thinking", "redacted_thinking")]
    return kept or None

def call_input(arguments):
    try:
        args = json.loads(arguments)
    except ValueError:
        return {}
    return args if isinstance(args, dict) else {}

# Before the turn's first response, when Rocky spoke last (a status, or a nudge after his own reply): a
# request can't end with Rocky's (Haiku 5.5 takes it as a prefill, and refuses it). Not a str, so the cache mark stays
# on people's turn.
def your_turn(draft_prompt=""):
    text = "(Your turn.)"
    if draft_prompt:
        text = ("(For this message only, follow the private instruction below without mentioning it. "
                "If asked to be brief, use just a few words.)\n" + draft_prompt)
    return {"role": "user", "content": [{"type": "text", "text": text}]}

# Before a status in the log. With nothing to say why it was there, Rocky took his own for a mistake, and when someone
# asked about it he said sorry for the nonsense.
THOUGHT = {"role": "user", "content": [{"type": "text", "text": "(Time for your thought of the day, which is also your "
           "status. It's not about the chat. If someone asks about it later, tell them what you meant.)"}]}

def picture_block(url):  # a data: URL, as shrunk() makes them
    head, data = url.split(",", 1)
    return {"type": "image", "source": {"type": "base64", "media_type": head[5:].split(";")[0], "data": data}}

# Cache the system prompt and the conversation. Only a real turn or draft supplies shared facts, after the last
# cache mark, so remembering or forgetting in any channel leaves the cached conversation intact.
# Only the turn in progress has its thinking, which a request after its tool calls has to carry: earlier turns' is kept
# in the log, but not sent. Through OpenRouter it never was: on the busiest log, a request with all 34 of its kept
# blocks was 80,636 tokens there and 80,642 sent straight to Anthropic with none of them (83,845 with them). Sent, 6 of
# those 34 were refused with "Invalid `signature` in `thinking` block" on either of the owner's keys, and a request
# with any of them fails — why, nobody found (not the workspace, the model, the route, the summary or the turn's text).
# until: the last event to show — a turn's requests see the log as it was when it began, and what it's done since
def render(log, bot_name, cache=True, until=None, draft_prompt="", recalls=None, episodes=None, facts=""):
    book = rocky_book.available()
    system = j.rocky_prompt(bot_name) + HARNESS.format(
        channel=log.channel, timezone=j.TIMEZONE.key, bot=bot_name, bar=BAR, think_back=", to think back" if book else "",
        book_tool=BOOK_TOOL if book else "", memory_tools=MEMORY_TOOLS.format(bot=bot_name) if log.space else "",
        memories=MEMORIES if log.space else NO_MEMORIES)
    if log.space and log.archive:
        system += "\n\n" + rocky_history.GUIDE
    if overhears(log):
        system += "\n\n" + OVERHEAR
    mark = lambda text: [{"type": "text", "text": text, **({"cache_control": CACHE} if cache else {})}]
    messages = []
    pending, clock = [], {}

    def flush():
        if pending:
            messages.append({"role": "user", "content": people_turn(pending, clock)})
            pending.clear()

    end = next((i + 1 for i in range(len(log.events) - 1, -1, -1) if log.events[i] is until), len(log.events))
    # the turn in progress: Rocky's events at the end, after the last of people's
    current = next((i + 1 for i in range(end - 1, -1, -1) if log.events[i]["type"] not in ("rocky", "result")), 0)
    for i, e in enumerate(log.events[:end]):
        if e["type"] == "rocky":
            flush()
            content = list(e.get("reasoning") or []) if i >= current else []  # first
            if e["text"]:
                content.append({"type": "text", "text": e["text"]})
            content += [{"type": "tool_use", "id": c["id"], "name": c["name"], "input": call_input(c["arguments"])}
                        for c in e["calls"]]
            if not content:  # a reply read back from Discord with no words left: nothing to send
                continue
            if i >= current and not e.get("elsewhere") and messages and messages[-1]["role"] == "assistant":
                messages.append(your_turn())  # as its first request had it, in the ones after
            if e.get("elsewhere"):
                messages.append(THOUGHT)
            messages.append({"role": "assistant", "content": content})
        elif e["type"] == "result":
            result = {"type": "tool_result", "tool_use_id": e["id"], "content": e["content"]}
            if recalls and i >= current and e["id"] in recalls:
                result["content"] = recalls[e["id"]]
            if e.get("pictures"):
                result["content"] = [{"type": "text", "text": e["content"]}, *map(picture_block, e["pictures"])]
            if messages[-1]["role"] == "user":  # after the turn's other results: a result always follows its turn
                messages[-1]["content"].append(result)
            else:
                messages.append({"role": "user", "content": [result]})
        elif e["type"] == "nudge":
            # Keep the draft's facts after any earlier memory calls, even if nobody has spoken since.
            if i == current - 1 and (draft_prompt or (facts and not pending)):
                flush()
                draft = your_turn(draft_prompt)
                if facts:
                    draft["content"].append({"type": "text", "text": facts})
                    facts = ""
                messages.append(draft)
        else:
            pending.append(e)
    flush()
    # The last of people's turns: the end of the request, or, in the request after a tool call, where the one before
    # ended — marked only when it was last, that request after a tool call read only the system prompt
    # from the cache, and paid for the whole log (~0.47¢ for 47K tokens, where a turn was ~0.05¢)
    last = max((i for i, m in enumerate(messages) if m["role"] == "user" and isinstance(m["content"], str)), default=None)
    if last is not None and (cache or episodes or facts):
        messages[last] = {"role": "user", "content": mark(messages[last]["content"])}
        if facts:
            messages[last]["content"].append({"type": "text", "text": facts})
        if episodes and (extra := rocky_episodes.prompt(episodes)):
            messages[last]["content"].append({"type": "text", "text": extra})
    return {"system": mark(system), "messages": messages}

@dataclass
class Turn:
    text: str = ""
    reactions: list = field(default_factory=list)  # [(message n, emoji)]
    kept: list = field(default_factory=list)       # what remember and forget did
    shown: list = field(default_factory=list)      # its calls that are shown under its message (rocky_bot.action_lines)
    spoke: dict = None                             # the log's event for its message, to give it its Discord id
    requests: int = 0
    fact_count: int | None = None
    events: list = field(default_factory=list)     # its events in the log — its turns and their calls' results
    woke: dict = None                              # what woke it: a message, edit or nudge
    quiet: bool = False                            # it chose to say nothing (stay_quiet), to what wasn't to it


def use(log, call, waking, draft_memory=None):
    f = call.get("function") or {}
    try:
        args = json.loads(f.get("arguments") or "{}")
        if f.get("name") in MEMORY_CALLS:
            if not log.space:
                return None, "No memories here."
            kept = draft_memory if draft_memory is not None else memory(log.space)
        if f.get("name") == "react":
            return ("react", args.get("message") or waking["n"], args["emoji"]), "Reacted."
        if f.get("name") == "remember":
            fact = {"n": kept["next"], "about": args["about"].strip().lstrip("@"), "fact": args["fact"].strip().rstrip("."),
                    "at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
            # Its thinking once spilled into a fact ("favourite film is Rocky — no, Project Hail Mary? Avoid; keep
            # simple"), and was kept twice
            if len(fact["fact"]) > FACT_CHARS or "?" in fact["fact"]:
                return None, f"Not kept: one short, settled fact, under {FACT_CHARS} characters."
            if same := next((x for x in kept["facts"] if (x["about"].lower(), x["fact"].lower()) ==
                             (fact["about"].lower(), fact["fact"].lower())), None):
                return None, f"Already remembered as [{same['n']}]."
            kept["next"] += 1
            kept["facts"].append(fact)
            if draft_memory is None:
                memories_changed()
            return ("remember", fact["n"], f"{fact['about']}: {fact['fact']}"), f"Remembered as [{fact['n']}]."
        if f.get("name") == "forget":
            n, facts = int(args["number"]), kept["facts"]
            gone = next((x for x in facts if x["n"] == n), None)
            if gone:
                facts.remove(gone)
                if draft_memory is None:
                    memories_changed()
            return ("forget", n, gone and f"{gone['about']}: {gone['fact']}"), "Forgot it." if gone else "No such fact."
        if f.get("name") == "note":
            if not str(args.get("text") or "").strip():
                return None, "Nothing to note."
            return ("note", None, None), "Noted."  # its call in the log is the note, and only there
        if f.get("name") == "bar":
            return ("bar", None, None), bar_state()[1]
        if f.get("name") == "order":
            is_open, says = bar_state()
            asked = str(args.get("drink") or "").strip()
            drink, who = menu_drink(asked), str(args.get("for") or "").strip().lstrip("@")
            if not is_open:
                return ("unordered", drink or asked, None), says
            if not drink:
                return ("unordered", asked, None), f"Not on the menu. {says}"
            if drink == bar_today(clock().astimezone(j.TIMEZONE).date())[1]:
                return ("unordered", drink, None), f"The {drink}'s run out today. {says}"
            return ("order", drink, who or None), f"Ordered: {drink}{f' for {who}' if who else ''}, £{MENU[drink]:.2f}."
        return None, f"No tool called {f.get('name')!r}."
    except (ValueError, KeyError, TypeError) as e:
        return None, f"That didn't work: {e!r}"

# A Tenor gif's embed has only a still (…AAAAe/name.png) and an MP4; the same gif is at …AAAAd/name.gif. Klipy's, from
# Discord's picker, have the moving gif itself (an animated WebP) as their thumbnail.
TENOR_STILL = re.compile(r"^(https://media\d*\.tenor\.com/[\w-]+)AAAAe/([^/?#]+)\.png$")

# The pictures in a Discord message, each a (data: URL, how many frames it shows): its images, its embeds' (a gif, a
# link's preview) and its stickers. Fetched again when it looks: attachment links expire after a day or so.
async def pictures(log, n):
    if not isinstance(n, int) or not (discord_id := log.discord_id(n)):
        return None
    channel_id = log.channel_of(n)
    channel = j.bot.get_channel(channel_id) or await j.bot.fetch_channel(channel_id)
    m = await channel.fetch_message(discord_id)
    urls = [a.url for a in m.attachments if (a.content_type or "").startswith("image/")]
    urls += [x.url for e in m.embeds for x in (e.image, e.thumbnail) if x and x.url]
    urls += [s.url for s in m.stickers if str(getattr(s.format, "name", "")) != "lottie"]
    found = []
    async with j.aiohttp.ClientSession() as session:
        for url in dict.fromkeys(urls):
            if len(found) == PICTURES:
                break
            for u in dict.fromkeys((TENOR_STILL.sub(r"\1AAAAd/\2.gif", url), url)):  # Tenor's gif, else its still
                try:
                    async with session.get(u, timeout=j.aiohttp.ClientTimeout(total=30)) as r:
                        if r.status == 200 and (picture := await asyncio.to_thread(shrunk, await body(r))):
                            found.append(picture)
                            break
                except (j.aiohttp.ClientError, asyncio.TimeoutError):
                    if u == url:
                        raise
    return found

# A response's body, up to PICTURE_BYTES. One content.read gives only what's arrived so far, and a photo cut short
# isn't a picture
async def body(r):
    data = bytearray()
    while len(data) < PICTURE_BYTES and (chunk := await r.content.read(PICTURE_BYTES - len(data))):
        data += chunk
    return bytes(data)

# A picture as a JPEG data: URL no bigger than PICTURE_SIDE, and how many frames it shows: a gif's (or animated WebP's
# or PNG's) FRAMES, 3 to a row in order, or those that could be read of one cut short. None if it isn't a picture.
# CPU-bound: run it in a thread.
def shrunk(data):
    frames, gap = [], 4
    try:
        img = Image.open(io.BytesIO(data))
        try:  # not a multi-page TIFF's pages
            n = img.n_frames if img.format in ("GIF", "WEBP", "PNG") else 1
        except Exception:  # cut short where it can't count them: its first frame
            n = 1
        n = max(1, min(n, FRAME_COUNT, FRAME_PIXELS // max(1, img.width * img.height)))
        picks = sorted({round(k * (n - 1) / (FRAMES - 1)) for k in range(FRAMES)})
        cols, rows = min(3, len(picks)), -(-len(picks) // 3)
        for i in picks:
            img.seek(i)
            frames.append(img.convert("RGBA"))
            frames[-1].thumbnail(((PICTURE_SIDE + gap) // cols - gap, (PICTURE_SIDE + gap) // rows - gap))
    except Exception:  # not a picture, or cut short, or broken: what could be read of it
        if not frames:
            return None
    cols, rows, (w, h) = min(3, len(frames)), -(-len(frames) // 3), frames[0].size
    sheet = Image.new("RGB", (cols * (w + gap) - gap, rows * (h + gap) - gap), "white")  # and a sticker's see-through parts
    for k, frame in enumerate(frames):
        sheet.paste(frame, (k % 3 * (w + gap), k // 3 * (h + gap)), mask=frame.getchannel("A"))
    out = io.BytesIO()
    sheet.save(out, "JPEG", quality=85)
    return "data:image/jpeg;base64," + base64.b64encode(out.getvalue()).decode(), len(frames)

# look: the result's text, and its pictures
async def look(log, arguments, waking):
    try:
        n = json.loads(arguments or "{}").get("message") or waking["n"]
    except (ValueError, AttributeError):
        n = waking["n"]
    try:
        found = await pictures(log, n)
    except j.discord.NotFound:
        return n, f"Message {n} was deleted.", []
    except Exception as e:
        j.log.warning(f"[ROCKY] looking at message {n} failed: {e!r}")
        return n, f"Couldn't see message {n}'s pictures.", []
    if found is None:
        return n, f"No message {n} to look at.", []
    if not found:
        return n, f"Message {n} has no pictures.", []
    moving = "moments of it in order"
    if len(found) > 1:
        text = f"Message {n}'s {len(found)} pictures{f' (a gif as {moving})' if any(k > 1 for _, k in found) else ''}:"
    else:
        text = f"Message {n}'s {'picture' if found[0][1] == 1 else f'gif: {found[0][1]} {moving}'}:"
    return n, text, [url for url, _ in found]

# think_back: what comes back, and whether anything did. The search is in a thread, so the loop goes on meanwhile.
async def think_back(arguments):
    try:
        what = str(json.loads(arguments or "{}").get("what") or "").strip()
    except (ValueError, AttributeError):
        what = ""
    if not what:
        return "Remember what? Say what you're thinking back to.", False
    try:
        found = await asyncio.to_thread(rocky_book.search, what)
    except Exception as e:
        j.log.warning(f"[ROCKY] thinking back failed: {type(e).__name__}")  # not e: it can hold the book's text
        return "You can't remember that right now.", False
    if not found:
        return "Nothing comes back about that.", False
    return BOOK_HEAD + "".join(f"\n\n<passage>\n{p}\n</passage>" for p in found), True

# What it wrote, as a message — or nothing: told it can say nothing, Haiku has written "(silent)" or "."
def said(content, bot_name):
    text = j.clean_llm(content or "", bot_name)
    return "" if not re.search(r"\w", text) or re.fullmatch(r"[(\[*].*[)\]*]", text) else text

async def recall(log, what):
    # Messages may have changed while Rocky was offline. Never answer from the local index alone.
    if not j.bot.user:  # Offline replays cannot verify whether an excerpt is still visible.
        return "Earlier messages unavailable."
    channel = j.bot.get_channel(log.channel_id) or j.bot.get_partial_messageable(log.channel_id)
    keys = await asyncio.to_thread(rocky_history.matches, log.archive.copy(), what)
    found = {}
    for key in keys:
        try:
            m = await channel.fetch_message(int(key))
        except j.discord.NotFound:
            log.archive.pop(key, None)
            rocky_episodes.prune(log)
            changed(log)
            continue
        except (j.discord.HTTPException, j.aiohttp.ClientError, asyncio.TimeoutError):
            continue
        if key not in log.archive:
            continue
        if j.no_context(m) or not (text := j.message_text(m)):
            del log.archive[key]
            rocky_episodes.prune(log)
            changed(log)
            continue
        line = f"{m.author.display_name}: {text}"
        if line != log.archive[key]:
            rocky_episodes.prune(log, key)
            log.archive[key] = line
            changed(log)
        found[key] = (m.created_at, line)
    return "\n".join(html.escape(f"{when(at):%Y-%m-%d %H:%M} {line[:500]}", quote=False)
                     for key, (at, line) in found.items() if log.archive.get(key) == line) or "No earlier messages found."


def earlier(log, waking):
    if not log.keep or not log.space or not waking.get("uid") or str(waking["uid"]) not in log.verified:
        return []
    for e in reversed(log.events):
        if e["type"] == "rocky" and not e.get("elsewhere"):
            break
        if e.get("woke") and e.get("uid") != waking["uid"]:
            return []  # mixed or ambiguous turn
    return [x for x in log.episodes if x["uid"] == str(waking["uid"])]


async def check_exchanges(log, uid):
    # Re-read a bounded slice before drafting, too. Don't submit text deleted while we were offline.
    pairs = log.pending[uid]
    authors = {key: (offset, author) for a, b, start in pairs
               for key, offset, author in ((a, start, int(uid)), (b, 7, j.bot.user.id))}
    channel = j.bot.get_channel(log.channel_id) or j.bot.get_partial_messageable(log.channel_id)
    after = j.discord.utils.snowflake_time(min(map(int, authors))) - timedelta(milliseconds=1)
    before = j.discord.Object(id=max(map(int, authors)) + 1)
    valid = set()
    async for m in channel.history(after=after, before=before, oldest_first=False, limit=1500):
        key = str(m.id)
        if key in authors:
            offset, author = authors[key]
            if (m.author.id == author and not j.no_context(m)
                    and j.message_text(m) == log.archive.get(key, "")[offset:]):
                valid.add(key)
    if log.pending.get(uid) is not pairs:
        return False
    kept = [pair for pair in pairs if pair[0] in valid and pair[1] in valid]
    if not kept:
        del log.pending[uid]
        return False
    log.pending[uid] = kept
    return True


async def verify_episodes(log, uid):
    # A restart or missed gateway session can hide edits and deletions. Never stall a reply for these reads.
    verified = log.verified
    channel = j.bot.get_channel(log.channel_id) or j.bot.get_partial_messageable(log.channel_id)
    for x in list(log.episodes):
        if x["uid"] != uid or x not in log.episodes:
            continue
        for a, b, start in x["pairs"]:
            if x not in log.episodes:
                break
            for key, offset, author in ((a, start, int(uid)), (b, 7, j.bot.user.id)):
                try:
                    m = await channel.fetch_message(int(key))
                except j.discord.NotFound:
                    deleted(log.channel_id, int(key))
                    break
                if (m.author.id != author or j.no_context(m)
                        or j.message_text(m) != log.archive.get(key, "")[offset:]):
                    if key in log.archive:
                        edited(m)
                    break
    if any(x["uid"] == uid for x in log.episodes):
        verified.add(uid)


# Whether everything people say there wakes it — not a !nocontext answer's log, which has the channel's id
def overhears(log):
    return bool(log.space) and log.channel_id in j.WAKE_CHANNELS

def tools_for(log):
    left = set() if log.space else set(MEMORY_CALLS)
    if not rocky_book.available():
        left.add("think_back")
    tools = [t for t in TOOLS if t["name"] not in left]
    if log.space and log.archive:
        tools.append(rocky_history.RECALL)
    if overhears(log):
        tools.append(STAY_QUIET)
    return tools

def mark_wake(log, waking, turn):
    # A message edited to be to it woke it with that edit, which is marked, not the message as it was first sent:
    # that line is in the cache, and stays as it was
    woke = turn.woke = next((e for e in reversed(log.events)
                             if e["type"] == "edit" and e["on"] == waking["n"] and e.get("to_bot")), waking)
    # Already in one of its turns' requests, before what it said: it's had its answer. Its messages from outside a turn
    # (spoke_elsewhere) don't count — a status posted while a message waited doesn't answer it
    after = next((i for i, e in enumerate(log.events) if e is woke), len(log.events))
    if any(e["type"] == "rocky" and not e.get("elsewhere") for e in log.events[after + 1:]):
        return False
    # or, for an edit, a turn that was deciding when it came reacted to the message: that turn went before the edit
    if woke is not waking and any(e["type"] == "rocky" and any(reacts_to(c, waking["n"]) for c in e["calls"])
                                  for e in log.events):
        return False
    # Every message to it since it last spoke is this turn's: one that came while it waited is in this request, and has
    # no turn of its own. Marked for good, so the turn it's in reads the same in every later request
    since = max((i for i, e in enumerate(log.events) if e["type"] == "rocky"), default=-1)
    for e in log.events[since + 1:]:
        if e["type"] in ("message", "edit") and e.get("to_bot") and not e.get("gone"):
            e["woke"] = True
    woke["woke"] = True
    return True

# Rocky's turn after `waking` (already in the log): its message and tool calls, often in one response. A response that
# made calls and said nothing gets another request, for what it then says — or doesn't, after a reaction. Its requests
# go through rocky_bot.llm_message, which counts their cost on the trace.
# typing: the channel's typing() — shown only for a request after one that did more than react. Discord shows "rocky
# is typing" for ~10s after it's sent, and nothing stops it but a message, so shown while it decided, it lingered after
# a turn that only reacted.
async def take_turn(log, waking, bot_name="rocky", typing=None, draft_memory=None, draft_prompt=""):
    turn = Turn()
    if draft_memory is not None:
        # The last message is the default for look and react. Nobody tagged Rocky or asked a question.
        turn.woke = log.add("nudge")
    elif not mark_wake(log, waking, turn):
        return turn
    # Whether it may say nothing: only to what it overheard, not to a message to it or for a draft someone asked for
    since = max((i for i, e in enumerate(log.events) if e["type"] == "rocky"), default=-1)
    may_pass = (overhears(log) and draft_memory is None
                and not any(e.get("woke") and e.get("to_bot") for e in [turn.woke, *log.events[since + 1:]]))
    now = clock()
    refresh_if_cold(log, now)
    log.bot_name = bot_name
    token = j.trace.set({"cost": 0.0, "requests": 0}) if j.trace.get() is None else None
    if log.warmed:  # what kept this turn's cache warm, on its Stats
        j.note(warm_ups=len(log.warmed), warm_cost=sum(log.warmed))
        log.warmed = []
    # Where its turn goes: what came while it was deciding comes after, has its own turn, and isn't in its follow-ups.
    # Put before, the next turn's request ended with Rocky's, and Haiku 5.5 refused it (no prefill)
    began = log.events[-1]
    reacted = None  # whether its last response only reacted — none yet
    recalls = {}
    try:
        # Freeze the same user turn across tool follow-ups. Its calls and results describe changes made since.
        facts = ""
        if log.space:
            saved = (draft_memory if draft_memory is not None else memory(log.space))["facts"]
            turn.fact_count = len(saved)
            facts = memories_text(saved)
        episodes = [] if draft_memory is not None else earlier(log, waking)
        if episodes:
            j.note(episodes=len(episodes))
        for _ in range(1 + FOLLOW_UPS):
            seen = turn.events[-1] if turn.events else began
            # no typing while it decides, nor after a reaction: it may say nothing
            async with typing() if typing and reacted is False else contextlib.nullcontext():
                request = render(log, bot_name, until=seen, draft_prompt=draft_prompt, recalls=recalls, facts=facts,
                                 episodes=[x if x in log.episodes else None for x in episodes])
                if request["messages"][-1]["role"] == "assistant":
                    request["messages"].append(your_turn())
                response = await j.llm_message(MAX_TOKENS, **request, tools=tools_for(log), **THINKING)
            if response is None:
                break
            turn.requests += 1
            log.asked = now  # only once one went through: a request that failed refreshed no cache
            calls = [{"id": b.id, "name": b.name, "arguments": json.dumps(b.input, ensure_ascii=False)}
                     for b in response.content if b.type == "tool_use"]
            text = said(j.text_in(response), bot_name)
            # Written before it saw what the bar said — it'll say what happened next request. Left out of the log
            # too, so it isn't shown a message that was never posted. The same for words alongside stay_quiet
            waits = any(c["name"] in WAIT_FOR for c in calls)
            if waits or any(c["name"] == "stay_quiet" for c in calls):
                text = ""
            if may_pass and not text and not calls and not turn.events:
                # Quiet without saying so: logged as if it had, or it would be asked about the same messages next time
                calls = [{"id": f"quiet_{waking['n']}", "name": "stay_quiet", "arguments": "{}"}]
            if not text and not calls:
                break  # nothing said or done — an empty turn isn't one the model can be shown later
            e = log.add("rocky", after=seen, text=text, calls=calls, reasoning=kept_thinking(response.content))
            turn.events.append(e)
            for c in calls:
                if c["name"] == "look":
                    on, result, found = await look(log, c["arguments"], waking)
                    turn.events.append(log.add("result", after=turn.events[-1], id=c["id"], content=result, on=on,
                                               pictures=found))
                    turn.shown.append(("look", on, len(found)))
                    continue
                if c["name"] == "stay_quiet":
                    turn.quiet = may_pass
                    turn.events.append(log.add("result", after=turn.events[-1], id=c["id"], content="You said nothing."
                                               if may_pass else "You've been asked to speak: answer in words."))
                    continue
                if c["name"] == "recall" and log.space and log.archive:
                    # Only the follow-up request sees the excerpts, never the saved result or later turns.
                    try:
                        async with asyncio.timeout(5):
                            recalls[c["id"]] = await recall(log, call_input(c["arguments"]).get("what"))
                    except TimeoutError:
                        recalls[c["id"]] = "Earlier messages unavailable."
                    turn.events.append(log.add("result", after=turn.events[-1], id=c["id"],
                                               content="Searched earlier messages."))
                    continue
                if c["name"] == "think_back":
                    result, remembered = await think_back(c["arguments"])
                    turn.events.append(log.add("result", after=turn.events[-1], id=c["id"], content=result))
                    turn.shown.append(("book", remembered, None))
                    continue
                if c["name"] == "forget" and episodes:
                    number = call_input(c["arguments"]).get("number")
                    if type(number) is int and -len(episodes) <= number < 0:
                        episode = episodes[-number - 1]
                        if episode in log.episodes:
                            log.episodes.remove(episode)
                            changed(log)
                        turn.events.append(log.add("result", after=turn.events[-1], id=c["id"], content="Forgot it."))
                        continue
                done, result = use(log, {"function": c}, waking, draft_memory)
                turn.events.append(log.add("result", after=turn.events[-1], id=c["id"], content=result))
                if done and done[0] == "react":
                    turn.reactions.append(done[1:])
                elif done:
                    if done[0] in MEMORY_CALLS:
                        turn.kept.append(done)
                    if done[0] != "forget" or done[2]:  # not a forget of no fact
                        turn.shown.append(done)
            if text:
                turn.text, turn.spoke = text, e
                break
            if turn.quiet:
                if not turn.reactions:
                    turn.woke["passed"] = True
                break
            # After a reaction it sees it reacted, and can still speak — after a second, it's done
            only_reacted = any(c["name"] == "react" for c in calls) and all(c["name"] in ("react", "note") for c in calls)
            if only_reacted and reacted:
                break
            reacted = only_reacted
    finally:
        if token is not None:
            j.trace.reset(token)
    return turn

# The log's oldest half goes once it's over LOG_TOKENS: everything before a message, so no turn loses its results.
def chars(log):
    return sum(len(e.get("text") or e.get("content") or "") + EVENT_CHARS
               + sum(len(c["arguments"]) for c in e.get("calls", []))
               + PICTURE_CHARS * len(e.get("pictures") or []) for e in log.events)

# A new log's size, read back from the channel's history: what a jump leaves, so it isn't cut on its first turn
def fill_chars():
    return LOG_TOKENS * CHARS_PER_TOKEN * FILL

def jump(log):
    if chars(log) <= LOG_TOKENS * CHARS_PER_TOKEN:
        return False
    cut = next((i for i in range(len(log.events) // 2, len(log.events)) if log.events[i]["type"] == "message"), None)
    if cut is None:
        return False
    if log.keep and log.space:
        rocky_history.archive(log, cut)
    log.events[:] = log.events[cut:]
    kept = {e["n"] for e in log.events if e["type"] == "message"}
    log.ids = {i: n for i, n in log.ids.items() if n == "you" or n in kept}
    tidy(log)
    j.log.info(f"[ROCKY] #{log.channel} jumped to {len(log.events)} events")
    return True

def refresh_if_cold(log, now):
    if log.asked and (now - log.asked).total_seconds() > CACHE_HOURS * 3600:
        tidy(log)  # the cache has gone, so this request is read in full anyway

# Blank deleted messages and remove their edits and <deleted> marks. Until then Rocky sees what was deleted.
def tidy(log):
    gone = {e["n"] for e in log.events if e["type"] == "message" and e.get("deleted")}
    for e in log.events:
        if e["type"] == "message" and e["n"] in gone:
            e["gone"], e["text"] = True, ""
            e.pop("users", None)
            e.pop("roles", None)
    log.events[:] = [e for e in log.events if not (e["type"] in ("edit", "deleted") and e["on"] in gone)]
    for e in log.events:  # and what it saw of their pictures
        if e["type"] == "result" and e.get("on") in gone and e.get("pictures"):
            e["content"], e["pictures"] = f"Message {e['on']} was deleted.", []
    changed(log)


# Refresh near expiry, leaving three minutes for a busy bot. If several channels are due together, start
# earlier: the loop only has one slot per minute. Skip the final minute to avoid paying for a write in flight.
def warming(now):
    if not KEEP_WARM_HOURS:
        return None
    load_warm()
    due = []
    for log in logs.values():
        if not (log.keep and log.bot_name and log.asked) or now - log.asked >= timedelta(minutes=59):
            continue
        turns = (e["at"] for e in reversed(log.events) if e["type"] == "rocky" and not e.get("elsewhere"))
        last = next(turns, None)
        if not last or now - last >= timedelta(hours=KEEP_WARM_HOURS):
            continue
        if now - last < timedelta(hours=3) or any(timedelta(hours=4) <= last - t <= timedelta(days=4) for t in turns):
            due.append(log)
    due.sort(key=lambda log: log.asked)
    for i, log in enumerate(due):
        if now - log.asked >= timedelta(minutes=56 - i):
            return due[0]
    return None

# Load recent logs for warming, and any with background work, before anyone talks there.
warm_loaded = False

def load_warm():
    global warm_loaded
    if warm_loaded:
        return
    warm_loaded = True
    since = clock() - timedelta(hours=CACHE_HOURS)
    for path in LOG_DIR.glob("*.json") if LOG_DIR.is_dir() else []:
        try:
            saved = json.loads(path.read_text())
            asked = saved.get("asked")
            if saved.get("pending") or saved.get("episodes") or (asked and datetime.fromisoformat(asked) > since):
                log_for(SimpleNamespace(id=int(path.stem), name=None, guild=None))  # its name and space are saved
        except (OSError, ValueError) as e:
            j.log.warning(f"Reading {path.name} for warming failed: {e}")

# A warm-up: the request its last turn made, up to where that one's cache mark was — its last people's turn before
# Rocky's latest turn — so it reads that cache entry and resets its hour, and the next turn's request, which starts
# with it, reads it too. Not people's events since: they're one user message that grows until Rocky's next turn, and an
# entry written for it now would be lost when it grew, along with the one before it, which only this would have read.
# The same system prompt, tools and thinking as a turn's, through the same llm_message: a request that
# differed would write a new entry instead. No output: max_tokens 0 only reads the request into the cache.
# Tidy first so a deleted message is blanked even when the cache never goes cold.
# warm_request: tidied and rendered at once, while no turn is in progress — warm sends it, and a turn can start meanwhile.
def warm_request(log):
    tidy(log)
    last = next((e for e in reversed(log.events) if e["type"] in ("rocky", "result") and not e.get("elsewhere")), None)
    request = render(log, log.bot_name, until=last)
    messages = request["messages"]
    while messages and (messages[-1]["role"] != "user" or messages[-1]["content"][0].get("type") == "tool_result"):
        messages.pop()  # the turn itself, its thinking too: what the cache mark before it covers is all it refreshes
    return request

async def warm(log, request):
    began = clock()
    if not request["messages"] or await j.llm_message(0, **request, tools=tools_for(log), **THINKING) is None:
        return False
    log.asked = max(log.asked, began)  # a turn that started meanwhile asked later
    log.warmed.append((j.trace.get() or {}).get("cost", 0))
    changed(log)
    return True


# Live logs, one for each channel Rocky has taken a turn in, kept in LOG_DIR
logs: dict[int, Log] = {}

def has_log(channel_id):
    return channel_id in logs or (LOG_DIR / f"{channel_id}.json").exists()
log_saves: dict[int, object] = {}

def plain(v):
    return v.isoformat() if isinstance(v, datetime) else v

def save_log(log):
    log_saves.pop(log.channel_id, None)
    # Older versions require the "shown" key to load the conversation. The facts live in MEMORY_PATH.
    saved = {"channel": log.channel, "space": log.space, "next_n": log.next_n, "ids": log.ids, "shown": [],
             "seeded": log.seeded, "asked": plain(log.asked), "code": log.code, "bot_name": log.bot_name,
             "warmed": log.warmed, "archive": log.archive, "pending": log.pending, "episodes": log.episodes,
             "events": [{k: plain(v) for k, v in e.items()} for e in log.events]}
    j.write_json(LOG_DIR / f"{log.channel_id}.json", saved)

def changed(log):
    if log.keep and log.channel_id not in log_saves:
        try:
            log_saves[log.channel_id] = asyncio.get_running_loop().call_later(SAVE_AFTER, save_log, log)
        except RuntimeError:
            save_log(log)

# Everything waiting to be written, now: at shutdown, so a turn just before a restart isn't lost — the next request
# would then differ from the last, and read only what came before it from the cache
def flush():
    for log in [log for log in logs.values() if log.channel_id in log_saves]:
        log_saves[log.channel_id].cancel()
        save_log(log)
    if memories_save is not None:
        memories_save.cancel()
        save_memories()

# memories: False for a !nocontext thread's, new — it has nothing from before, so it's seeded already
def log_for(channel, memories=True):
    if (log := logs.get(channel.id)) is not None:
        return log
    space = str(channel.guild.id) if getattr(channel, "guild", None) else f"dm-{channel.id}"
    log = Log(getattr(channel, "name", None) or "DM", space if memories else None, channel.id, seeded=not memories)
    try:
        saved = json.loads((LOG_DIR / f"{channel.id}.json").read_text())
        log.next_n, log.ids, log.seeded = saved["next_n"], saved["ids"], saved["seeded"]
        log.space = saved.get("space", log.space)
        log.archive = saved.get("archive", {}) if log.space else {}
        if not getattr(channel, "name", None):  # only its id: a thread's log, found by its first message
            log.channel = saved.get("channel", log.channel)
        if log.space:
            log.pending, log.episodes = saved.get("pending", {}), saved.get("episodes", [])
            rocky_episodes.prune(log)
        log.asked = saved.get("asked") and datetime.fromisoformat(saved["asked"])
        log.events = [e | {"at": datetime.fromisoformat(e["at"])} if e.get("at") else e for e in saved["events"]]
        log.code, log.bot_name, log.warmed = saved.get("code"), saved.get("bot_name"), saved.get("warmed", [])
        log.synced_at = max((e["at"] for e in log.events if e.get("at")), default=None)
        updated(log)
    except FileNotFoundError:
        log.code = head()  # a new log starts as Rocky is now
    except Exception as e:  # unreadable — start again, from the channel's history
        j.log.warning(f"Loading the log for #{log.channel} failed: {e}")
    logs[channel.id] = log
    return log

# A !nocontext thread: every message in it is to Rocky, and its log has no memories
def no_memories(channel):
    return isinstance(channel, j.discord.Thread) and memoryless(channel.id)

# Read from its file once, for a log that isn't loaded: a log never gains or loses its memories
saved_memoryless: dict[int, bool] = {}

def memoryless(channel_id):
    if (log := logs.get(channel_id)) is not None:
        return log.space is None
    if channel_id not in saved_memoryless:
        try:
            saved_memoryless[channel_id] = json.loads((LOG_DIR / f"{channel_id}.json").read_text()).get("space", "") is None
        except FileNotFoundError:
            return False  # not yet: it may be a thread about to open
        except (OSError, ValueError):
            saved_memoryless[channel_id] = False
    return saved_memoryless[channel_id]

# The log of the !nocontext thread opened on a message, which has the message's id, or None
def thread_log(message_id):
    return log_for(SimpleNamespace(id=message_id, name=None, guild=None)) if memoryless(message_id) else None

# The logs a message is in: its channel's, and the !nocontext thread opened on it, which it starts. Loaded if they
# aren't yet — after a restart, a channel's is only loaded when something's said there, and a reaction, edit or
# deletion before that would be lost.
def logs_with(channel_id, message_id):
    found = []
    if has_log(channel_id):  # a channel Discord hasn't cached yet by its id: its name and space are saved
        found.append(log_for(j.bot.get_channel(channel_id) or SimpleNamespace(id=channel_id, name=None, guild=None)))
    if message_id != channel_id and (log := thread_log(message_id)):
        found.append(log)
    return found

# A log for one answer, with nothing before it and no memories, never saved: a !nocontext message where there's no
# thread for it — in a DM, or when one couldn't be opened
def apart(name, channel_id):
    return Log(name, None, channel_id, seeded=True, keep=False)

# Updates: commits to UPDATES_FROM since a log's last, as <update>s at its end — appended, so the cache keeps all
# before them. Only the subject, without its scope or PR number ("give Rocky a bar to order drinks from"): the repo is
# public, but bodies are long.
def git(*args):
    try:
        return subprocess.run(["git", *args], cwd=HERE, capture_output=True, text=True, timeout=10, check=True).stdout
    except (OSError, subprocess.SubprocessError) as e:
        j.log.warning(f"git {args[0]} failed: {e}")
        return None

def head():
    return (git("rev-parse", "HEAD") or "").strip() or None

def updates(since_commit):
    found = []
    for line in (git("log", "--reverse", "--invert-grep", f"--grep=^{NO_UPDATE}$", "--format=%H%x00%ct%x00%s",
                     f"{since_commit}..HEAD", "--", *UPDATES_FROM) or "").splitlines():
        commit, at, subject = line.split("\0", 2)
        found.append({"commit": commit, "at": datetime.fromtimestamp(int(at), timezone.utc),
                      "subject": re.sub(r"^[\w ,/-]+: |\s*\(#\d+\)$", "", subject)})
    return found

def updated(log):
    now = head()
    if not now or now == log.code:
        return False
    new = updates(log.code) if log.code else []
    for u in new:
        log.add("update", **u)
    log.code = now
    changed(log)
    if new:
        j.log.info(f"[ROCKY] #{log.channel} told of {len(new)} update(s)")
    return bool(new)

# What a message replies to when the log doesn't have it — from before the log, or a command — as Discord sent it
# with the reply: who said it, and the start of it, since it's nowhere else Rocky can see. None if Discord didn't
# send it, or it's deleted or has no text.
def replied_outside(m):
    r = m.reference.resolved or j.bot._connection._get_message(m.reference.message_id)
    if r is None or isinstance(r, j.discord.DeletedReferencedMessage) or not (text := j.message_text(r)):
        return None
    return {"author": "you" if r.author.id == j.bot.user.id else r.author.display_name, "text": snippet(text, 200)}

# A message in the channel, as it arrives: people's and other apps' — not Rocky's own (its turns add those), or
# !nocontext messages (rocky_bot keeps those out of the channel's). Returns its event, or None. log: m's channel's,
# unless it's another's — a !nocontext message starts its thread's.
def observe(m, log=None):
    log = log or log_for(m.channel)
    if (n := log.ids.get(str(m.id))) is not None:
        return next((e for e in log.events if e.get("n") == n), None)
    if m.author.id == j.bot.user.id or not (text := j.message_text(m)):
        return None
    reply_to = you_said = older = None
    if m.reference and m.reference.message_id:
        reply_to = log.ids.get(str(m.reference.message_id))
        if reply_to == "you":
            you_said = log.rocky_text(m.reference.message_id)
        elif reply_to is None and log.space:  # a !nocontext one shows nothing from outside it
            older = replied_outside(m)
    e = log.message(m.author.display_name, text, m.created_at, to_bot=j.should_respond(m), reply_to=reply_to,
                    uid=m.author.id, discord_id=m.id, you_said=you_said, older=older,
                    users=j.mentioned_users(m), roles=[r.name for r in m.role_mentions])
    if m.channel.id != log.channel_id:
        e["in"] = m.channel.id
    changed(log)
    return e

# Someone's reaction on a message in a log, added or taken off
def reacted(channel_id, message_id, emoji, author, added=True, uid=None):
    for log in logs_with(channel_id, message_id):
        if (on := log.ids.get(str(message_id))) is not None:
            log.add("reaction", on=on, you_said=log.rocky_text(message_id) if on == "you" else None, emoji=emoji,
                    author=author or "someone", removed=not added,
                    **({"uid": uid} if uid is not None and author else {}))
            changed(log)

# A message edited. to_bot: the edit made it one to Rocky, and wakes him (rocky_bot.on_raw_message_edit). One edited
# into a !nocontext question is its thread's alone, as it would have been sent.
def edited(m, to_bot=False):
    for log in logs_with(m.channel.id, m.id):
        if str(m.id) in log.archive:
            rocky_episodes.prune(log, str(m.id))
            if not j.no_context(m) and (text := j.message_text(m)):
                log.archive[str(m.id)] = f"{m.author.display_name}: {text}"
            else:
                del log.archive[str(m.id)]
            changed(log)
            continue
        if not isinstance(n := log.ids.get(str(m.id)), int):
            continue
        if log.channel_id == m.channel.id and j.no_context(m):
            for e in log.events:
                if e["type"] == "message" and e["n"] == n:
                    e["deleted"] = True
                    changed(log)
                    break
            continue
        text = j.message_text(m)
        last = next((e["text"] for e in reversed(log.events)
                     if e["type"] == "message" and e["n"] == n or e["type"] == "edit" and e["on"] == n), None)
        if text and (text != last or to_bot):
            extra = {k: v for k, v in (("to_bot", True if to_bot else None),
                                       ("users", j.mentioned_users(m)),
                                       ("roles", [r.name for r in m.role_mentions])) if v}
            log.add("edit", on=n, text=text, **extra)
            changed(log)

# Whether Rocky has had m to answer: it, or an edit to it, was to him, he answered it though it wasn't, or he reacted
# to it. None if no log has it.
def had(m):
    found = None
    for log in logs_with(m.channel.id, m.id):
        if not isinstance(n := log.ids.get(str(m.id)), int):
            continue
        found = bool(found) or any(e["type"] == "message" and e["n"] == n and (e["to_bot"] or e.get("woke") and not e.get("passed")) or
                                   e["type"] == "edit" and e["on"] == n and e.get("to_bot") or
                                   e["type"] == "rocky" and any(reacts_to(c, n) for c in e["calls"]) for e in log.events)
    return found

def reacts_to(call, n):
    try:
        return call["name"] == "react" and json.loads(call["arguments"]).get("message") == n
    except (ValueError, AttributeError):
        return False

# A message deleted: marked now, and blanked at the next tidy
def deleted(channel_id, message_id):
    for log in logs_with(channel_id, message_id):
        if log.archive.pop(str(message_id), None) is not None:
            rocky_episodes.prune(log)
            changed(log)
            continue
        if (on := log.ids.get(str(message_id))) is None:
            continue
        if on == "you":
            for e in log.events:
                if e["type"] == "rocky" and (e.get("id") == message_id or message_id in e.get("more_ids", [])):
                    e["deleted"] = True
            log.add("deleted", on="you", you_said=log.rocky_text(message_id))
        else:
            message = next((e for e in log.events if e["type"] == "message" and e["n"] == on), None)
            if message is None or message.get("deleted"):
                continue
            message["deleted"] = True  # not shown until tidy, so nothing earlier in the request changes yet
            log.add("deleted", on=on)
        changed(log)

# One of Rocky's messages from outside a turn (a status posted in STATUS_CHANNEL), so the log has it — loaded if nothing's been said there since a restart
def spoke_elsewhere(channel, text, sent):
    if not has_log(channel.id):
        return
    log = log_for(channel)
    log.add("rocky", text=text, calls=[], id=sent.id, at=sent.created_at, elsewhere=True)
    log.ids[str(sent.id)] = "you"
    changed(log)

# Seed a new log from Discord history (newest first), or insert messages missed while offline right after what was
# loaded from disk (synced_at) so live post-restart messages keep their order and the disk prefix stays untouched.
def sync_messages(log, scanned):
    seen = [e["at"] for e in log.events if e["type"] == "message"]
    cutoff = log.synced_at if log.seeded and log.synced_at is not None else max(seen) if log.seeded and seen else None
    found, replies, apart = [], {}, set()
    for m in reversed(scanned):
        if j.no_context(m) or (m.reference and m.reference.message_id in apart):
            apart.add(m.id)
            continue
        if m.author.id == j.bot.user.id:
            if m.reference and m.content and m.content not in j.NO_MONEY:
                replies[m.reference.message_id] = m
            continue
        if str(m.id) in log.ids:
            continue
        if log.seeded and cutoff and m.created_at <= cutoff:
            continue
        if not log.seeded and seen and m.created_at >= min(seen):
            continue
        to_bot = j.should_respond(m)
        if text := j.message_text(m) or ("hello" if to_bot else ""):
            found.append((m, text, to_bot))
    if found:
        seed = Log(log.channel, log.space, log.channel_id, next_n=log.next_n)
        for m, text, to_bot in found:
            e = seed.message(m.author.display_name, text, m.created_at, to_bot=to_bot, uid=m.author.id,
                             discord_id=m.id, users=j.mentioned_users(m), roles=[r.name for r in m.role_mentions])
            if r := replies.get(m.id):
                rusers = j.mentioned_users(r)
                seed.add("rocky", text=j.message_text(r), calls=[], id=r.id, at=r.created_at,
                         **({"users": rusers} if rusers else {}))
                seed.ids[str(r.id)] = "you"
            elif to_bot and (rx := next((r for r in m.reactions if r.me), None)):
                call = f"seed_{e['n']}"
                seed.add("rocky", text="", calls=[{"id": call, "name": "react",
                                                   "arguments": json.dumps({"emoji": j.emoji_text(rx.emoji), "message": e["n"]},
                                                                         ensure_ascii=False)}],
                         at=m.created_at)
                seed.add("result", id=call, content="Reacted.", at=m.created_at)
        log.next_n = seed.next_n
        log.ids |= seed.ids
        if log.seeded:
            pos = next((i for i, e in enumerate(log.events) if cutoff and e.get("at") and e["at"] > cutoff), len(log.events))
            log.events[pos:pos] = seed.events
        else:
            log.events[:0] = seed.events
    log.seeded = True
    log.synced_at = None
    changed(log)

# The person being answered, tagged at the start of Rocky's message: it's a reply to them already
def unaddressed(text, author):
    return re.sub(rf"^@{re.escape(author)}(?![\w])[\s,:.!-]*", "", text, flags=re.I).strip() or text

