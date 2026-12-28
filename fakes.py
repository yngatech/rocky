"""What the offline tests share: rocky_bot imported without real keys, and fakes for Discord, the Messages API, Rocky's
answers and Rocky's state. Not a test module itself: unittest only collects test_*.py.
"""

import asyncio
import contextlib
import itertools
import json
import os
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, Mock, patch

os.environ.setdefault("DISCORD_TOKEN_JEV", "test")
os.environ.setdefault("ANTHROPIC_API_KEY", "test")

import anthropic  # noqa: E402
import discord  # noqa: E402
import httpx2  # noqa: E402
import rocky_bot as j  # noqa: E402
import rocky_book  # noqa: E402
import rocky_harness as rh  # noqa: E402


def patch_all(case, patches):
    # [(obj, attr, value), ...], each undone when the test ends
    for obj, attr, value in patches:
        p = patch.object(obj, attr, value)
        p.start()
        case.addCleanup(p.stop)


def traced(case):
    # A fresh trace for the test, as each reply and status gets
    t = {"cost": 0.0, "requests": 0}
    case.addCleanup(j.trace.reset, j.trace.set(t))
    return t


def isolate_rocky(case, here):
    # Rocky's logs and memories, empty and kept in `here`; no book; and none of the checkout's own commits
    patch_all(case, [(rh, "LOG_DIR", Path(here) / "rocky_logs"), (rh, "MEMORY_PATH", Path(here) / "rocky_memories.json"),
                     (rh, "logs", {}), (rh, "log_saves", {}), (rh, "memories", {}), (rh, "memories_loaded", True),
                     (rh, "memories_save", None), (rh, "head", lambda: None),
                     (rh, "saved_memoryless", {}), (rh, "warm_loaded", False),
                     (rocky_book, "INDEX_PATH", Path(here) / "rocky_book.json"), (rocky_book, "index", None)])


def answer(text="", calls=(), thinking=(), stop=None, refused=None, uncached=1000, cached=8000, written=0, output=20):
    # Rocky's response to a request, as the SDK gives it: its thinking as [(summary, signature)], what it says, the
    # tools it calls as [(name, arguments)], why it stopped (refused: a refusal's category), and its usage — of its
    # input how much was neither read from the cache nor written to it, read, and written (all for an hour)
    content = [{"type": "thinking", "thinking": summary, "signature": signature} for summary, signature in thinking]
    content += [{"type": "text", "text": text}] if text else []
    content += [{"type": "tool_use", "id": f"toolu_{i}", "name": name, "input": args} for i, (name, args) in enumerate(calls)]
    return anthropic.types.Message.model_validate({
        "id": "msg_synthetic", "type": "message", "role": "assistant", "model": j.LLM_MODEL, "content": content,
        "stop_reason": "refusal" if refused else stop or ("tool_use" if calls else "end_turn"),
        "stop_details": {"type": "refusal", "category": refused, "explanation": None} if refused else None,
        "usage": {"input_tokens": uncached, "cache_read_input_tokens": cached, "cache_creation_input_tokens": written,
                  "cache_creation": {"ephemeral_5m_input_tokens": 0, "ephemeral_1h_input_tokens": written},
                  "output_tokens": output}})


def api_error(status, type, message, code=None):
    # The SDK's error for a response the API refused, as its client makes it: the class for the status, or the code
    body = {"type": "error", "error": {"type": type, "message": message,
                                       **({"details": {"error_code": code}} if code else {})}}
    response = httpx2.Response(status, request=httpx2.Request("POST", "https://api.anthropic.com/v1/messages"))
    return j.client._make_status_error(f"Error code: {status}", body=body, response=response)


def session():
    # An aiohttp session, its own `async with`
    s = MagicMock()
    s.__aenter__.return_value = s
    return s


@contextlib.contextmanager
def claude(*replies):
    # The Messages API answering each request with the next reply, the last one again once they run out: an answer(),
    # an api_error() to raise, or a function of the request (messages.create's arguments) that gives one, or a
    # coroutine that does when it's done. Yields the fake create, whose calls are the requests, with set_credit on it.
    replies = list(replies)

    async def create(**request):
        r = replies.pop(0) if len(replies) > 1 else replies[0]
        if callable(r):
            r = r(request)
        if asyncio.iscoroutine(r):
            r = await r
        if isinstance(r, BaseException):
            raise r
        return r

    fake = AsyncMock(side_effect=create)
    with patch.object(j.client.messages, "create", fake), patch.object(j, "set_credit", AsyncMock()) as fake.set_credit:
        yield fake


class Message(SimpleNamespace):
    # discord.py's own formatting of mentions, on a message made here
    clean_content = property(discord.Message.clean_content.function)
    raw_mentions = property(discord.Message.raw_mentions.function)

    def is_system(self):
        return False


class Discord:
    """A server as discord.py hands it to the bot: its channels by name, people's messages in them (say), what the bot
    posts and reacts with there, and the actions' private answers (interaction). Undone when the test ends."""

    def __init__(self, case, *channels):
        self.me = SimpleNamespace(id=100000000000000001, bot=True, display_name="Rocky")
        self.role = SimpleNamespace(id=200000000000000001, mention="<@&200000000000000001>", name="Rocky")
        self.users = {self.me.id: self.me}
        self.threads = {}
        self.guild = SimpleNamespace(id=400, me=self.me, self_role=self.role, emojis=[], threads=[],
                                     get_thread=self.threads.get, get_member=lambda _: None,
                                     get_role=lambda _: None, _resolve_channel=lambda _: None)
        self.ids = itertools.count(1000)
        self.messages = {}        # id: message, everything said
        self.reactions = []       # (message id, emoji), the bot's
        self.channels = {name: self.channel(300 + i, name) for i, name in enumerate(channels)}
        self.guild.text_channels = list(self.channels.values())
        self.by_id = {c.id: c for c in self.channels.values()}
        patch_all(case, [(j.bot._connection, "user", self.me), (j.bot._connection, "_guilds", {400: self.guild}),
                         (j.bot, "get_channel", self.by_id.get), (j.bot, "get_partial_messageable", self.by_id.get),
                         (j, "synced_channels", {}), (j, "recent_public", defaultdict(list)),
                         (j, "reactor_names", {}), (j, "taken", {}), (j, "heard", False)])

    def _wire_channel(self, c):
        async def send(content, **kwargs):
            m = self.post(c, content, self.me)
            m.allowed_mentions = kwargs.get("allowed_mentions")
            return m

        async def history(limit=None, before=None, after=None, oldest_first=False, **kwargs):
            ms = [m for m in self.messages.values() if m.channel is c
                  and (before is None or m.id < before.id)
                  and (after is None or m.created_at > after)]
            ms.sort(key=lambda m: m.id, reverse=not oldest_first)
            for m in ms[:limit]:
                yield m

        async def react(target, emoji):
            self.reactions.append((target, emoji))

        c.send, c.history = send, history
        c.messages = lambda: [m for m in self.messages.values() if m.channel is c]
        c.fetch_message = AsyncMock(side_effect=lambda i: self.messages[i])
        c.permissions_for = lambda _: SimpleNamespace(read_messages=True, read_message_history=True)
        c.get_partial_message = lambda i: SimpleNamespace(add_reaction=lambda emoji: react(i, emoji))
        return c

    def channel(self, id, name):
        return self._wire_channel(SimpleNamespace(id=id, name=name, guild=self.guild, typing=contextlib.nullcontext))

    def post(self, channel, content, author, to=None, *, created_at=None, mentions=None, role_mentions=(),
             embeds=(), attachments=(), stickers=(), reactions=(), dm=False):
        self.users[author.id] = author
        m = Message(id=next(self.ids), content=content, author=author, guild=None if dm else self.guild, channel=channel,
                    mentions=[], role_mentions=list(role_mentions), embeds=list(embeds), attachments=list(attachments),
                    stickers=list(stickers), reactions=list(reactions), created_at=created_at or datetime.now(timezone.utc),
                    reference=to and SimpleNamespace(message_id=to.id, resolved=to))
        m.mentions = list(mentions) if mentions is not None else [self.users[u] for u in m.raw_mentions if u in self.users]

        async def reply(text, **kwargs):
            r = self.post(channel, text, self.me, to=m, dm=dm)
            r.allowed_mentions = kwargs.get("allowed_mentions")
            r.mention_author = kwargs.get("mention_author")
            return r

        async def create_thread(name, **kwargs):
            t = Mock(spec=discord.Thread, id=m.id, guild=self.guild, typing=contextlib.nullcontext)
            t.name, t.parent = name, channel
            self._wire_channel(t)
            self.threads[m.id] = self.by_id[m.id] = t
            self.guild.threads.append(t)
            return t

        m.reply = reply
        m.create_thread = AsyncMock(side_effect=create_thread)
        self.messages[m.id] = m
        return m

    def say(self, channel, name, text, *, ping=True, to=None, dm=False, bot=False, role=False, created_at=None):
        ch = self.channels[channel] if isinstance(channel, str) else channel
        author = SimpleNamespace(id=500 + sum(map(ord, name)), bot=bot, display_name=name)
        prefix = f"<@{self.me.id}> " if ping and not bot else ""
        return self.post(ch, prefix + text, author, to=to, dm=dm, created_at=created_at,
                         role_mentions=[self.role] if role else ())

    def answer(self, m):
        # what the bot posted in m's channel after m, before anyone spoke there again
        later = [x for x in self.messages.values() if x.channel is m.channel and x.id > m.id]
        return list(itertools.takewhile(lambda x: x.author is self.me, later))

    def interaction(self, target, answers):
        # Someone using an action on target; what only they see goes in answers, as (text, embed as a dict, attached
        # files by name). Private from the start, with no pings.
        async def defer(ephemeral=False, **kwargs):
            assert ephemeral

        async def send(content=None, embed=None, files=None, ephemeral=False, allowed_mentions=None, **kwargs):
            assert ephemeral and allowed_mentions.to_dict()["parse"] == []
            answers.append((content or None, embed.to_dict() if embed else None,
                            {f.filename: f.fp.read() for f in files or ()}))

        return SimpleNamespace(channel_id=target.channel.id, guild=self.guild,
                               response=SimpleNamespace(defer=defer), followup=SimpleNamespace(send=send))
