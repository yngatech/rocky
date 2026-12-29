"""Offline behavioral checks for mention routing, embeds, catch-up, edits, pings, !nocontext threads, and keep-warm.

    uv run --with-requirements requirements.txt python -m unittest test_mentions
"""

import asyncio
import copy
import json
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

import discord
from fakes import Discord, answer, claude, isolate_rocky, patch_all, traced
import rocky_bot as j
import rocky_harness as rh


class _BotCase(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.dir = Path(d.name)
        self.discord = Discord(self, "bot-spam", "garden", "kitchen")
        self.channel = self.discord.channels["bot-spam"]
        self.trace = traced(self)
        isolate_rocky(self, d.name)
        patch_all(self, [(j, "DM_USERS", {500 + sum(map(ord, "pip"))}), (j, "has_credit", True),
                         (j, "LOG_DIR", self.dir / "logs"), (j, "gen_lock", asyncio.Lock())])


class RoutingAndFormattingTests(_BotCase):
    async def test_mentions_and_plain_names_routing(self):
        # Mentions stay in place and Discord formatting handles channels, deleted mentions, @everyone, and DMs
        self.discord.guild._resolve_channel = lambda i: SimpleNamespace(name="general") if i == 300000000000000001 else None
        friend = SimpleNamespace(id=100000000000000002, display_name="Friend")
        role = SimpleNamespace(id=200000000000000002, name="Readers")
        self.discord.users[friend.id] = friend
        m = self.discord.say("bot-spam", "pip", f"think <@{self.discord.me.id}>'s <@!{friend.id}> <@&{role.id}> <#300000000000000001>",
                             ping=False)
        m.role_mentions = [role]
        self.assertEqual(j.message_text(m), "think @Rocky's @Friend @Readers #general")
        m.content = "<@100000000000000099> <@&200000000000000099> <#300000000000000099> @everyone @here"
        self.assertEqual(j.message_text(m), "@deleted-user @deleted-role #deleted-channel @\u200beveryone @\u200bhere")

        # Routing: mentions, role, allowed DM, plain/stretched names wake; unpinged replies, substrings, bots, other DMs don't
        bot_msg = self.discord.post(self.channel, "Hi.", self.discord.me)
        self.discord.guild.me = SimpleNamespace(display_name="Garden.Bot")
        for text, kw, want in [
            ("hello", {"ping": False, "to": bot_msg}, False),
            ("hello", {"ping": True}, True),
            ("hello", {"ping": False, "role": True}, True),
            ("hello", {"ping": False, "dm": True}, True),
            ("ROCKYYYYY!", {"ping": False}, True),
            ("thanks rockkk", {"ping": False}, True),
            ("hello Garden.Bot!", {"ping": False}, True),
            ("hello GardenXBot!", {"ping": False}, False),
            ("rocket rocking rockstar rockyard", {"ping": False}, False),
            ("hello rocky", {"ping": True, "bot": True}, False),
            ("hello rocky", {"ping": False, "dm": True, "name": "stranger"}, False),
        ]:
            name = kw.pop("name", "pip")
            with self.subTest(text=text, kw=kw):
                msg = self.discord.say("bot-spam", name, text, **kw)
                self.assertEqual(j.should_respond(msg), want)

        # Own posts never set heard
        j.heard = False
        with patch.object(j, "respond", AsyncMock()) as respond:
            await j.on_message(self.discord.post(self.channel, "I feel ok", self.discord.me))
            await j.on_message(self.discord.say("bot-spam", "app", "hello", ping=True, bot=True))
        respond.assert_not_awaited()
        self.assertFalse(j.heard)

    def test_embeds_links_attachments_stickers_and_action_lines(self):
        m = self.discord.say("bot-spam", "app", "", ping=False, bot=True)
        embed = discord.Embed(description="Build finished\nAll checks passed")
        embed.set_author(name="Build App")
        embed.add_field(name="Result", value=" ".join(f"word{i}" for i in range(30)))
        m.embeds = [embed]
        self.assertEqual(j.message_text(m), "[embed: Build App Build finished All checks passed Result: "
                         + " ".join(f"word{i}" for i in range(12)) + " ...]")

        m2 = self.discord.say("bot-spam", "pip", "https://tenor.com/view/happy-dance-gif https://example.com/post", ping=False)
        gif = discord.Embed(url="https://tenor.com/view/happy-dance-gif", type="gifv", title="Happy dance")
        tweet = discord.Embed(url="https://example.com/post", description="**Good news**\nOther text")
        tweet.set_author(name="Synthetic User (@synthetic)")
        m2.embeds = [gif, tweet, discord.Embed(title="Extra", description="Card")]
        m2.attachments = [SimpleNamespace(content_type="image/png")]
        m2.stickers = [SimpleNamespace(name="Wave")]
        self.assertEqual(j.message_text(m2),
                         "[gif: Happy dance] [link: Synthetic User: Good news] [embed: Extra Card] [photo] [sticker: Wave]")

        own = self.discord.post(self.channel, "Stout.\n-# 🍺 ordered Eridani Stout\n-# 🧠 remembered: pip likes stout",
                                self.discord.me)
        self.assertEqual(j.message_text(own), "Stout.")
        self.assertIn("-# 🍺 ordered a lager", j.message_text(self.discord.say("bot-spam", "pip", "-# 🍺 ordered a lager", ping=False)))

    async def test_catch_up_and_waking_presence_and_app_commands(self):
        menus = {c.name: c.type for c in j.bot.tree.get_commands(type=discord.AppCommandType.message)}
        self.assertEqual(menus, {"Context": discord.AppCommandType.message, "Stats": discord.AppCommandType.message,
                                 "Diagnostics": discord.AppCommandType.message})
        err = discord.HTTPException(Mock(status=503, reason="Unavailable"), "unavailable")
        with patch.object(j.bot.tree, "sync", AsyncMock(side_effect=err)), self.assertLogs(j.log, "WARNING"):
            await j.bot.setup_hook()

        # Catch-up skips bots & unpinged replies, answers plain names, and skips a message already being answered
        target = self.discord.post(self.channel, "Prev.", self.discord.me)
        self.discord.say("bot-spam", "pip", "unpinged", ping=False, to=target)
        self.discord.say("bot-spam", "app", "bot ping", ping=True, bot=True)
        missed = self.discord.say("bot-spam", "pip", "hello Rocky", ping=False)
        with patch.object(j, "DM_USERS", set()), patch.object(j, "respond", AsyncMock()) as respond:
            await j.catch_up()
        respond.assert_awaited_once_with(missed, caught_up=True)

        started, finish = asyncio.Event(), asyncio.Event()
        async def answering(m, **extra):
            started.set()
            await finish.wait()
        with patch.object(j, "DM_USERS", set()), patch.object(j, "respond_traced", side_effect=answering) as traced_fn:
            live = asyncio.create_task(j.on_message(missed))
            await started.wait()
            await asyncio.wait_for(j.catch_up(), 1)
            finish.set()
            await live
            await j.respond(missed, caught_up=True)
        traced_fn.assert_awaited_once_with(missed)

        # Idle while waking/catching up, then online with status
        presence, seen_while = AsyncMock(), []
        async def fake_catch_up():
            await j.set_credit(True)
            seen_while.extend(presence.call_args_list)
        patch_all(self, [(j.bot, "change_presence", presence), (j.bot, "is_ready", lambda: True)])
        with patch.object(j, "has_credit", None), patch.object(j, "has_money", AsyncMock(return_value=True)), \
                patch.object(j, "catch_up", fake_catch_up), patch.object(j, "STATUS_EVERY", 0), \
                patch.object(j, "status", discord.CustomActivity("I feel tea")), patch.object(j, "waking", True):
            await j.on_ready()
            self.assertEqual([c.kwargs["status"] for c in seen_while], [discord.Status.idle])
            self.assertEqual(presence.call_args.kwargs, {"status": discord.Status.online, "activity": j.status})
            self.assertFalse(j.waking)


class ChannelLogAndEventsTests(_BotCase):
    async def test_channel_log_starts_on_first_wake_and_fills_back_from_discord(self):
        start = datetime.now(timezone.utc) - timedelta(days=2)
        for i in range(40):
            self.discord.say("bot-spam", "kettle", f"old {i:02}", ping=False, created_at=start + timedelta(minutes=i))
            if i == 20:
                self.discord.say("bot-spam", "pip", "!nocontext a secret", created_at=start + timedelta(minutes=i, seconds=1))
            if i == 25:
                q = self.discord.say("bot-spam", "kettle", "old question", created_at=start + timedelta(minutes=i, seconds=1))
                self.discord.post(self.channel, "Old answer.", self.discord.me, to=q, created_at=start + timedelta(minutes=i, seconds=2))
        self.assertEqual((rh.logs, list(Path(rh.LOG_DIR).glob("*"))), ({}, []))
        target = 20 * (len("old 00") + rh.EVENT_CHARS)
        with patch.object(rh, "LOG_TOKENS", target / rh.CHARS_PER_TOKEN / rh.FILL), claude(answer("Hi.")):
            await j.on_message(self.discord.say("bot-spam", "pip", "what did I miss"))
        texts = [e.get("text") for e in rh.logs[self.channel.id].events]
        first = int(texts[0].split()[1])
        self.assertTrue(10 < first < 25, texts[0])
        self.assertEqual([t for t in texts if t and t.startswith("old ")], [f"old {i:02}" for i in range(first, 40)])
        self.assertNotIn("!nocontext a secret", texts)
        self.assertEqual(texts[texts.index("@Rocky old question") + 1], "Old answer.")
        self.assertEqual(texts[-2:], ["@Rocky what did I miss", "Hi."])

    async def test_restart_events_status_elsewhere_and_app_embeds(self):
        said = self.discord.say("bot-spam", "pip", "my password is hunter2", ping=False)
        app = self.discord.say("bot-spam", "Milestone App", "", ping=False, bot=True)
        app.embeds = [discord.Embed(title="Milestone", description="passed **1,000**.")]
        with claude(answer("Hunter. Is name.")):
            await j.on_message(self.discord.say("bot-spam", "pip", "what's a good password"))
        reply = self.discord.messages[max(self.discord.messages)]
        rh.flush()
        rh.logs.clear()
        j.synced_channels.clear()

        # After restart, offline messages are still caught up even if live chatter and a status arrive before sync
        t0 = datetime.now(timezone.utc)
        offline = self.discord.say("bot-spam", "kettle", "sent while offline", ping=False,
                                   created_at=t0 + timedelta(seconds=5))
        live_chatter = self.discord.say("bot-spam", "kettle", "live after restart", ping=False,
                                        created_at=t0 + timedelta(seconds=10))
        await j.on_message(live_chatter)
        await j.on_raw_message_delete(SimpleNamespace(channel_id=self.channel.id, message_id=said.id))
        await j.on_raw_reaction_add(SimpleNamespace(
            channel_id=self.channel.id, message_id=reply.id, guild_id=400, user_id=501, emoji="😂",
            member=Mock(spec=discord.Member, id=501, display_name="Moss", guild=self.discord.guild)))
        app.embeds = [discord.Embed(title="Milestone", description="passed **2,000**.")]
        await j.on_raw_message_edit(SimpleNamespace(message=app, cached_message=app))
        with patch.object(j, "STATUS_CHANNEL", self.channel.id):
            await j.post_status("I feel bad.")
        status_msg = self.discord.messages[max(self.discord.messages)]

        with claude(answer("Rocky worried.")) as api:
            await j.on_message(self.discord.say("bot-spam", "pip", "why?", to=status_msg,
                                                created_at=t0 + timedelta(seconds=20)))
        msgs = api.await_args.kwargs["messages"]
        # The status is there as Rocky's own, after a word on why he said it
        i = next(i for i, x in enumerate(msgs) if j.text_of(x["content"]) == "I feel bad.")
        self.assertEqual((msgs[i]["role"], msgs[i - 1]), ("assistant", rh.THOUGHT))
        prompt = "\n".join(j.text_of(x["content"]) for x in msgs)
        self.assertIn("sent while offline", prompt)
        self.assertLess(prompt.index("sent while offline"), prompt.index("live after restart"))
        self.assertIn('<deleted id="1"/>', prompt)
        self.assertIn('<reaction from="Moss" emoji="😂" on="your message: Hunter. Is name."/>', prompt)
        self.assertIn("[embed: Milestone passed 2,000.]", prompt)
        self.assertIn('reply_to="your message: I feel bad."', j.text_of(msgs[-1]["content"]))

    async def test_an_edit_that_names_it_wakes_it_once_while_recent(self):
        rh.log_for(self.channel)
        def edit(m, content):
            m.content = content
            return SimpleNamespace(message=m, cached_message=None)

        asked = self.discord.say("bot-spam", "pip", "can you look in the back?", ping=False)
        await j.on_message(asked)
        with claude(answer("Back is empty.")) as api:
            await j.on_raw_message_edit(edit(asked, "can you look in the back rocky?"))
            sent = j.text_of(api.await_args.kwargs["messages"][-1]["content"])
            self.assertIn('<edit id="1" to="you" woke_you="yes">can you look in the back rocky?</edit>', sent)

            # Already woken, reacted to, old, or unseen edits don't wake — even after a restart
            named = self.discord.say("bot-spam", "pip", "rocky is the kettle on", ping=False)
            await j.on_message(named)
            news = self.discord.say("bot-spam", "kettle", "the kettle broke", ping=False)
            await j.on_message(news)
        with claude(answer(calls=[("react", {"emoji": "😢", "message": rh.logs[self.channel.id].ids[str(news.id)]})]), answer()):
            await j.on_message(self.discord.say("bot-spam", "pip", "rocky did you hear", ping=False))
        milk = self.discord.say("bot-spam", "pip", "where's the milk", ping=False)
        await j.on_message(milk)
        old = self.discord.say("bot-spam", "pip", "anyone want tea", ping=False)
        await j.on_message(old)
        missed = self.discord.say("bot-spam", "pip", "what's for tea", ping=False)
        rh.flush()
        rh.logs.clear()
        j.taken.clear()

        with claude(answer("In fridge.")) as api:
            for m, text in ((named, "rocky is the kettel on"), (asked, "can you look in the back, rocky?"),
                            (news, "rocky the kettle broke"), (missed, "rocky what's for tea")):
                await j.on_raw_message_edit(edit(m, text))
            with patch.object(rh, "clock", lambda: old.created_at + timedelta(minutes=j.EDIT_WAKES, seconds=1)):
                await j.on_raw_message_edit(edit(old, "rocky want tea?"))
            self.assertEqual(api.await_count, 0)
            await j.on_raw_message_edit(edit(milk, "rocky where's the milk"))
            self.assertEqual(api.await_count, 1)


class OverheardTests(_BotCase):
    def setUp(self):
        super().setUp()
        patch_all(self, [(j, "WAKE_CHANNELS", {self.channel.id}), (j, "CHATTER_WAIT", 0.01), (j, "last_said", {})])

    def said(self):
        return [m.content for m in self.channel.messages() if m.author is self.discord.me]

    async def test_chatter_wakes_it_there_and_a_burst_is_one_turn(self):
        with claude(answer("Is rock.")) as api:
            await j.on_message(self.discord.say("bot-spam", "pip", "favourite snack?"))
            await j.on_message(self.discord.say("garden", "pip", "hello"))
            api.reset_mock()
            await j.on_message(self.discord.say("garden", "pip", "what about crisps", ping=False))
            await j.on_message(self.discord.say("bot-spam", "app", "build passed", ping=False, bot=True))
            pin = self.discord.say("bot-spam", "pip", "", ping=False)
            pin.is_system = lambda: True
            await j.on_message(pin)
            api.assert_not_awaited()
            # The other channel's request is as it was: nothing about overhearing
            self.assertNotIn("stay_quiet", str(rh.render(rh.logs[self.discord.channels["garden"].id], "Rocky")))

            burst = [self.discord.say("bot-spam", "pip", text, ping=False) for text in ("what about crisps", "salted ones")]
            await asyncio.gather(*map(j.on_message, burst))
            self.assertEqual(api.await_count, 1)
            request = api.await_args.kwargs
            self.assertIn("stay_quiet", [t["name"] for t in request["tools"]])
            sent = j.text_of(request["messages"][-1]["content"])
            self.assertRegex(sent, r'at="[0-9:]+">what about crisps<')
            self.assertRegex(sent, r'at="[0-9:]+" woke_you="yes">salted ones<')
            self.assertEqual([m.content for m in self.discord.answer(burst[-1])], ["Is rock."])

            # One to it doesn't wait, and has the chatter before it in view; a deleted one has no turn
            api.reset_mock()
            chatter = self.discord.say("bot-spam", "pip", "or nuts", ping=False)
            await asyncio.gather(j.on_message(chatter), j.on_message(self.discord.say("bot-spam", "fern", "you like tea?")))
            self.assertEqual(api.await_count, 1)
            self.assertIn("or nuts", j.text_of(api.await_args.kwargs["messages"][-1]["content"]))
            typo = self.discord.say("bot-spam", "pip", "or nust", ping=False)
            await asyncio.gather(j.on_message(typo), j.on_raw_message_delete(
                SimpleNamespace(channel_id=self.channel.id, message_id=typo.id)))
            self.assertEqual(api.await_count, 1)

    async def test_it_can_stay_quiet_and_isnt_asked_again_unless_an_edit_names_it(self):
        rh.log_for(self.channel).seeded = True
        for quiet in (answer("Say nothing.", calls=[("stay_quiet", {})]), answer()):  # said with the tool, or by saying nothing
            with self.subTest(quiet=quiet.stop_reason):
                aside = self.discord.say("bot-spam", "pip", "fern where are my keys", ping=False)
                with claude(quiet) as api:
                    await j.on_message(aside)
                    self.assertEqual((api.await_count, self.said()), (1, []))
                    # After a restart it's not taken for one it missed
                    rh.flush()
                    rh.logs.clear()
                    j.taken.clear()
                    j.synced_channels.clear()
                    with patch.object(j, "DM_USERS", set()):
                        await j.catch_up()
                    self.assertEqual((api.await_count, self.said()), (1, []))
        with claude(answer("Under couch.")) as api:
            aside.content = "rocky where are my keys"
            await j.on_raw_message_edit(SimpleNamespace(message=aside, cached_message=None))
            self.assertEqual(self.said(), ["Under couch."])
            # Its quiet turns are in the conversation, each after what it passed on
            self.assertEqual([b["name"] for m in api.await_args.kwargs["messages"] if m["role"] == "assistant"
                              for b in m["content"]], ["stay_quiet"] * 2)

        # Never to someone talking to it: it's told to speak
        with claude(answer(calls=[("stay_quiet", {})]), answer("Yes, still here.")) as api:
            await j.on_message(self.discord.say("bot-spam", "pip", "rocky you there", ping=False))
            self.assertEqual((api.await_count, self.said()[-1]), (2, "Yes, still here."))

    async def test_chatter_missed_offline_wakes_it_but_one_to_it_comes_first(self):
        asked = self.discord.say("bot-spam", "pip", "rocky soup?", ping=False)
        chatter = self.discord.say("bot-spam", "fern", "I love soup", ping=False)
        with patch.object(j, "DM_USERS", set()), patch.object(j, "respond", AsyncMock()) as respond:
            await j.catch_up()
            respond.assert_awaited_once_with(asked, caught_up=True)
            del self.discord.messages[asked.id]
            await j.catch_up()
            respond.assert_awaited_with(chatter, caught_up=True)

    async def test_nothing_is_posted_under_chatter_when_it_cant_answer(self):
        with claude(RuntimeError("broken")), self.assertLogs(j.log, "ERROR"):
            await j.on_message(self.discord.say("bot-spam", "pip", "nice weather", ping=False))
        with patch.object(j, "has_credit", False), claude(answer("Hello.")) as api:
            await j.on_message(self.discord.say("bot-spam", "pip", "nice weather again", ping=False))
            await j.respond(self.discord.say("bot-spam", "pip", "and again", ping=False), caught_up=True)
            api.assert_not_awaited()
            self.assertEqual(self.said(), [])
            await j.on_message(self.discord.say("bot-spam", "pip", "rocky?", ping=False))
            self.assertEqual(len(self.said()), 1)


class OutgoingMentionTests(_BotCase):
    async def test_mentions_and_reactor_pings_work_and_survive_restart(self):
        targets = j.mention_targets(
            [{"type": "message", "uid": uid, "author": name}
             for name, uid in [("Moss", 501), ("Pip Meadow", 502), ("Shared", 503), ("shared", 504)]], "Rocky")
        for text, expected, ids in [
                ("Moss @moss, @Pip Meadow!", "Moss <@501>, <@502>!", [501, 502]),
                ("@Moss Fernando", None, []), ("@Moss knows", None, []), ("@Shared!", None, []),
                ("https://example.com/@Moss `@Moss` @Moss!", "https://example.com/@Moss `@Moss` <@501>!", [501]),
                ("@Unknown <@501> <@&600> @everyone @here @Rocky", None, [])]:
            content, allowed = j.resolve_mentions(text, targets)
            self.assertEqual((content, allowed.to_dict()), (expected or text, {"parse": [], "users": ids}))

        # Mentioned users and live reactors can be pinged; allowlist is enforced and mention_author stays off
        moss = SimpleNamespace(id=100000000000000002, display_name="Moss")
        fern = SimpleNamespace(id=100000000000000003, display_name="Fern")
        self.discord.users[moss.id] = moss
        self.discord.guild.fetch_member = AsyncMock(return_value=fern)
        root = self.discord.say("bot-spam", "pip", f"ask <@{moss.id}>")
        with claude(answer("@moss!")):
            await j.on_message(root)
        reply = self.discord.answer(root)[0]
        self.assertEqual(reply.content, f"<@{moss.id}>!")
        self.assertEqual(reply.allowed_mentions.to_dict(), {"parse": [], "users": [moss.id]})
        self.assertFalse(reply.mention_author)

        # Reaction adds ping eligibility; removing the reaction or failing name lookup ("someone") does not
        rx = SimpleNamespace(channel_id=self.channel.id, message_id=reply.id, guild_id=400,
                             user_id=fern.id, emoji="😂", member=None)
        await j.on_raw_reaction_add(rx)
        with patch.object(j, "reactor_name", AsyncMock(return_value=None)):
            await j.on_raw_reaction_add(SimpleNamespace(channel_id=self.channel.id, message_id=reply.id, guild_id=400,
                                                        user_id=100000000000000004, emoji="👍", member=None))
        with claude(answer("@Fern! @someone!")):
            q1 = self.discord.say("bot-spam", "pip", "who laughed?")
            await j.on_message(q1)
        self.assertEqual(self.discord.answer(q1)[0].content, f"<@{fern.id}>! @someone!")

        await j.on_raw_reaction_remove(rx)
        # New speaker arriving during generation must NOT be pingable in the in-flight turn
        async def during_turn(req):
            await j.on_message(self.discord.say("bot-spam", "Bramble", "hi there", ping=False))
            return answer("@Fern! @Bramble!")
        with claude(during_turn):
            q_mid = self.discord.say("bot-spam", "pip", "anyone else?")
            await j.on_message(q_mid)
        mid_reply = self.channel.messages()[-1]
        self.assertEqual((mid_reply.reference.message_id, mid_reply.content), (q_mid.id, "@Fern! @Bramble!"))
        self.assertEqual(mid_reply.allowed_mentions.to_dict(), {"parse": [], "users": []})

        # Mentions survive restart from the saved log on disk AND when rebuilt from Discord history
        rh.flush()
        rh.logs.clear()
        j.synced_channels.clear()
        with claude(answer("@Moss!")):
            q_disk = self.discord.say("bot-spam", "pip", "from disk", to=reply)
            await j.on_message(q_disk)
        self.assertEqual(self.discord.answer(q_disk)[0].content, f"<@{moss.id}>!")

        # Deleted message's mentioned users are cleared on tidy()
        rh.deleted(self.channel.id, root.id)
        rh.tidy(rh.logs[self.channel.id])
        self.assertNotIn("users", rh.logs[self.channel.id].events[0])

        rh.logs.clear()
        (rh.LOG_DIR / f"{self.channel.id}.json").unlink(missing_ok=True)
        j.synced_channels.clear()
        with claude(answer("@Moss!")):
            q2 = self.discord.say("bot-spam", "pip", "again", to=reply)
            await j.on_message(q2)
        self.assertEqual(self.discord.answer(q2)[0].content, f"<@{moss.id}>!")


class HistoryTests(_BotCase):
    async def rollover(self):
        with claude(answer("You won the cup.")):
            first = self.discord.say("bot-spam", "pip", "I scored twice.")
            await j.on_message(first)
        with claude(answer("Good.")):
            for name in ("pip", "fern", "fern", "fern"):
                await j.on_message(self.discord.say("bot-spam", name, "Ready?"))
        with patch.object(rh, "LOG_TOKENS", 100), claude(answer("Yes.")):
            await j.on_message(self.discord.say("bot-spam", "fern", "Hungry?"))
        rh.flush()
        rh.logs.clear()
        rh.warm_loaded = False
        return first

    async def test_background_episodes_survive_restart_only_for_verified_speaker(self):
        first = await self.rollover()
        draft = answer('{"items":[{"sources":[1],"text":"won a cup"},{"sources":[2],"text":"ready"}]}')
        checked = answer('{"items":[{"index":1,"text":"The speaker won a golden cup."},'
                         '{"index":2,"text":"The speaker asked to play."}]}')
        with claude(draft, checked) as api:
            await j.build_episodes()
            self.assertEqual([c.kwargs["model"] for c in api.call_args_list], ["claude-haiku-5-5", j.LLM_MODEL])
        self.assertEqual(len(rh.logs[self.channel.id].episodes), 2)
        log = rh.logs[self.channel.id]
        self.assertIn(str(first.author.id), log.verified)
        self.assertNotIn("golden cup", json.dumps(rh.warm_request(log)))
        with claude(answer("No.")) as api:
            await j.on_message(self.discord.say("bot-spam", "fern", "A game?"))
            self.assertNotIn("golden cup", json.dumps(api.call_args.kwargs))
        mixed = copy.deepcopy(log)
        one = mixed.message("pip", "Who won?", rh.clock(), uid=first.author.id, to_bot=True)
        mixed.message("fern", "Me?", rh.clock(), uid=12345, to_bot=True)
        with claude(answer("No.")) as api:
            await rh.take_turn(mixed, one)
            self.assertNotIn("golden cup", json.dumps(api.call_args.kwargs))
        renamed = self.discord.say("bot-spam", "pip", "A game?")
        renamed.author.display_name = "Sprout"
        with claude(answer(calls=[("bar", {})]), answer("Ready.")) as api:
            await j.on_message(renamed)
            for call in api.call_args_list:
                block = next(m["content"] for m in call.kwargs["messages"]
                             if "golden cup" in json.dumps(m["content"]))
                self.assertIn("cache_control", block[0])
                self.assertIn("golden cup", block[-1]["text"])
                self.assertNotIn("cache_control", block[-1])
        self.assertNotIn("golden cup", json.dumps(log.events, default=str))
        for path in j.LOG_DIR.glob("*.jsonl"):
            self.assertNotIn("golden cup", path.read_text())
        rh.flush()
        rh.logs.clear()
        rh.warm_loaded = False
        first.content = "I didn't score."  # both sources changed offline, removing one must not skip the other
        self.channel.messages()[2].content = "New question."
        with claude(answer('{"items":[]}')):
            await j.build_episodes()  # another speaker in the queue
            await j.build_episodes()
        self.assertFalse(rh.logs[self.channel.id].episodes)

    async def test_offline_changes_excluded_before_drafting_and_invalid_output_ignored(self):
        first = await self.rollover()
        first.content = "different"
        with claude(answer("bad json")) as api:
            await j.build_episodes()
        self.assertNotIn("scored twice", api.call_args.kwargs["messages"][0]["content"])
        log = rh.logs[self.channel.id]
        self.assertNotIn(str(first.author.id), log.pending)
        self.assertFalse(log.episodes)
        self.assertTrue(log.pending)

    async def test_deleted_or_forgotten_sources_never_return_as_episodes(self):
        await self.rollover()
        draft = answer('{"items":[{"sources":[1],"text":"won a cup"}]}')
        checked = answer('{"items":[{"index":1,"text":"The speaker won a golden cup."}]}')
        with claude(draft, checked):
            await j.build_episodes()
        log = rh.logs[self.channel.id]
        with claude(answer(calls=[("forget", {"number": -1})]), answer("OK.")) as api:
            await j.on_message(self.discord.say("bot-spam", "pip", "Forget the cup."))
            self.assertIn("golden cup", json.dumps(api.call_args_list[0].kwargs))
            self.assertNotIn("golden cup", json.dumps(api.call_args.kwargs))
        self.assertFalse(log.episodes)
        async def deleted_during_review(request):
            key = next(iter(log.pending.values()))[0][0]
            await j.on_raw_message_delete(SimpleNamespace(channel_id=self.channel.id, message_id=int(key)))
            return checked
        with claude(draft, deleted_during_review) as api:
            await j.build_episodes()
            self.assertEqual(api.await_count, 2)
        self.assertFalse(log.episodes)

    async def test_recall_after_rollover_checks_discord_and_keeps_excerpts_out_of_context(self):
        async def ask(words):
            m = self.discord.say("bot-spam", "pip", words)
            await j.on_message(m)
            return m

        with claude(answer("Nice jar.", [("note", {"text": "private guess"})])):
            jar = await ask("Comet lives in a blue jar.")
        with claude(answer("Good.")):
            for word in ("Basalt", "Quartz", "Granite", "Marble"):
                await ask(word)
        with patch.object(rh, "LOG_TOKENS", 100), claude(answer("Yes.")) as api:
            await ask("Hungry?")
        self.assertEqual(api.await_count, 1)
        rh.flush()
        rh.logs.clear()
        jar.content = "Comet lives in a cobalt jar."  # Edited while the bot was offline
        with claude(answer(calls=[("recall", {"what": "Comet jar"})]), answer("Dark blue.")) as api:
            m = await ask("What colour was it?")
        first, second = [c.kwargs for c in api.call_args_list]
        self.assertIn("recall", [tool["name"] for tool in first["tools"]])
        self.assertNotIn("Comet", json.dumps(first["messages"]))
        self.assertIn("cobalt", json.dumps(second["messages"]))
        self.assertNotIn("blue jar", json.dumps(second["messages"]))
        self.assertEqual(self.discord.answer(m)[0].content, "Dark blue.")
        trace = j.find_trace(self.channel.id, self.discord.answer(m)[0], lambda t: t.get("reply"))
        self.assertNotIn("cobalt", json.dumps(trace))
        with claude(answer("Not sure.")) as api:
            await j.on_message(self.discord.say("garden", "pip", "What colour?"))
            self.assertNotIn("recall", [tool["name"] for tool in api.call_args.kwargs["tools"]])
        rh.flush()
        rh.logs.clear()
        await j.on_raw_message_delete(SimpleNamespace(channel_id=self.channel.id, message_id=jar.id))
        rh.flush()
        saved = json.loads((rh.LOG_DIR / f"{self.channel.id}.json").read_text())
        self.assertNotIn("cobalt", json.dumps(saved))
        self.assertNotIn("private guess", json.dumps(saved["archive"]))

    async def test_missing_messages_never_use_local_text_and_private_thread_never_archives(self):
        with claude(answer("Hello.")):
            first = self.discord.say("bot-spam", "pip", "The bakery is called Sunflower")
            await j.on_message(first)
            await j.on_message(self.discord.say("bot-spam", "pip", "Fresh bread!"))
        with patch.object(rh, "LOG_TOKENS", 100), claude(answer("Hi.")):
            await j.on_message(self.discord.say("bot-spam", "pip", "Hi"))
            q = self.discord.say("bot-spam", "pip", "!nocontext bread")
            await j.on_message(q)
            thread = self.discord.threads[q.id]
            for _ in range(4):
                await j.on_message(self.discord.say(thread, "pip", "Secret recipe", ping=False))
        self.assertFalse(rh.logs[thread.id].archive)
        self.assertFalse(rh.logs[thread.id].pending)
        self.assertIn(str(first.id), rh.logs[self.channel.id].archive)
        self.channel.fetch_message.side_effect = discord.NotFound(Mock(status=404), "Gone")
        with claude(answer(calls=[("recall", {"what": "bakery"})]), answer("I forget.")) as api:
            await j.on_message(self.discord.say("bot-spam", "pip", "Which shop?"))
        self.assertNotIn("Sunflower", json.dumps(api.call_args.kwargs))
        self.assertIn("No earlier messages found.", json.dumps(api.call_args.kwargs))
        self.assertNotIn(str(first.id), rh.logs[self.channel.id].archive)


class KeepWarmTests(_BotCase):
    T = datetime(2026, 11, 2, 18, 0, tzinfo=timezone.utc)
    WARMED = answer(stop="max_tokens", uncached=4, cached=8996, output=0)
    WARM_COST = (4 * 2 + 8996 * .10) / 1e6

    def setUp(self):
        super().setUp()
        self.now, self.requests, self.held = self.T, [], None
        patch_all(self, [(rh, "clock", lambda: self.now)])

    def api(self, body):
        self.requests.append((self.now, copy.deepcopy(body)))
        if body["max_tokens"] == 0 and self.held:
            return self._hold(self.held)
        return self.WARMED if body["max_tokens"] == 0 else answer("Granite. Strong, strong, strong.")

    async def _hold(self, release):
        self.holding.set()
        await release.wait()
        return self.WARMED

    async def minutes(self, n):
        for _ in range(n):
            self.now += timedelta(minutes=1)
            await j.keep_warm.coro()

    def warm_ups(self):
        return [(when, body) for when, body in self.requests if body["max_tokens"] == 0]

    def same_request(self, warm, turn):
        turn = copy.deepcopy(turn)
        facts = turn["messages"][-1]["content"].pop()
        self.assertTrue(facts["text"].startswith("<memories>"))
        self.assertNotIn("cache_control", facts)
        return {k: v for k, v in warm.items() if k != "max_tokens"} == {k: v for k, v in turn.items() if k != "max_tokens"}

    async def test_quiet_channel_kept_warm_and_blanks_deletes_and_reports_stats(self):
        with claude(self.api):
            self.now = self.T - timedelta(days=5)
            await j.on_message(self.discord.say("bot-spam", "pip", "hello", created_at=self.now))
            self.now = self.T - timedelta(hours=5, minutes=1)
            await j.on_message(self.discord.say("bot-spam", "pip", "hello again", created_at=self.now))
            await self.minutes(1)
            await j.on_message(self.discord.say("bot-spam", "pip", "hello", created_at=self.now))
            await self.minutes(300)
            self.assertEqual(len(self.warm_ups()), 3)
            self.requests.clear()
            chatter = self.discord.say("bot-spam", "kettle", "the toaster is on fire", ping=False,
                                       created_at=self.T - timedelta(minutes=5))
            await j.on_message(chatter)
            m = self.discord.say("bot-spam", "pip", "which rock is best", created_at=self.now)
            await j.on_message(m)
            (_, turn), = self.requests
            self.now += timedelta(minutes=1)
            brb = self.discord.say("bot-spam", "kettle", "brb, dinner", ping=False, created_at=self.now)
            await j.on_message(brb)
            log = rh.logs[self.channel.id]
            events, facts = copy.deepcopy(log.events), copy.deepcopy(rh.memories)

            await self.minutes(54)
            self.assertEqual(self.warm_ups(), [])
            await self.minutes(1)
            (when, warm), = self.warm_ups()
            self.assertEqual(when, self.T + timedelta(minutes=56))
            self.assertTrue(self.same_request(warm, turn))
            self.assertEqual((log.events, rh.memories), (events, facts))

            # Held back during gen_lock and out-of-credit
            async with j.gen_lock:
                await self.minutes(56)
            self.assertEqual(len(self.warm_ups()), 1)
            await self.minutes(1)
            with patch.object(j, "has_credit", False):
                await self.minutes(56)
            self.assertEqual(len(self.warm_ups()), 2)
            await self.minutes(1)

            # Deleted message blanked at next warm-up
            await j.on_raw_message_delete(SimpleNamespace(channel_id=self.channel.id, message_id=chatter.id))
            await self.minutes(56)
            blanked = self.warm_ups()[-1][1]
            blanked_text = "\n".join(j.text_of(x["content"]) for x in blanked["messages"])
            self.assertNotIn("toaster", blanked_text)
            self.assertIn('deleted="yes"/>', blanked_text)

            # Continues through KEEP_WARM_HOURS then stops
            await self.minutes((self.T + timedelta(hours=rh.KEEP_WARM_HOURS + 2) - self.now) // timedelta(minutes=1))
            times = [w for w, _ in self.requests]
            self.assertLess(max(b - a for a, b in zip(times, times[1:])), timedelta(hours=1))
            self.assertGreater(times[-1], self.T + timedelta(hours=24))
            self.assertLess(times[-1], self.T + timedelta(hours=rh.KEEP_WARM_HOURS))
            warmed = len(self.warm_ups())

            await j.on_raw_message_delete(SimpleNamespace(channel_id=self.channel.id, message_id=brb.id))
            again = self.discord.say("bot-spam", "pip", "and the worst rock?", created_at=self.now)
            await j.on_message(again)
            self.assertNotIn("dinner", json.dumps(self.requests[-1][1]))

        traces = [json.loads(line) for path in sorted((self.dir / "logs").glob("*.jsonl"))
                  for line in path.read_text().splitlines()]
        warm = [t for t in traces if t.get("warm")]
        self.assertEqual(len(warm), warmed + 3)
        self.assertEqual({(t["channel_id"], t["cost"], t["api_calls"][0]["purpose"]) for t in warm},
                         {(self.channel.id, self.WARM_COST, "warm")})
        self.assertEqual(len([t for t in traces if t.get("llm") == "rocky" and not t.get("warm")]), 5)
        latest = j.find_trace(self.channel.id, self.discord.answer(again)[0], lambda t: t.get("reply"))
        self.assertEqual(latest["warm_ups"], warmed)
        kept = next(f for f in j.stats_response(latest).fields if f.name == "Kept warm")
        self.assertEqual(kept.value, f"{warmed} warm-ups since the turn before · {j.money(self.WARM_COST * warmed)}")

    async def test_staggered_channels_all_refresh_before_expiry(self):
        with claude(self.api):
            for i in range(11):
                if i == 2:
                    await self.minutes(1)
                channel = self.discord.channel(400 + i, f"room-{i}")
                await j.on_message(self.discord.say(channel, "pip", "hello", created_at=self.now))
            turns = self.requests.copy()
            self.now += timedelta(seconds=59)
            await self.minutes(60)
        warm = self.warm_ups()
        self.assertEqual(len(warm), len(turns))
        for (when, body), (asked, turn) in zip(warm, turns):
            self.assertTrue(self.same_request(body, turn))
            self.assertLess(when - asked, timedelta(minutes=57))

    async def test_after_restart_warms_active_channels_without_blocking_replies(self):
        with claude(self.api):
            self.now = self.T - timedelta(hours=2)
            await j.on_message(self.discord.say("kitchen", "pip", "is basalt good", created_at=self.now))
            self.now = self.T
            for name in ("bot-spam", "garden"):
                await j.on_message(self.discord.say(name, "pip", "which rock is best", created_at=self.now))
            turns = {name: body for (_, body), name in zip(self.requests, ["kitchen", "bot-spam", "garden"])}
            self.now = self.T + timedelta(minutes=30)
            rh.flush()
            rh.logs.clear()
            await self.minutes(24)
            release, self.holding = asyncio.Event(), asyncio.Event()
            self.held = release
            tick = asyncio.create_task(self.minutes(1))
            await asyncio.wait_for(self.holding.wait(), 1)
            self.held = None
            m = self.discord.say("kitchen", "pip", "still good?", created_at=self.now)
            await asyncio.wait_for(j.on_message(m), 1)
            self.assertEqual(len(self.discord.answer(m)), 1)
            release.set()
            await tick
            await self.minutes(10)
            warm_ups = self.warm_ups()
        self.assertEqual([w - self.T for w, _ in warm_ups], [timedelta(minutes=55), timedelta(minutes=56)])
        self.assertEqual(sorted(name for _, body in warm_ups for name in turns if self.same_request(body, turns[name])),
                         ["bot-spam", "garden"])


class NoContextThreadTests(_BotCase):
    async def test_thread_lifecycle_isolation_and_no_memories(self):
        rh.use(rh.Log("bot-spam", "400", self.channel.id),
               {"function": {"name": "remember", "arguments": '{"about": "pip", "fact": "likes soup"}'}}, {"n": 1})
        earlier = self.discord.say("bot-spam", "kettle", "the secret plan is soup", ping=False)
        await j.on_message(earlier)

        q = self.discord.say("bot-spam", "pip", "!nocontext favourite rock?", to=earlier)
        with claude(answer("Granite.", [("react", {"emoji": "🪨"})])) as api:
            await j.on_message(q)
        thread = self.discord.threads[q.id]
        self.assertEqual((thread.name, thread.messages()[0].content), ("favourite rock?", "Granite."))
        self.assertEqual(self.discord.reactions, [(q.id, "🪨")])
        self.assertFalse(rh.has_log(self.channel.id))
        req = api.await_args.kwargs
        self.assertNotIn("soup", json.dumps(req["messages"]))
        self.assertNotIn("remember", [t["name"] for t in req["tools"]])

        # Catch-up ignores answered thread; follow-ups need no tag and survive restart; channel_of routes to parent
        with patch.object(j, "DM_USERS", set()), patch.object(j, "respond", AsyncMock()) as respond:
            await j.catch_up()
        respond.assert_not_awaited()
        rh.flush()
        rh.logs.clear()
        j.synced_channels.clear()

        follow = self.discord.say(thread, "pip", "!nocontext why granite", ping=False)
        self.assertTrue(j.should_respond(follow) and not j.no_context(follow))
        with claude(answer("Very good.", [("react", {"emoji": "👍", "message": 1})])) as api:
            await j.on_message(follow)
        self.assertEqual(self.discord.answer(follow)[0].content, "Very good.")
        self.assertEqual(self.discord.reactions[-1], (q.id, "👍"))
        self.assertNotIn("<memories>", json.dumps(api.await_args.kwargs["messages"]))

        # Edits and deletes on the parent message reach the thread's log
        q.content = f"<@{self.discord.me.id}> !nocontext favourite colour?"
        await j.on_raw_message_edit(SimpleNamespace(message=q, cached_message=q))
        await j.on_raw_message_delete(SimpleNamespace(channel_id=self.channel.id, message_id=q.id))
        events = rh.logs[thread.id].events
        self.assertTrue(events[0]["deleted"] and any(e["type"] == "edit" and "colour?" in e["text"] for e in events))

        # Catch-up resumes a thread opened before a restart but not yet answered
        q2 = self.discord.say("bot-spam", "pip", "!nocontext basalt?")
        t2 = await j.open_thread(q2)
        rh.flush()
        rh.logs.clear()
        with patch.object(j, "DM_USERS", set()), claude(answer("Basalt good.")):
            await j.catch_up()
        self.assertEqual(t2.messages()[0].content, "Basalt good.")

    async def test_nocontext_edit_dm_and_permission_fallbacks(self):
        # Chatter edited into !nocontext opens a thread without leaking to the channel
        rh.log_for(self.channel)
        q = self.discord.say("bot-spam", "pip", "favourite colour?", ping=False)
        await j.on_message(q)
        q.content, q.mentions = f"<@{self.discord.me.id}> !nocontext favourite colour, secretly?", [self.discord.me]
        with claude(answer("Green.")):
            await j.on_raw_message_edit(SimpleNamespace(message=q, cached_message=None))
        self.assertEqual(self.discord.threads[q.id].messages()[0].content, "Green.")
        self.assertNotIn("secretly", json.dumps([e.get("text") for e in rh.logs[self.channel.id].events]))

        # Thread creation or posting forbidden falls back to replying in channel
        q2 = self.discord.say("bot-spam", "pip", "!nocontext secret soup")
        q2.create_thread = AsyncMock(side_effect=discord.Forbidden(Mock(status=403), "no threads"))
        with claude(answer("Soup good.")):
            await j.on_message(q2)
        self.assertEqual(self.discord.answer(q2)[0].content, "Soup good.")

        q3 = self.discord.say("bot-spam", "pip", "!nocontext locked thread")
        opened = q3.create_thread.side_effect
        async def cant_post(**kwargs):
            t = await opened(**kwargs)
            t.send = AsyncMock(side_effect=discord.Forbidden(Mock(status=403), "no sending in threads"))
            return t
        q3.create_thread.side_effect = cant_post
        with claude(answer("Granite.")):
            await j.on_message(q3)
        self.assertEqual(self.discord.answer(q3)[0].content, "Granite.")

        # In a DM, answered alone with no saved log; bare !nocontext does nothing
        dm = self.discord.say("bot-spam", "pip", "!nocontext favourite rock?", dm=True)
        with claude(answer("Granite.")) as api:
            await j.on_message(dm)
        self.assertEqual(self.discord.answer(dm)[0].content, "Granite.")
        self.assertEqual(len(api.await_args.kwargs["messages"]), 1)
        bare = self.discord.say("bot-spam", "pip", "!nocontext", ping=False, dm=True)
        with claude(answer("Never")) as api:
            await j.on_message(bare)
        api.assert_not_awaited()


if __name__ == "__main__":
    unittest.main()
