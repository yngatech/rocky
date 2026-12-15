"""Offline checks for rocky_harness: the channel log, requests, turns, look, and persistence.

    uv run --with-requirements requirements.txt python -m unittest test_harness
"""

import base64
import contextlib
import io
import json
import os
import subprocess
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from fakes import Message, answer, isolate_rocky, patch_all, session, traced
import rocky_bot as j
import rocky_harness as rh

T0 = datetime(2026, 10, 12, 18, 0, tzinfo=timezone.utc)
git_head = rh.head


class _Case(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        self.trace = traced(self)
        isolate_rocky(self, self.dir.name)
        patch_all(self, [(j, "TIMEZONE", j.ZoneInfo("UTC")), (j, "ROCKY_LINES", ["Amaze, amaze, amaze!"])])
        self.log = rh.Log("bot-spam", "400", 300)

    def said(self, author, text, minutes, to_bot=False, **kwargs):
        return self.log.message(author, text, T0 + timedelta(minutes=minutes), to_bot=to_bot, **kwargs)

    def thinking(self, request):
        return [(i, k) for i, m in enumerate(request["messages"]) if m["role"] == "assistant"
                for k, b in enumerate(m["content"]) if b["type"] in ("thinking", "redacted_thinking")]

    def remember_soup(self):
        rh.use(self.log, {"function": {"name": "remember", "arguments": '{"about": "pip", "fact": "likes soup"}'}}, {"n": 1})


class RenderTests(_Case):
    def test_people_are_user_turns_and_rocky_the_assistant(self):
        self.said("kettle", "anyone up?", 0)
        q = self.said("pip", "rocky <3 soup?", 1, to_bot=True, discord_id=900)
        q["woke"] = True
        self.log.add("rocky", text="Soup good.", calls=[], id=901)
        self.log.ids["901"] = "you"
        self.said("pip", "why", 2, to_bot=True, reply_to="you", you_said="Soup good.")
        self.log.add("reaction", on="you", you_said="Soup good.", emoji="😂", author="moss")
        self.log.add("edit", on=1, text="anyone up??")
        request = rh.render(self.log, "rocky")
        system, (memories, first, rocky, second) = request["system"], request["messages"]
        self.assertEqual(system[0]["cache_control"], rh.CACHE)
        self.assertEqual(memories["content"][0]["text"], "<memories>\nNothing yet.\n</memories>")
        self.assertEqual(first["content"], '<day>Mon 12 Oct</day>\n<message id="1" from="kettle" at="18:00">anyone up?</message>\n'
                                           '<message id="2" from="pip" at="18:01" to="you" woke_you="yes">rocky &lt;3 soup?</message>')
        self.assertEqual(rocky, {"role": "assistant", "content": [{"type": "text", "text": "Soup good."}]})
        text = second["content"][0]["text"]
        self.assertIn('to="you" reply_to="your message: Soup good.">why</message>', text)
        self.assertIn('<reaction from="moss" emoji="😂" on="your message: Soup good."/>', text)
        self.assertIn('<edit id="1">anyone up??</edit>', text)
        self.assertEqual(second["content"][0]["cache_control"], rh.CACHE)

    def test_cache_prefix_and_mark_stay_stable_across_calls_and_turns(self):
        q = self.said("pip", "soup?", 0, to_bot=True)
        q["woke"] = True
        before = rh.render(self.log, "rocky")
        self.log.add("rocky", text="", calls=[{"id": "c1", "name": "remember", "arguments": '{"about": "pip", "fact": "likes soup"}'}],
                     reasoning=[{"type": "redacted_thinking", "data": "x"}])
        rh.use(self.log, {"function": {"name": "remember", "arguments": '{"about": "pip", "fact": "likes soup"}'}}, q)
        self.log.add("result", id="c1", content="Remembered as [1].")
        follow_up = rh.render(self.log, "rocky")
        # Cache mark stays on people's turn during tool follow-ups
        self.assertEqual(follow_up["messages"][1], before["messages"][1])
        self.assertEqual(follow_up["messages"][1]["content"][0]["cache_control"], rh.CACHE)
        self.assertEqual(follow_up["messages"][-1]["content"][0]["type"], "tool_result")
        self.said("kettle", "rocky hi", 1, to_bot=True)["woke"] = True
        after = rh.render(self.log, "rocky")
        self.assertEqual(after["system"], before["system"])
        texts = lambda request: [j.text_of(m["content"]) for m in request["messages"]]
        self.assertEqual(texts(after)[:len(before["messages"])], texts(before))
        self.log.reorganise()
        self.assertIn("[1] pip: likes soup", j.text_of(rh.render(self.log, "rocky")["messages"][0]["content"]))

    def test_only_the_turn_in_progress_sends_its_thinking(self):
        kept = lambda n: [{"type": "thinking", "thinking": f"summary {n}", "signature": f"signature-{n}"}]
        self.said("pip", "rocky soup?", 0, to_bot=True)["woke"] = True
        self.log.add("rocky", text="Soup good.", calls=[], reasoning=kept(1))
        self.said("pip", "rocky bar?", 1, to_bot=True)["woke"] = True
        self.log.add("rocky", text="", calls=[{"id": "c1", "name": "bar", "arguments": "{}"}], reasoning=kept(2))
        self.log.add("result", id="c1", content="Closed for the night.")
        follow_up = rh.render(self.log, "rocky")
        self.assertEqual(self.thinking(follow_up), [(4, 0)])
        self.assertEqual(follow_up["messages"][4]["content"][0], kept(2)[0])
        self.log.add("rocky", text="Bar shut.", calls=[])
        self.said("pip", "rocky ok", 2, to_bot=True)["woke"] = True
        self.assertEqual(self.thinking(rh.render(self.log, "rocky")), [])
        self.assertEqual(self.log.events[1]["reasoning"], kept(1))
        self.log.bot_name = "rocky"
        warm = rh.warm_request(self.log)["messages"]
        self.assertEqual((self.thinking({"messages": warm}), j.text_of(warm[-1]["content"]).endswith("rocky bar?</message>")),
                         ([], True))

    def test_malformed_call_and_empty_rocky_event_still_render(self):
        self.said("pip", "rocky lol", 0, to_bot=True)
        self.log.add("rocky", text="", calls=[{"id": "c1", "name": "react", "arguments": '{"emoji": "😂'}])
        self.log.add("result", id="c1", content="That didn't work")
        self.log.add("rocky", text="", calls=[])
        self.said("pip", "rocky hi", 1, to_bot=True)
        messages = rh.render(self.log, "rocky")["messages"]
        self.assertEqual([m["role"] for m in messages], ["user", "user", "assistant", "user", "user"])
        self.assertEqual(messages[2]["content"], [{"type": "tool_use", "id": "c1", "name": "react", "input": {}}])

    def test_memories_scope_and_memoryless_log(self):
        self.remember_soup()
        other = rh.Log("general", "400", 301)
        other.reorganise()
        self.assertIn("pip: likes soup", rh.memories_text(other))
        self.assertNotIn("soup", rh.memories_text(rh.Log("dm", "dm-5", 5)))

        log = rh.Log("favourite rock?", None, 900)
        log.message("pip", "favourite rock?", T0, to_bot=True)["woke"] = True
        log.reorganise()
        request = rh.render(log, "rocky")
        (first,) = request["messages"]
        self.assertIn(rh.NO_MEMORIES, request["system"][0]["text"])
        self.assertNotIn("- remember:", request["system"][0]["text"])
        self.assertIn("favourite rock?", j.text_of(first["content"]))
        self.assertEqual([t["name"] for t in rh.tools_for(log)], ["react", "note", "bar", "order", "look"])
        self.assertEqual(rh.use(log, {"function": {"name": "remember", "arguments": '{"about": "pip", "fact": "likes rocks"}'}},
                                {"n": 1}), (None, "No memories here."))
        self.assertEqual([t["name"] for t in rh.tools_for(self.log)],
                         ["react", "remember", "forget", "note", "bar", "order", "look"])


class ToolTests(_Case):
    def call(self, name, **args):
        return rh.use(self.log, {"function": {"name": name, "arguments": json.dumps(args)}}, {"n": 7})

    def test_react_remember_forget_and_note(self):
        self.assertEqual(self.call("react", emoji="😂"), (("react", 7, "😂"), "Reacted."))
        self.assertEqual(self.call("react", emoji="🎉", message=3)[0], ("react", 3, "🎉"))
        self.assertEqual(self.call("remember", about="@pip", fact="is vegetarian.")[1], "Remembered as [1].")
        self.assertEqual(self.call("remember", about="Pip", fact="Is vegetarian")[1], "Already remembered as [1].")
        self.assertIn("Not kept", self.call("remember", about="rocky", fact="maybe? avoid")[1])
        self.assertIn("Not kept", self.call("remember", about="pip", fact="x" * 101)[1])
        self.assertEqual(self.call("forget", number=1), (("forget", 1, "pip: is vegetarian"), "Forgot it."))
        self.assertEqual(self.call("forget", number=1)[1], "No such fact.")
        self.assertIn("didn't work", rh.use(self.log, {"function": {"name": "remember", "arguments": '{"about"'}}, {"n": 1})[1])
        self.assertEqual(self.call("note", text="picked 4"), (("note", None, None), "Noted."))
        self.assertEqual(self.call("note", text=" ")[1], "Nothing to note.")
        self.log.add("rocky", text="", calls=[{"id": "c1", "name": "note", "arguments": '{"text": "picked 4"}'},
                                              {"id": "c2", "name": "react", "arguments": '{"emoji": "🤫"}'}])
        request = rh.render(self.log, "rocky")
        self.assertEqual(request["messages"][-1]["content"][0]["input"], {"text": "picked 4"})
        record = json.dumps(j.request_items(**request), ensure_ascii=False)
        self.assertNotIn("picked 4", record)

    def test_the_bar_hours_closures_and_orders(self):
        day = lambda shut=False, out=False: next(
            d for d in (T0.date() + timedelta(days=i) for i in range(365))
            if bool(rh.bar_today(d)[0]) == shut and bool(rh.bar_today(d)[1]) == out)
        open_day = day()
        opens, closes = rh.HOURS[open_day.weekday()]
        at = lambda d, h, m=0: datetime(d.year, d.month, d.day, h, m, tzinfo=timezone.utc)
        patch_all(self, [(rh, "clock", lambda: at(open_day, opens, 30))])
        self.assertIn("is open", self.call("bar")[1])
        self.assertEqual(rh.bar_state(at(open_day, opens - 1)), (False, f"Closed. Opens at {opens}:00."))
        self.assertIn("Last orders!", rh.bar_state(at(open_day, closes - 1, 50))[1])
        shut = day(shut=True)
        is_open, says = rh.bar_state(at(shut, 18))
        self.assertFalse(is_open)
        self.assertRegex(says, r"^Closed today: .+\. Next open \w+ from \d+:00\.$")

        out_day = day(out=True)
        out = rh.bar_today(out_day)[1]
        other = next(d for d in rh.MENU if d != out)
        patch_all(self, [(rh, "clock", lambda: at(out_day, 20))])
        self.assertEqual(self.call("order", drink=other.lower()), (("order", other, None), f"Ordered: {other}, £{rh.MENU[other]:.2f}."))
        self.assertEqual(self.call("order", drink=other, **{"for": "@pip"})[1], f"Ordered: {other} for pip, £{rh.MENU[other]:.2f}.")
        self.assertIn(f"{out}'s run out", self.call("order", drink=out)[1])
        self.assertTrue(self.call("order", drink="Guinness")[1].startswith("Not on the menu."))
        patch_all(self, [(rh, "clock", lambda: at(out_day, 3))])
        self.assertEqual(self.call("order", drink=other), (("unordered", other, None), rh.bar_state()[1]))

    def test_wordless_answer_and_unaddressed(self):
        for text in ("(silent)", ".", "*nothing*", "[no reply]"):
            self.assertEqual(rh.said(text, "rocky"), "")
        self.assertEqual(rh.said("rocky: Soup good.", "rocky"), "Soup good.")
        self.assertEqual(rh.unaddressed("@Pip, soup good", "pip"), "soup good")
        self.assertEqual(rh.unaddressed("@Pipsqueak soup", "pip"), "@Pipsqueak soup")
        self.assertEqual(rh.unaddressed("soup @pip", "pip"), "soup @pip")


class TurnTests(_Case):
    async def turn(self, *answers, typing=None):
        q = self.said("pip", "rocky my cat is called biscuit", 0, to_bot=True)
        llm = AsyncMock(side_effect=list(answers))
        with patch.object(j, "llm_message", llm):
            turn = await rh.take_turn(self.log, q, typing=typing)
        return turn, llm

    async def test_typing_only_after_non_react_tool_and_second_reaction_ends_turn(self):
        typed = []

        @contextlib.asynccontextmanager
        async def typing():
            typed.append(llm.await_count)
            yield

        q = self.said("pip", "rocky my cat is called biscuit", 0, to_bot=True)
        llm = AsyncMock(side_effect=[answer(calls=[("remember", {"about": "pip", "fact": "has a cat called Biscuit"})]),
                                     answer("Biscuit. Good name.")])
        with patch.object(j, "llm_message", llm):
            turn = await rh.take_turn(self.log, q, typing=typing)
        self.assertEqual((typed, turn.text, turn.requests), ([1], "Biscuit. Good name.", 2))

        turn, llm = await self.turn(answer(calls=[("react", {"emoji": "😂"})]),
                                    answer(calls=[("note", {"text": "they laughed"}), ("react", {"emoji": "😂"})]),
                                    answer("never asked"))
        self.assertEqual((turn.text, turn.reactions, llm.await_count), ("", [(2, "😂"), (2, "😂")], 2))
        events = len(self.log.events)
        turn, llm = await self.turn(answer("(silent)"))
        self.assertEqual((turn.text, turn.reactions, len(self.log.events)), ("", [], events + 1))

    async def test_what_it_did_is_shown_in_call_order(self):
        rh.memory("400")["facts"].append({"n": 9, "about": "pip", "fact": "likes lager", "at": ""})
        with patch.object(rh, "bar_state", lambda now=None: (True, "The Hail Mary is open until 23:00. Menu: lots.")), \
                patch.object(rh, "bar_today", lambda d: (None, None)):
            turn, _ = await self.turn(
                answer(calls=[("order", {"drink": "eridani stout", "for": "@pip"}), ("note", {"text": "picked 4"}),
                              ("forget", {"number": 9}), ("forget", {"number": 99}),
                              ("remember", {"about": "pip", "fact": "has a cat called Biscuit"}),
                              ("remember", {"about": "pip", "fact": "has a cat called biscuit"}),
                              ("remember", {"about": "pip", "fact": "likes it? maybe? avoid"}),
                              ("react", {"emoji": "🍺"}), ("bar", {})]),
                answer("ignored, it went to the bar", [("bar", {}), ("order", {"drink": "Moon\nshine https://example.org/moon"})]),
                answer("Stout for Pip."))
        self.assertEqual(j.action_lines(turn.shown), ["-# 🍺 ordered Eridani Stout for pip",
                                                      "-# 📝 made a note",
                                                      "-# 🗑️ forgot: pip likes lager",
                                                      "-# 🧠 remembered: pip has a cat called Biscuit",
                                                      "-# 🍺 checked the bar",
                                                      "-# 🍺 couldn't order Moon shine <https://example.org/moon>"])

    async def test_messages_arriving_during_turn_or_tool_calls_get_their_own_turn(self):
        first = self.said("pip", "rocky soup?", 0, to_bot=True)
        meanwhile = []

        @contextlib.asynccontextmanager
        async def typing():
            meanwhile.append(self.said("kettle", "rocky biscuit?", 0, to_bot=True))
            yield

        async def llm(max_tokens, messages, **kwargs):
            text = "".join(j.text_of(m["content"]) for m in messages if m["role"] == "user")
            if "biscuit" in text:
                self.assertEqual(messages[-1]["role"], "user")
                self.assertEqual(j.text_of(messages[-1]["content"]).count('woke_you="yes"'), 2)
                return answer("Tea good, biscuit good.")
            if not isinstance(messages[-1]["content"], list) or messages[-1]["content"][-1]["type"] != "tool_result":
                meanwhile.append(self.said("moss", "rocky also tea?", 0, to_bot=True))
                return answer("", [("look", {})])
            self.assertNotIn("also tea?", text)
            return answer("Soup good.")

        with patch.object(j, "llm_message", AsyncMock(side_effect=llm)) as called, \
                patch.object(rh, "pictures", AsyncMock(return_value=[])):
            turn = await rh.take_turn(self.log, first, typing=typing)
            self.assertEqual(turn.text, "Soup good.")
            self.assertEqual([e["type"] for e in self.log.events],
                             ["message", "rocky", "result", "rocky", "message", "message"])
            tea = await rh.take_turn(self.log, meanwhile[0])
            biscuit = await rh.take_turn(self.log, meanwhile[1])
        self.assertEqual((tea.requests, biscuit.requests, called.await_count), (1, 0, 3))

    async def test_status_elsewhere_does_not_answer_a_message_and_keeps_follow_ups_valid(self):
        earlier = self.said("kettle", "rocky biscuit?", 0, to_bot=True)
        self.log.add("rocky", text="Biscuit good.", calls=[], id=901, elsewhere=True)
        q = self.said("pip", "rocky bar?", 1, to_bot=True)
        self.log.add("rocky", text="Mood: soup.", calls=[], id=902, elsewhere=True)
        llm = AsyncMock(side_effect=[answer(calls=[("bar", {})], thinking=[("bar first", "signature-bar")]),
                                     answer("Bar shut.")])
        with patch.object(j, "llm_message", llm):
            turn = await rh.take_turn(self.log, q)
        self.assertEqual(("woke" in earlier, q["woke"], turn.text), (False, True, "Bar shut."))
        first, follow_up = (c.kwargs["messages"] for c in llm.await_args_list)
        self.assertEqual(first[-1], rh.your_turn())
        self.assertEqual(follow_up[:len(first)], first)
        self.assertEqual(follow_up[len(first)]["content"][0],
                         {"type": "thinking", "thinking": "bar first", "signature": "signature-bar"})


class LookTests(_Case):
    PICTURE = "data:image/jpeg;base64,AAAA"

    def png(self, size, mode="RGBA", fmt="PNG"):
        out = io.BytesIO()
        rh.Image.new(mode, size, (255, 128, 0, 0) if mode == "RGBA" else 7).save(out, fmt)
        return out.getvalue()

    def animated(self, fmt, frames=30):
        out = io.BytesIO()
        first, *rest = [rh.Image.new("RGB", (60, 40), (8 * i,) * 3) for i in range(frames)]
        first.save(out, fmt, save_all=True, append_images=rest, duration=40, lossless=True)
        return out.getvalue()

    async def test_it_sees_gifs_photos_stickers_and_persists_them(self):
        tenor = "https://media.tenor.com/abcdefghijkAAAA{}/dancing-cat.{}"
        files = {tenor.format("d", "gif"): self.animated("GIF"),
                 "https://cdn/a.png": self.png((3000, 1500)), "https://cdn/b.txt": b"not a picture",
                 tenor.format("e", "png").replace("dancing", "sleepy"): self.png((40, 40), "P", "GIF"),
                 "https://static.klipy.com/ii/x/wave.webp": self.animated("WEBP"),
                 "https://cdn/sticker.png": self.png((160, 160))}
        embed = lambda thumbnail: SimpleNamespace(image=None, thumbnail=SimpleNamespace(url=thumbnail),
                                                  video=SimpleNamespace(url="https://cdn/clip.mp4"))
        messages = {
            900: SimpleNamespace(attachments=[], stickers=[], embeds=[embed(tenor.format("e", "png"))]),
            901: SimpleNamespace(
                attachments=[SimpleNamespace(url="https://cdn/a.png", content_type="image/png"),
                             SimpleNamespace(url="https://cdn/b.txt", content_type="text/plain")],
                embeds=[embed(tenor.format("e", "png").replace("dancing", "sleepy")),
                        embed("https://static.klipy.com/ii/x/wave.webp")],
                stickers=[SimpleNamespace(url="https://cdn/lottie.json", format=SimpleNamespace(name="lottie")),
                          SimpleNamespace(url="https://cdn/sticker.png", format=SimpleNamespace(name="png")),
                          SimpleNamespace(url="https://cdn/fifth.png", format=SimpleNamespace(name="png"))])}
        channel = SimpleNamespace(fetch_message=AsyncMock(side_effect=messages.get))

        def get(url, **k):
            r = session()
            chunks = [files[url][i:i + 1000] for i in range(0, len(files[url]), 1000)] if url in files else []
            r.status, r.content.read = 200 if url in files else 404, AsyncMock(side_effect=chunks + [b""])
            return r

        s = session()
        s.get.side_effect = get
        q = self.said("pip", "rocky look [gif: dancing cat]", 0, to_bot=True, discord_id=900)
        self.said("pip", "and these [photo] [gif: sleepy] [gif: wave]", 1, discord_id=901)
        llm = AsyncMock(side_effect=[answer("guess", [("look", {})]), answer(calls=[("look", {"message": 2})]),
                                     answer("Cat dance. Then sleep.")])
        bot = SimpleNamespace(get_channel=lambda i: channel if i == 300 else None)
        with patch.object(j, "bot", bot), patch.object(j.aiohttp, "ClientSession", return_value=s), \
                patch.object(j, "llm_message", llm):
            turn = await rh.take_turn(self.log, q)

        self.assertEqual([e["text"] for e in self.log.events if e["type"] == "rocky"], ["", "", "Cat dance. Then sleep."])
        seen = [r["content"] for r in llm.call_args.kwargs["messages"][1:] for r in r["content"]
                if r["type"] == "tool_result"]
        self.assertEqual([c[0]["text"] for c in seen], [
            "Message 1's gif: 9 moments of it in order:",
            "Message 2's 4 pictures (a gif as moments of it in order):"])
        pictures = [rh.Image.open(io.BytesIO(base64.b64decode(b["source"]["data"]))) for c in seen for b in c[1:]]
        self.assertEqual([p.size for p in pictures], [(188, 128), (1024, 512), (40, 40), (188, 128), (160, 160)])
        for gif in pictures[0], pictures[3]:
            greys = [gif.getpixel((k % 3 * 64 + 30, k // 3 * 44 + 20))[0] for k in range(9)]
            self.assertTrue(all(abs(g - 8 * i) <= 4 for g, i in zip(greys, [0, 4, 7, 11, 14, 18, 22, 25, 29])), greys)
        self.assertEqual(j.action_lines(turn.shown), ["-# 👀 looked at the picture", "-# 👀 looked at 4 pictures"])
        self.assertIsNone(rh.shrunk(files["https://cdn/b.txt"]))
        self.assertEqual(j.request_items(**rh.render(self.log, "rocky"))[-2]["pictures"], 4)
        rh.save_log(self.log)
        rh.logs.clear()
        again = rh.log_for(SimpleNamespace(id=300, name="bot-spam", guild=SimpleNamespace(id=400)))
        self.assertEqual(rh.render(again, "rocky"), rh.render(self.log, "rocky"))

    async def test_look_errors_and_deleted_pictures(self):
        for found, error, told in [([], None, "Message 1 has no pictures."), (None, None, "No message 1 to look at."),
                                   (None, j.discord.NotFound(SimpleNamespace(status=404, reason=""), "gone"),
                                    "Message 1 was deleted."),
                                   (None, j.aiohttp.ClientError("down"), "Couldn't see message 1's pictures.")]:
            with self.subTest(told=told):
                self.log = rh.Log("bot-spam", "400", 300)
                q = self.said("pip", "rocky look [photo]", 0, to_bot=True, discord_id=900)
                llm = AsyncMock(side_effect=[answer(calls=[("look", {"message": 1})]), answer("Rocky not see.")])
                with patch.object(j, "llm_message", llm), patch.object(rh, "pictures", AsyncMock(return_value=found, side_effect=error)):
                    turn = await rh.take_turn(self.log, q)
                self.assertEqual(llm.call_args.kwargs["messages"][-1]["content"][-1]["content"], told)
                self.assertEqual(j.action_lines(turn.shown), ["-# 👀 couldn't see a picture"])

        self.log = rh.Log("bot-spam", "400", 300)
        rh.logs[300] = self.log
        q = self.said("pip", "rocky look [photo]", 0, to_bot=True, discord_id=900)
        llm = AsyncMock(side_effect=[answer(calls=[("look", {})]), answer("Cat.")])
        with patch.object(j, "llm_message", llm), patch.object(rh, "pictures", AsyncMock(return_value=[(self.PICTURE, 1)])):
            await rh.take_turn(self.log, q)
        self.assertGreater(rh.chars(self.log), rh.PICTURE_CHARS)
        rh.deleted(300, 900)
        self.assertIn('"data": "AAAA"', json.dumps(rh.render(self.log, "rocky")))
        rh.tidy(self.log)
        self.assertNotIn('"data": "AAAA"', json.dumps(rh.render(self.log, "rocky")))
        self.assertIn("Message 1 was deleted.", json.dumps(rh.render(self.log, "rocky")))


class KeepingTests(_Case):
    def channel(self):
        return SimpleNamespace(id=300, name="bot-spam", guild=SimpleNamespace(id=400))

    def test_a_reply_to_a_message_the_log_doesnt_have_shows_what_it_replied_to(self):
        user = SimpleNamespace(id=1, display_name="rocky")
        channel = self.channel()
        mine = SimpleNamespace(id=50, author=user, clean_content="Is good. Soup my favourite too.")
        theirs = SimpleNamespace(id=51, author=SimpleNamespace(id=7, display_name="kettle"), clean_content="soup is soup")
        sent = lambda i, reply: Message(id=i, guild=None, channel=channel, author=SimpleNamespace(id=8, display_name="pip"),
                                        content="this one ^^", mentions=[], role_mentions=[], created_at=T0,
                                        reference=SimpleNamespace(message_id=reply.id, resolved=reply))
        with patch.object(j.bot._connection, "user", user), \
                patch.object(j, "should_respond", lambda m: True), patch.object(j, "message_text", lambda m: m.clean_content):
            rh.observe(sent(900, mine))
            rh.observe(sent(901, theirs))
            gone = sent(902, mine)
            gone.reference.resolved = j.discord.DeletedReferencedMessage(gone.reference)
            with patch.object(j.bot._connection, "_get_message", lambda i: None):
                rh.observe(gone)
        text = rh.people_turn(rh.log_for(channel).events, {})
        self.assertIn('reply_to="your older message: Is good. Soup my favourite too.">this one ^^', text)
        self.assertIn('reply_to="an older message from kettle: soup is soup">this one ^^', text)
        self.assertIn('<message id="3" from="pip" at="18:00" to="you">this one ^^', text)

    async def test_persistence_and_flush(self):
        log = rh.log_for(self.channel())
        log.message("pip", "soup?", T0, to_bot=True, discord_id=900)
        log.add("rocky", text="Soup good.", calls=[], id=901, reasoning=[{"type": "redacted_thinking", "data": "x"}])
        log.ids["901"] = "you"
        log.asked = T0
        rh.changed(log)
        self.remember_soup()
        self.assertFalse((rh.LOG_DIR / "300.json").exists())
        rh.flush()
        rh.logs.clear()
        rh.memories.clear()
        rh.memories_loaded = False
        back = rh.log_for(self.channel())
        self.assertEqual((back.space, back.ids, back.next_n, back.asked), ("400", {"900": 1, "901": "you"}, 2, T0))
        self.assertEqual(rh.render(back, "rocky"), rh.render(log, "rocky"))
        self.assertEqual(rh.memory("400")["facts"][0]["fact"], "likes soup")

    def test_after_an_update_to_rocky_its_logs_are_told(self):
        here = Path(self.dir.name) / "repo"
        here.mkdir()
        patch_all(self, [(rh, "HERE", here), (rh, "head", git_head)])
        git = lambda *a: subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@example.com", *a],
                                        cwd=here, check=True, capture_output=True, text=True).stdout.strip()
        git("init", "-q")

        def commit(path, subject):
            (here / path).write_text(subject)
            git("add", path)
            git("commit", "-qm", subject)
            return git("rev-parse", "HEAD")

        first = commit("rocky_harness.py", "generate: give Rocky a note tool (#100)")
        log = rh.log_for(self.channel())
        self.assertEqual((log.code, log.events), (first, []))
        log.message("pip", "soup?", T0, to_bot=True)
        rh.save_log(log)
        rh.logs.clear()
        commit("rocky_bot.py", "status: something unrelated (#101)")
        bar = commit("rocky_harness.py", "generate: give Rocky a bar to order drinks from (#106)")
        quiet = commit("rocky_harness.py", f"generate: plumbing (#107)\n\n{rh.NO_UPDATE}")
        before = rh.render(log, "rocky")
        back = rh.log_for(self.channel())
        self.assertEqual([(e["commit"], e["subject"]) for e in back.events if e["type"] == "update"],
                         [(bar, "give Rocky a bar to order drinks from")])
        self.assertEqual(back.code, quiet)
        after = rh.render(back, "rocky")
        self.assertEqual(after["messages"][:-1], before["messages"][:-1])
        self.assertIn("<update>give Rocky a bar to order drinks from</update>", j.text_of(after["messages"][-1]["content"]))
        rh.save_log(back)
        rh.logs.clear()
        self.assertEqual(len(rh.log_for(self.channel()).events), 2)

    def test_sync_messages_seeds_before_and_appends_after(self):
        me = SimpleNamespace(id=1, bot=True, display_name="Rocky")
        guild = SimpleNamespace(id=400, me=me, self_role=None, get_member=lambda _: None, get_role=lambda _: None,
                                _resolve_channel=lambda _: None)
        ch = SimpleNamespace(id=300, name="bot-spam", guild=guild)
        msg = lambda i, who, text, mins, **kw: Message(
            id=i, content=text, author=me if who == "you" else SimpleNamespace(id=10 + i, bot=False, display_name=who),
            guild=guild, channel=ch, mentions=[], role_mentions=[], embeds=[], attachments=[], stickers=[],
            reactions=kw.get("reactions", []), created_at=T0 + timedelta(minutes=mins),
            reference=kw.get("reply_to") and SimpleNamespace(message_id=kw["reply_to"], resolved=None))
        with patch.object(j.bot._connection, "user", me):
            log = rh.log_for(ch)
            live = log.message("pip", "rocky hi", T0 + timedelta(minutes=5), to_bot=True, discord_id=905)
            q = msg(900, "kettle", "rocky soup?", 0)
            r = msg(901, "you", "Soup good.", 0, reply_to=900)
            rx = msg(902, "moss", "rocky lol", 1, reactions=[SimpleNamespace(emoji="😂", me=True)])
            rh.sync_messages(log, [msg(905, "pip", "rocky hi", 5), rx, r, q])
            self.assertEqual([e["type"] for e in log.events], ["message", "rocky", "message", "rocky", "result", "message"])
            self.assertIs(log.events[-1], live)
            self.assertEqual(log.ids["901"], "you")
            self.assertEqual(log.events[3]["calls"][0]["arguments"], '{"emoji": "😂", "message": 3}')
            before = rh.render(log, "rocky")["messages"]
            rh.sync_messages(log, [msg(909, "kettle", "back", 9), msg(899, "kettle", "old", -60)])
            after = rh.render(log, "rocky")["messages"]
            self.assertEqual([j.text_of(m.get("content")) for m in after[:-1]], [j.text_of(m.get("content")) for m in before[:-1]])
            self.assertIn(">back</message>", j.text_of(after[-1]["content"]))
            self.assertNotIn(">old</message>", j.text_of(after[-1]["content"]))

    def test_deleted_message_blanking_and_log_jump(self):
        rh.logs[300] = self.log
        q = self.said("pip", "my password is hunter2", 0, discord_id=900)
        self.log.add("edit", on=q["n"], text="my password is hunter3")
        self.log.add("rocky", text="Hunter. Is name.", calls=[], id=902)
        self.log.ids["902"] = "you"
        self.remember_soup()
        before = [j.text_of(m.get("content")) for m in rh.render(self.log, "rocky")["messages"]]
        rh.deleted(300, 900)
        rh.deleted(300, 902)
        rh.deleted(300, 900)
        rh.deleted(300, 12345)
        after = [j.text_of(m.get("content")) for m in rh.render(self.log, "rocky")["messages"]]
        self.assertEqual(after[:len(before)], before)
        self.assertTrue(after[-1].endswith('<deleted id="1"/>\n<deleted id="your message: Hunter. Is name."/>'))
        rh.tidy(self.log)
        tidied = "\n".join(j.text_of(m.get("content")) for m in rh.render(self.log, "rocky")["messages"])
        self.assertNotIn("hunter", tidied.lower().replace("hunter. is name", ""))
        self.assertIn('<message id="1" from="pip" at="18:00" deleted="yes"/>', tidied)
        self.assertIn("[1] pip: likes soup", tidied)

        big = rh.Log("bot-spam", "400", 300)
        for i in range(40):
            big.message("pip", "x" * 100, T0 + timedelta(minutes=i), discord_id=1000 + i)
            big.add("rocky", text="", calls=[{"id": f"c{i}", "name": "react", "arguments": "{}"}])
            big.add("result", id=f"c{i}", content="Reacted.")
        with patch.object(rh, "LOG_TOKENS", (rh.chars(big) - 1) / rh.CHARS_PER_TOKEN):
            self.assertTrue(rh.jump(big))
        self.assertEqual((big.events[0]["type"], len(big.events)), ("message", 60))
        self.assertNotIn("1000", big.ids)
        self.assertIn("1039", big.ids)
        self.assertFalse(rh.jump(big))


if __name__ == "__main__":
    unittest.main()
