"""Messages to Rocky answered end to end, and the Context, Stats and Diagnostics actions on what was posted, with
Discord and the Messages API faked and the bot's logs in a temporary directory.

    uv run --with-requirements requirements.txt python -m unittest test_actions
"""

import asyncio
import io
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

from fakes import Discord, answer, api_error, claude, isolate_rocky, patch_all, session
import rocky_bot as j
import rocky_book
import rocky_harness as rh

LONG = ("Granite is hard and old and it holds up mountains. " * 50).strip()  # past Discord's 2000 characters
STATUS = 'Humans call granite "just a rock."'  # ends on a quote of its own
OUT_OF_CREDIT = api_error(402, "billing_error", "There's an issue with your billing.")
TURN = (1000 * 2 + 8000 * .10 + 20 * 10) / 1e6  # what a request answer() makes costs: 1,000 in, 8,000 read, 20 out
# A made-up book, for think_back, laid out as the novel's text is: a heading a chapter, a paragraph a line
STORY = """Contents

Chapter 1, The Keeper

The lighthouse on Gull Point is three hundred years old, and I have kept its lamp for nine of them.

The crab who lives under the steps is called Pinch. He mends nets for me, and he talks in clicks.

Chapter 2, The Storm

The storm took the boat in the night. Pinch held the rope in his big claw until I could pull it in.

Dedication, The Keeper

For the gulls."""


class AnsweringTests(unittest.IsolatedAsyncioTestCase):
    maxDiff = None

    def setUp(self):
        here = tempfile.TemporaryDirectory()
        self.addCleanup(here.cleanup)
        self.here = Path(here.name)
        self.discord = Discord(self, "bot-spam", "diary")
        isolate_rocky(self, here.name)
        patch_all(self, [(j, "LOG_DIR", Path(here.name) / "logs"), (j, "STATUS_PATH", Path(here.name) / "status.json"),
                         (j, "STATUS_CHANNEL", self.discord.channels["diary"].id), (j, "STATUS_EVERY", 180),
                         (j, "has_credit", True), (j, "ADMINS", {500}), (j.bot, "is_owner", AsyncMock(return_value=False)),
                         (j, "tried_at", None), (j, "status", None),
                         (j, "recent_statuses", []), (j, "gen_lock", asyncio.Lock())])

    async def message(self, text, *replies):
        # pip tagging Rocky in #bot-spam, and the API answering Rocky's requests with `replies` in turn; what it was sent
        # is in self.sent
        m = self.discord.say("bot-spam", "pip", text)
        with claude(*replies) as api:
            api.set_credit.side_effect = lambda ok: setattr(j, "has_credit", ok)  # what the bot then knows of its credit
            await j.on_message(m)
        self.sent = [c.kwargs for c in api.call_args_list]
        return m

    def nudge_interaction(self, user=500):
        perms = SimpleNamespace(read_message_history=True)
        return SimpleNamespace(id=next(self.discord.ids), channel=self.discord.channels["bot-spam"],
                               guild=self.discord.guild, user=SimpleNamespace(id=user), permissions=perms,
                               app_permissions=perms, response=AsyncMock(), edit_original_response=AsyncMock())

    async def nudge(self, *answers, user=500, **options):
        interaction = self.nudge_interaction(user)
        with claude(*answers) as api:
            await j.bot.tree.get_command("nudge").callback(interaction, **options)
        interaction.response.defer.assert_awaited_once_with(ephemeral=True)
        return interaction.edit_original_response.await_args.kwargs, api

    def traces(self):
        return [json.loads(line) for path in sorted(j.LOG_DIR.glob("*.jsonl")) for line in path.read_text().splitlines()]

    async def test_shared_facts_change_outside_the_cached_chat(self):
        await self.message("Hello", answer("Hi."))
        channel = self.discord.channels["bot-spam"]
        warm = rh.warm_request(rh.log_for(channel))
        with claude(answer("OK.", [("remember", {"about": "pip", "fact": "likes soup"})])):
            await j.on_message(self.discord.say("diary", "pip", "Please remember I like soup."))
        rh.flush()
        rh.logs.clear()
        rh.memories.clear()
        rh.memories_loaded = False
        log = rh.log_for(channel)
        self.assertEqual(rh.warm_request(log), warm)

        await self.message("Lunch?", answer(calls=[("bar", {})]), answer("No food here."))
        first, follow_up = [r["messages"] for r in self.sent]
        self.assertEqual(follow_up[:len(first)], first)
        chat, facts = first[-1]["content"]
        self.assertIn("cache_control", chat)
        self.assertNotIn("cache_control", facts)
        self.assertIn("[1] pip: likes soup", facts["text"])
        self.assertNotIn("likes soup", json.dumps(self.traces()[-1]["context"]))
        warm = rh.warm_request(log)
        self.assertEqual(warm["messages"], [*first[:-1], {"role": "user", "content": [chat]}])
        self.assertNotIn("likes soup", json.dumps(warm))

        with claude(answer("OK.", [("forget", {"number": 1})])):
            await j.on_message(self.discord.say("diary", "pip", "Forget my lunch."))
        self.assertEqual(rh.warm_request(log), warm)
        await self.message("Lunch again?", answer("No."))
        self.assertNotIn("likes soup", json.dumps(self.sent))
        self.assertIn("Lunch?", json.dumps(self.sent))

    async def test_nudge_is_private_until_sent_and_preserves_the_conversation(self):
        channel = self.discord.channels["bot-spam"]
        channel.typing = Mock(side_effect=AssertionError("typing while drafting"))
        channel.send = AsyncMock(wraps=channel.send)
        self.discord.say("bot-spam", "pip", "!nocontext private question")
        person = SimpleNamespace(id=501, bot=False, display_name="fern")
        m = self.discord.post(channel, "my cat sleeps in the box", person)
        m.attachments = [SimpleNamespace(content_type="image/png", url="https://cdn.example/cat.png")]
        channel.fetch_message = AsyncMock(return_value=m)
        web, response = session(), session()
        web.get.return_value = response
        picture = io.BytesIO()
        rh.Image.new("RGB", (2, 2)).save(picture, "PNG")
        response.status, response.content.read = 200, AsyncMock(side_effect=[picture.getvalue(), b""])
        with patch.object(j.aiohttp, "ClientSession", return_value=web):
            draft, api = await self.nudge(answer(calls=[("look", {})]),
                                          answer("Box is best bed.", [("react", {"emoji": "📦"}),
                                                                      ("remember", {"about": "fern", "fact": "has a cat"})]))
        channel.fetch_message.assert_awaited_once_with(m.id)
        chat = api.await_args_list[0].kwargs["messages"][-1]["content"][0]["text"]
        self.assertNotIn("private question", chat)
        self.assertNotIn("woke_you", chat)
        self.assertTrue(chat.endswith("my cat sleeps in the box [photo]</message>"))
        self.assertEqual(api.await_args.kwargs["messages"][-1]["content"][0]["content"][1]["type"], "image")
        self.assertEqual(draft["content"], "Box is best bed.\n-# 👀 looked at the picture\n-# 🧠 remembered: fern has a cat")
        self.assertIn(f"/{channel.id}/{m.id}", draft["embed"].description)
        self.assertEqual(draft["allowed_mentions"].to_dict()["parse"], [])
        channel.send.assert_not_awaited()
        self.assertEqual(self.discord.reactions, [])
        self.assertEqual(rh.memory("400")["facts"], [])
        self.assertFalse(j.LOG_DIR.exists())

        view, click = draft["view"], self.nudge_interaction()
        self.assertFalse(await view.interaction_check(self.nudge_interaction(501)))
        self.assertTrue(await view.interaction_check(click))
        j.STATUS_CHANNEL = channel.id
        await j.post_status("I wonder where the cat is.")
        channel.send.reset_mock()
        await j.on_message(self.discord.post(channel, "still asleep", person))
        await asyncio.gather(view.send.callback(click), view.send.callback(click))
        channel.send.assert_awaited_once()
        self.assertEqual(channel.send.await_args.kwargs["allowed_mentions"].to_dict()["parse"], [])
        posted = channel.messages()[-1]
        self.assertEqual(posted.content, draft["content"])
        self.assertIsNone(posted.reference)
        self.assertEqual(self.discord.reactions, [(m.id, "📦")])
        self.assertEqual(rh.memory("400")["facts"][0]["fact"], "has a cat")
        self.assertEqual(j.find_trace(channel.id, posted, lambda t: t.get("context"))["requests"], 2)
        sent, = self.traces()
        self.assertAlmostEqual(sent["cost"], 2 * TURN)
        rh.flush()
        rh.logs.clear()
        await self.message("what did you say?", answer("Box is best bed."))
        messages = self.sent[0]["messages"]
        self.assertIn("still asleep", j.text_of(messages[-1]["content"]))
        self.assertEqual(sum("Box is best bed." in j.text_of(m["content"]) for m in messages), 1)

    async def test_nudge_prompt_guides_only_this_draft_even_after_a_tool_call(self):
        await self.message("tea?", answer("Tea good.", [("remember", {"about": "pip", "fact": "likes tea"})]))
        with claude(answer("OK.", [("forget", {"number": 1})])):
            await j.on_message(self.discord.say("diary", "pip", "Forget the tea."))
        prompt = "keep it short"
        draft, api = await self.nudge(answer(calls=[("bar", {})]), answer("No tea."), prompt=prompt)
        first, follow_up = [call.kwargs["messages"] for call in api.await_args_list]
        self.assertIn(prompt, j.text_of(first[-1]["content"]))
        self.assertIn("Remembered as [1]", json.dumps(first[:-1]))
        self.assertNotIn("<memories>", json.dumps(first[:-1]))
        self.assertIn("No current facts.", first[-1]["content"][-1]["text"])
        self.assertEqual(follow_up[:len(first)], first)
        self.assertEqual(json.dumps(follow_up).count(prompt), 1)
        await draft["view"].send.callback(self.nudge_interaction())
        self.assertEqual(self.discord.channels["bot-spam"].messages()[-1].content, draft["content"])
        self.assertNotIn(prompt, json.dumps(self.traces()))  # includes Context
        rh.flush()
        rh.logs.clear()
        for hint in ("   ", "ask about the price"):
            next_draft, api = await self.nudge(answer("How much?"), prompt=hint)
            messages = api.await_args.kwargs["messages"]
            self.assertNotIn(prompt, json.dumps(messages))
            if hint.strip():
                self.assertEqual(json.dumps(messages).count(hint), 1)
            else:
                self.assertEqual(messages[-1]["content"][0], rh.your_turn()["content"][0])
            self.assertIn("No current facts.", messages[-1]["content"][-1]["text"])
            await next_draft["view"].cancel.callback(self.nudge_interaction())
        self.assertNotIn("ask about the price", json.dumps(self.traces()))

    async def test_cancel_and_failed_send_discard_the_whole_draft(self):
        await self.message("I like pie", answer("Good.", [("remember", {"about": "pip", "fact": "likes pie"})]))
        channel = self.discord.channels["bot-spam"]
        chat = rh.log_for(channel)
        before = list(chat.events)
        reply = answer("Never liked pie.", [("forget", {"number": 1}), ("react", {"emoji": "🥧"})])
        for button in ("Cancel", "Send"):
            draft, _ = await self.nudge(reply)
            self.assertIn("forgot: pip likes pie", draft["content"])
            click = self.nudge_interaction()
            channel.send = AsyncMock(side_effect=j.discord.Forbidden(SimpleNamespace(status=403, reason=""), "denied"))
            view = draft["view"]
            await next(b for b in view.children if b.label == button).callback(click)
            self.assertTrue(view.is_finished())
            self.assertEqual(channel.send.await_count, int(button == "Send"))
            self.assertEqual(chat.events, before)
            self.assertEqual(rh.memory("400")["facts"][0]["fact"], "likes pie")
            self.assertEqual(self.discord.reactions, [])
        _, cancelled, failed = self.traces()
        for record in (cancelled, failed):
            self.assertEqual(record["nudge"], "unsent")
            self.assertAlmostEqual(record["cost"], TURN)
            self.assertNotIn("Never liked pie", json.dumps(record))
            self.assertFalse({"llm", "context", "rocky_events", "memory_kept"} & record.keys())

    async def test_nudge_rejects_non_admins_and_stale_memory_changes(self):
        refused, api = await self.nudge(answer("No."), user=501)
        self.assertIn("admins", refused["content"])
        api.assert_not_awaited()
        await self.message("hi", answer("Hi.", thinking=[("synthetic", "old-signature")]))
        draft, api = await self.nudge(answer("Pie.", [("remember", {"about": "pip", "fact": "likes pie"})]))
        # Rocky spoke last. Start a new turn without carrying his previous thinking into it.
        messages = api.await_args.kwargs["messages"]
        self.assertEqual([b["type"] for b in messages[-2]["content"]], ["text"])
        self.assertEqual(messages[-1]["content"][0], rh.your_turn()["content"][0])
        self.assertIn("No current facts.", messages[-1]["content"][-1]["text"])
        with claude(answer("Soup.", [("remember", {"about": "pip", "fact": "likes soup"})])):
            await j.on_message(self.discord.say("diary", "pip", "I like soup"))
        click = self.nudge_interaction()
        await draft["view"].send.callback(click)
        self.assertIn("again", click.edit_original_response.await_args.kwargs["content"])
        self.assertEqual(self.discord.channels["bot-spam"].messages()[-1].content, "Hi.")
        self.assertEqual([f["fact"] for f in rh.memory("400")["facts"]], ["likes soup"])

    async def test_empty_channel_wordless_turn_and_expired_preview_never_post(self):
        empty, api = await self.nudge()
        self.assertNotIn("view", empty)
        api.assert_not_awaited()
        channel = self.discord.channels["bot-spam"]
        message = self.discord.post(channel, "pie for dinner", SimpleNamespace(id=501, bot=False, display_name="fern"))
        await j.on_message(message)
        silent, _ = await self.nudge(answer(calls=[("react", {"emoji": "🥧"})]), answer())
        self.assertNotIn("view", silent)
        draft, _ = await self.nudge(answer("Good plan."))
        view = draft["view"]
        view.stop()  # discord.py stops the view before running on_timeout
        await view.on_timeout()
        self.assertTrue(view.is_finished())
        self.assertIsNone(view.original.edit_original_response.await_args.kwargs["view"])
        await view.send.callback(self.nudge_interaction())
        self.assertEqual(channel.messages(), [message])
        self.assertFalse(self.discord.reactions)
        self.assertEqual([e["type"] for e in rh.log_for(channel).events], ["message"])
        silent, expired = self.traces()
        self.assertAlmostEqual(silent["cost"], 2 * TURN)
        self.assertAlmostEqual(expired["cost"], TURN)

    async def conversation(self):
        # pip asks and Rocky answers: plainly, after a tool round trip, after a secret note and a look at the bar, and
        # at length; then a status, and out of credit. Each message pip sent, with what the bot posted in answer, and
        # the status.
        said = [await self.message("which rock is best", answer(  # the first, so nothing to read
                    "Granite. Strong, strong, strong.", [("react", {"emoji": "🪨"})], uncached=10, cached=0, written=8990)),
                await self.message("my cat is called biscuit", answer(
                    calls=[("remember", {"about": "pip", "fact": "has a cat called Biscuit"})]),
                    answer("Biscuit. Good name."))]
        said.append(await self.message("pick a number, and is the bar open?", answer(
            "Seven! Bar open!", [("note", {"text": "picked 7"}), ("bar", {})],  # written before it knew
            thinking=[("seven, they said", "synthetic-signature")]),
            answer("Rocky pick number. Secret. Bar closed until four, sad sad sad.")))
        self.bar_sent = self.sent
        said.append(await self.message(f"tell me everything about granite. {LONG}", answer(LONG)))
        self.after_bar_sent = self.sent
        j.heard = True
        with claude(answer(STATUS)):
            await j.update_status.coro()
        said.append(await self.message("and basalt?", OUT_OF_CREDIT))
        said.append(await self.message("hello?", OUT_OF_CREDIT))  # still out: no request
        status, = self.discord.channels["diary"].messages()
        return [(m, self.discord.answer(m)) for m in said], status

    async def test_a_message_to_rocky_is_answered_and_logged(self):
        answered, status = await self.conversation()
        ((plain, plain_reply), (remembered, remembered_reply), (secret, secret_reply), (long, parts), (ran_out, gif),
         (broke, gif_again)) = answered

        # Each answer is a reply to the message, the long one in two parts, with what Rocky did under it
        self.assertEqual([m.content for m in plain_reply], ["Granite. Strong, strong, strong."])
        self.assertEqual(self.discord.reactions, [(plain.id, "🪨")])
        self.assertEqual([m.content for m in remembered_reply],
                         ["Biscuit. Good name.\n-# 🧠 remembered: pip has a cat called Biscuit"])
        # under the message it wrote once it had seen what the bar said, with its note shown as made, but not what's in it
        self.assertEqual([m.content for m in secret_reply],
                         ["Rocky pick number. Secret. Bar closed until four, sad sad sad.\n-# 📝 made a note\n"
                          "-# 🍺 checked the bar"])
        self.assertFalse(any("picked 7" in m.content or "Seven" in m.content for m in self.discord.messages.values()))
        self.assertEqual([m.reference and m.reference.message_id for m in parts], [long.id, None])
        self.assertEqual(" ".join(m.content for m in parts), LONG)
        self.assertTrue(all(len(m) == 1 and m[0].content in j.NO_MONEY for m in (gif, gif_again)))
        self.assertEqual(status.content, STATUS)

        # logs/ has a line for each, with what it cost, every request, and the ids of what was posted
        lines = self.traces()
        self.assertEqual([t.get("message_id") for t in lines],
                         [plain.id, remembered.id, secret.id, long.id, None, ran_out.id, broke.id])
        turns = {t.get("message_id"): t for t in lines}
        cold = (10 * 2 + 8990 * 4 + 20 * 10) / 1e6  # the first: all of it written to the cache, for an hour
        for m, posted, requests, cost in ((plain, plain_reply, 1, cold), (remembered, remembered_reply, 2, 2 * TURN),
                                          (secret, secret_reply, 2, 2 * TURN), (long, parts, 1, TURN)):
            t = turns[m.id]
            self.assertEqual((t["llm_model"], t["requests"], t["reply_id"]), (j.LLM_MODEL, requests, posted[0].id))
            self.assertAlmostEqual(t["cost"], cost)
            self.assertEqual([(c["purpose"], c["status"]) for c in t["api_calls"]], [("reply", 200)] * requests)
        self.assertEqual(turns[long.id]["reply_ids"], [m.id for m in parts])
        self.assertEqual(turns[plain.id]["reaction"], "🪨")
        self.assertEqual((lines[4]["status_id"], lines[4]["api_calls"][0]["purpose"]), (status.id, "status"))
        self.assertEqual([c["status"] for c in turns[ran_out.id]["api_calls"]], [402])
        self.assertNotIn("api_calls", turns[broke.id])
        self.assertEqual((turns[ran_out.id]["reply_id"], turns[broke.id]["reply_id"]), (gif[0].id, gif_again[0].id))

        # Its thinking is kept natively and goes back unaltered, first in its turn, in the request after its calls
        # — and not in the next turn's
        rh.flush()
        saved = json.loads((rh.LOG_DIR / f"{plain.channel.id}.json").read_text())
        thought, = [e for e in saved["events"] if e.get("reasoning")]
        self.assertEqual(thought["reasoning"], [{"type": "thinking", "thinking": "seven, they said",
                                                 "signature": "synthetic-signature"}])
        first, follow_up = self.bar_sent
        thinking = lambda request: [(i, b) for m in request["messages"] if m["role"] == "assistant"
                                    for i, b in enumerate(m["content"]) if b["type"] == "thinking"]
        self.assertEqual(thinking(first), [])
        self.assertEqual(thinking(follow_up), [(0, {"type": "thinking", "thinking": "seven, they said",
                                                    "signature": "synthetic-signature"})])
        self.assertEqual(follow_up["thinking"], {"type": "adaptive", "display": "summarized"})
        self.assertEqual(follow_up["output_config"], {"effort": "low"})
        results = follow_up["messages"][-1]["content"]  # both calls' results, in one message
        self.assertEqual([(b["type"], b["tool_use_id"]) for b in results], [("tool_result", "toolu_0"), ("tool_result", "toolu_1")])
        self.assertEqual(thinking(self.after_bar_sent[0]), [])

        # Rocky's log of the channel has the conversation, each of its messages by the id it was posted with
        rh.flush()
        saved = json.loads((rh.LOG_DIR / f"{plain.channel.id}.json").read_text())
        self.assertEqual([(e["type"], e["text"]) for e in saved["events"] if e["type"] in ("message", "rocky") and e["text"]],
                         [("message", "@Rocky which rock is best"), ("rocky", "Granite. Strong, strong, strong."),
                          ("message", "@Rocky my cat is called biscuit"), ("rocky", "Biscuit. Good name."),
                          ("message", "@Rocky pick a number, and is the bar open?"),
                          ("rocky", "Rocky pick number. Secret. Bar closed until four, sad sad sad."),
                          ("message", f"@Rocky tell me everything about granite. {LONG}"), ("rocky", LONG),
                          ("message", "@Rocky and basalt?"), ("message", "@Rocky hello?")])
        self.assertEqual({int(k) for k, v in saved["ids"].items() if v == "you"},
                         {m.id for m in plain_reply + remembered_reply + secret_reply + parts})
        self.assertEqual(rh.logs[long.channel.id].rocky_text(parts[1].id), LONG)  # a reaction to either part is to it
        self.assertEqual(rh.memory("400")["facts"][0]["fact"], "has a cat called Biscuit")

        # After a reaction it sees that it reacted, and can say something too, or nothing. A turn that only reacts is
        # saved too, though nothing in the channel changes after it, so a restart then keeps it — without the empty
        # response that ended it
        async def thinking():  # longer than SAVE_AFTER: the message's own save is written meanwhile
            rh.flush()
            return answer(calls=[("react", {"emoji": "🗿"})])
        j.has_credit = True
        nod = await self.message("granite forever", thinking(), answer())
        self.assertEqual((self.discord.answer(nod), self.discord.reactions[-1]), ([], (nod.id, "🗿")))
        self.assertEqual(self.sent[1]["messages"][-1]["content"],
                         [{"type": "tool_result", "tool_use_id": "toolu_0", "content": "Reacted."}])
        rh.flush()  # what a restart writes
        saved = json.loads((rh.LOG_DIR / f"{nod.channel.id}.json").read_text())
        self.assertEqual([(e["type"], e.get("text")) for e in saved["events"][-3:]],
                         [("message", "@Rocky granite forever"), ("rocky", ""), ("result", None)])
        self.assertEqual(saved["asked"], rh.logs[nod.channel.id].asked.isoformat())
        asked = await self.message("granite or basalt?", answer(calls=[("react", {"emoji": "🤔"})]),
                                   answer("Granite. Basalt too dark, dark, dark."))
        self.assertEqual(([m.content for m in self.discord.answer(asked)], self.discord.reactions[-1]),
                         (["Granite. Basalt too dark, dark, dark."], (asked.id, "🤔")))
        # the turn before it reads as it ended, a reaction with nothing said
        react, result, message = self.sent[0]["messages"][-3:]
        self.assertEqual(([b["type"] for b in react["content"]], result["content"][0]["content"], message["role"]),
                         (["tool_use"], "Reacted.", "user"))

        # A log started afresh reads the channel back from Discord: Rocky's replies come back as it wrote them, and
        # the lines under them don't, so it never reads them as its own words
        rh.logs.clear()
        (rh.LOG_DIR / f"{plain.channel.id}.json").unlink()
        j.synced_channels.clear()
        j.has_credit = True
        with claude(answer("Rocky not say.")) as api:
            await j.on_message(self.discord.say("bot-spam", "pip", "what did you pick?"))
        sent = json.dumps(api.call_args.kwargs["messages"], ensure_ascii=False)
        self.assertIn("Biscuit. Good name.", sent)
        self.assertIn("Rocky pick number. Secret. Bar closed until four, sad sad sad.", sent)
        self.assertNotIn("-#", sent)

    async def test_rocky_thinks_back_to_the_book_and_answers_in_his_own_words(self):
        # Without the book he can't think back, and nothing he's told mentions it
        with claude(answer("Rocky not know.")) as api:
            await j.on_message(self.discord.say("bot-spam", "pip", "how old is the lighthouse?"))
        self.assertNotIn("think_back", json.dumps(api.call_args.kwargs))

        (self.here / "book.txt").write_text(STORY)
        rocky_book.build(self.here / "book.txt", rocky_book.INDEX_PATH)
        with claude(answer("Very old!", [("think_back", {"what": "how old the lighthouse is"})]),
                    answer("Three hundred years. Older than me, almost.")) as api:
            asked = self.discord.say("bot-spam", "pip", "how old is the lighthouse really?")
            await j.on_message(asked)
        first, second = (c.kwargs for c in api.call_args_list)
        self.assertIn("think_back", [t["name"] for t in first["tools"]])
        self.assertIn("- think_back:", first["system"][0]["text"])
        # The passages reach him in the request after his call, and what he guessed before them isn't posted
        message = second["messages"][-1]
        told = message["content"][-1]
        self.assertEqual((message["role"], told["type"], told["tool_use_id"]), ("user", "tool_result", "toolu_0"))
        self.assertTrue(told["content"].startswith(rh.BOOK_HEAD))
        self.assertIn("three hundred years old", told["content"])
        self.assertNotIn("For the gulls", told["content"])  # the book ends where the story does
        [reply] = self.discord.answer(asked)
        self.assertEqual(reply.content, "Three hundred years. Older than me, almost.\n-# 📖 checked the book")

        # Context is posted in Discord: it shows that he thought back, but never the book's words
        context = []
        await j.context_action.callback(self.discord.interaction(reply, context), reply)
        shown = json.dumps([(text, embed, {k: v.decode() for k, v in files.items()}) for text, embed, files in context],
                           ensure_ascii=False)
        self.assertIn("1 passage from the book, not shown", shown)
        self.assertNotIn("lighthouse on Gull Point", shown)

        # His log read back from Discord after a restart has his reply, and not the line under it
        rh.flush()
        rh.logs.clear()
        (rh.LOG_DIR / f"{asked.channel.id}.json").unlink()
        j.synced_channels.clear()
        with claude(answer("Pinch.")) as api:
            await j.on_message(self.discord.say("bot-spam", "pip", "who mends the nets?"))
        sent = json.dumps(api.call_args.kwargs["messages"], ensure_ascii=False)
        self.assertIn("Three hundred years. Older than me, almost.", sent)
        self.assertNotIn("📖", sent)

        # A book he can't read fails the call, not the turn: he's told, and says so himself
        rocky_book.INDEX_PATH.write_text('{"passages": "not a list"}')
        with claude(answer(calls=[("think_back", {"what": "the storm"})]),
                    answer("Rocky not remember storm now.")) as api:
            asked = self.discord.say("bot-spam", "pip", "what happened in the storm?")
            await j.on_message(asked)
        self.assertEqual(api.call_args.kwargs["messages"][-1]["content"][-1]["content"], "You can't remember that right now.")
        self.assertEqual([m.content for m in self.discord.answer(asked)],
                         ["Rocky not remember storm now.\n-# 📖 couldn't check the book"])

    async def test_the_actions_explain_what_was_posted(self):
        answered, status = await self.conversation()
        (plain, [reply]), (_, [with_actions]), (_, [secret]), (_, [first, second]), (_, [gif]), (_, [gif_again]) = answered
        targets = {"plain reply": reply, "message that woke it": plain, "reply with action lines": with_actions,
                   "reply after a note and the bar": secret,
                   "long reply's first part": first, "its second part": second, "status": status,
                   "out-of-credit gif": gif, "gif while still out of credit": gif_again}
        answers = {}  # (Context, Stats, Diagnostics) for each: (text, embed, attached files)
        for name, target in targets.items():
            answers[name] = []
            for action in (j.context_action, j.stats_action, j.diagnostics_action):
                await action.callback(self.discord.interaction(target, answers[name]), target)

        def fields(name, action):
            return {f["name"]: f["value"] for f in answers[name][action][1].get("fields", [])}

        # Only Context on a gif sent without asking Rocky has nothing to show: it had no transcript
        self.assertEqual({name: [text for text, _, _ in sent if text] for name, sent in answers.items()},
                         {name: ["Nothing logged for that"] if name == "gif while still out of credit" else []
                          for name in targets})

        # Context: the request as it was built, a block per message. What came before is only said, with the system
        # prompt and memories by their size; this turn's messages are in full
        def context(name):
            text, embed, files = answers[name][0]
            labels = [line for line in embed["description"].splitlines() if line.startswith("**")]
            return embed, labels, files.get("context.txt", b"").decode()
        embed, labels, file = context("plain reply")
        self.assertRegex(labels[0], r"^\*\*system\*\* · [\d,]+ characters, not shown · cache breakpoint$")
        self.assertEqual(labels[1:], ["**user** · <memories>: 0 facts, not shown",
                                      "**user** · cache breakpoint", "**assistant**", "**↳ calls react**",
                                      "**tool** · react's result"])
        self.assertIn('woke_you="yes">@Rocky which rock is best</message>\n```', embed["description"])
        self.assertIn('```json\n{"emoji": "🪨"}\n```', embed["description"])
        self.assertEqual(file, "")  # all of it is there
        # The first request read nothing from the cache, and wrote it all for the next
        self.assertEqual(fields("plain reply", 0)["Input cache"].splitlines()[1], "0 read · 8,990 written · 10 uncached")
        self.assertEqual(fields("reply with action lines", 0)["Input cache"].splitlines()[1],
                         "8,000 read · 0 written · 1,000 uncached")

        # A round trip: the call, its result, then what it said. A note shows it was made, never what it says, and
        # thinking only that there was some
        embed, labels, file = context("reply after a note and the bar")
        self.assertEqual(labels[2:], ["**7 earlier messages** · in context.txt", "**user** · cache breakpoint",
                                      "**assistant** · 1 thinking block, hidden", "**↳ calls note** · what it notes is secret",
                                      "**↳ calls bar**", "**tool** · note's result", "**tool** · bar's result", "**assistant**"])
        self.assertTrue(embed["description"].endswith(
            "**assistant**\n```\nRocky pick number. Secret. Bar closed until four, sad sad sad.\n```"))
        self.assertIn("my cat is called biscuit", file)  # the earlier messages, as labelled blocks
        self.assertIn("── tool · remember's result ──\nRemembered as [1].", file)
        for shown in (embed["description"], file):
            self.assertNotIn("picked 7", shown)
            self.assertNotIn("seven, they said", shown)
        # A turn too long to show whole has the middle of its longest blocks cut, and all of it attached
        embed, labels, file = context("long reply's first part")
        self.assertIn("characters cut, all in context.txt", embed["description"])
        self.assertLessEqual(len(embed["description"]), 4096)
        self.assertIn(LONG, file)
        # A status: what it was asked, with none of the chat, and what it wrote
        embed, labels, file = context("status")
        self.assertEqual([label.split(" · ")[0] for label in labels], ["**system**", "**user**", "**assistant**"])
        self.assertIn(STATUS, embed["description"])
        self.assertNotIn("my cat is called", embed["description"] + file)

        self.assertEqual(fields("plain reply", 1)["Model"], j.LLM_MODEL)
        self.assertEqual(answers["message that woke it"], answers["plain reply"])
        self.assertEqual(fields("reply with action lines", 1)["Total cost"], f"${2 * TURN:.6f} USD")
        self.assertIn("Rocky · 2 requests · paid through Anthropic", fields("reply with action lines", 2)["Write the reply"])
        self.assertNotIn("Billing", fields("reply with action lines", 2))  # all of it is Anthropic's, as the cost says
        self.assertEqual(answers["its second part"], answers["long reply's first part"])
        self.assertIn("Rocky · 1 request", fields("status", 2)["Write the status"])

        # Out of credit, no model wrote the gif, and Diagnostics names none
        for name in ("out-of-credit gif", "gif while still out of credit"):
            self.assertEqual(fields(name, 1)["Model"], "None (out of credit)")
            self.assertNotIn("Model ID", fields(name, 2))
        self.assertIn("1 failed attempt", fields("out-of-credit gif", 2)["Write the reply"])
        for name in ("plain reply", "gif while still out of credit"):
            self.assertNotIn("footer", answers[name][2][1])  # nothing through OpenRouter

    async def test_a_refusal_posts_nothing_and_says_why_in_the_logs(self):
        with self.assertLogs(j.log, "WARNING") as logs:
            asked = await self.message("which rock is best", answer("Words it refused with.", refused="cyber"))
        self.assertEqual(self.discord.answer(asked), [])
        self.assertNotIn("Words it refused with", "".join(logs.output))
        t, = [json.loads(line) for path in j.LOG_DIR.glob("*.jsonl") for line in path.read_text().splitlines()]
        self.assertEqual((t["llm_refused"], t["requests"], t.get("reply")), ("cyber", 1, None))
        self.assertEqual(j.stopped_early(t["api_calls"][0]), "refusal")
        rh.flush()
        saved = json.loads((rh.LOG_DIR / f"{asked.channel.id}.json").read_text())
        self.assertEqual([e["type"] for e in saved["events"]], ["message"])  # nothing of it kept for later


if __name__ == "__main__":
    unittest.main()
