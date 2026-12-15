"""Offline behavioral checks for LLM pricing, errors, and credit detection.

    uv run --with-requirements requirements.txt python -m unittest test_llm
"""

import unittest
from unittest.mock import patch

from fakes import answer, api_error, claude, patch_all, traced
import rocky_bot as j


async def said(text):
    response = await j.llm_message(messages=[{"role": "user", "content": text}])
    return j.text_in(response) if response else ""


class RequestAndCreditTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.trace = traced(self)
        patch_all(self, [(j, "has_credit", True), (j, "TIMEZONE", j.ZoneInfo("UTC"))])

    async def test_sonnet_prices_cache_reads_the_same_above_100k(self):
        for cached in (99_000, 120_000):
            with self.subTest(cached=cached), claude(answer("Is Biscuit.", uncached=0, cached=cached, output=0)) as api:
                t = traced(self)
                await said("cat?")
                self.assertEqual(api.call_args.kwargs["model"], "claude-sonnet-5-5")
                self.assertAlmostEqual(t["cost"], cached * .10 / 1e6)

    async def test_failed_or_cut_off_request_gives_nothing(self):
        with claude(api_error(400, "invalid_request_error", "Invalid `signature` in `thinking` block")) as api, \
                self.assertLogs(j.log, "WARNING"):
            self.assertEqual(await said("cat?"), "")
        self.assertEqual((self.trace["api_calls"][0]["status"], self.trace["requests"]), (400, 0))
        api.set_credit.assert_not_awaited()

        with claude(answer("Coffee first. Then", stop="max_tokens")), self.assertLogs(j.log, "WARNING"):
            self.assertEqual(await said("coffee?"), "")
        self.assertTrue(self.trace["llm_cut_off"])
        self.assertEqual(j.stopped_early(self.trace["api_calls"][-1]), "max_tokens")

    async def test_no_money_errors_and_credit_probe(self):
        for error in [api_error(402, "billing_error", "There's an issue with your billing."),
                      api_error(429, "rate_limit_error", "You have reached your API usage limits",
                                "enforced_spend_limit_reached"),
                      api_error(400, "invalid_request_error", "You have reached your specified API usage limits."),
                      api_error(400, "invalid_request_error", "Your credit balance is too low to access the Anthropic API.")]:
            with self.subTest(message=error.api_message):
                t = traced(self)
                with claude(error) as api:
                    self.assertEqual(await said("cat?"), "")
                api.set_credit.assert_awaited_once_with(False)
                self.assertEqual(t["error"], "out of credit")

        for reply, want in [(answer(stop="max_tokens", uncached=8, cached=0, output=0), True),
                            (api_error(402, "billing_error", "Billing issue."), False),
                            (api_error(529, "overloaded_error", "Overloaded"), None)]:
            with self.subTest(want=want), claude(reply) as api:
                self.assertEqual(await j.has_money(), want)
            self.assertEqual(api.call_args.kwargs["max_tokens"], 0)


if __name__ == "__main__":
    unittest.main()
