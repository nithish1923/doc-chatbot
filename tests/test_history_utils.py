import unittest

from history_utils import to_langchain_history


class ChatHistoryTests(unittest.TestCase):
    def test_timestamped_turns_become_two_item_pairs(self):
        history = [
            ("user", "What is the deductible?", "10:00 AM"),
            ("assistant", "The deductible is $500.", "10:00 AM"),
            ("user", "And the limit?", "10:01 AM"),
        ]
        self.assertEqual(
            to_langchain_history(history),
            [("What is the deductible?", "The deductible is $500.")],
        )

    def test_summary_is_preserved_as_context(self):
        history = [("assistant", "Earlier discussion summary.", "10:00 AM")]
        self.assertEqual(
            to_langchain_history(history),
            [("Conversation summary", "Earlier discussion summary.")],
        )

    def test_ignores_unfinished_user_turn(self):
        history = [("user", "Unanswered question", "10:00 AM")]
        self.assertEqual(to_langchain_history(history), [])


if __name__ == "__main__":
    unittest.main()
