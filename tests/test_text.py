"""test_text.py - tokeniser, vocabulary and encoding (adapted from Ian's tests/test_models.py, VocabularyTests)."""
import unittest

import pandas as pd

from helpers import nb


def tweets(rows):
    return pd.DataFrame(rows, columns=["tweet_id", "tweet_text"])


class TokeniserTests(unittest.TestCase):
    def test_links_user_names_case_and_punctuation(self):
        tokens = nb["tokenize"]("@Alice HELP needed https://t.co/abc &amp; rescue!")
        self.assertEqual(tokens, ["<user>", "help", "needed", "<url>", "rescue"])


class VocabularyTests(unittest.TestCase):
    def test_minimum_frequency_counts_each_tweet_once(self):
        train = tweets([("1", "flood rescue"), ("2", "flood help"), ("3", "rescue"),
                        ("4", "storm"), ("4", "storm")])   # tweet 4 appears twice (two images)
        vocab = nb["build_vocab"](train)
        self.assertIn("flood", vocab)      # in 2 tweets
        self.assertIn("rescue", vocab)     # in 2 tweets
        self.assertNotIn("help", vocab)    # in 1 tweet
        self.assertNotIn("storm", vocab)   # 2 rows but only 1 tweet
        self.assertEqual(vocab["<pad>"], 0)
        self.assertEqual(vocab["<unk>"], 1)

    def test_vocabulary_is_deterministic(self):
        train = tweets([("1", "a b c"), ("2", "c b a"), ("3", "b c")])
        self.assertEqual(nb["build_vocab"](train), nb["build_vocab"](train))

    def test_unseen_words_are_unknown_and_padding_is_zero(self):
        vocab = nb["build_vocab"](tweets([("1", "flood"), ("2", "flood")]))
        ids = nb["encode"]("flood earthquake", vocab)
        self.assertEqual(ids[:3], [vocab["flood"], 1, 0])
        self.assertEqual(len(ids), nb["MAX_TOKENS"])

    def test_long_tweets_are_cut_at_the_token_limit(self):
        vocab = nb["build_vocab"](tweets([("1", "flood"), ("2", "flood")]))
        ids = nb["encode"]("flood " * 100, vocab)
        self.assertEqual(len(ids), nb["MAX_TOKENS"])
        self.assertNotIn(0, ids)


if __name__ == "__main__":
    unittest.main()
