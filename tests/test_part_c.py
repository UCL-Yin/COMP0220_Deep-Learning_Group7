"""The Part C2 event split."""
import unittest

from helpers import nb


class EventSplitTests(unittest.TestCase):
    def test_events_are_disjoint_and_mexico_is_only_in_test(self):
        events = nb["C2_EVENTS"]
        all_events = events["train"] + events["dev"] + events["test"]
        self.assertEqual(len(all_events), len(set(all_events)))
        self.assertEqual(events["test"], ["mexico_earthquake"])
        self.assertEqual(events["dev"], ["california_wildfires"])

    def test_retweets_and_links_do_not_hide_copies(self):
        comparable = nb["comparable_text"]
        self.assertEqual(comparable("RT @user: Help NOW https://t.co/x"), comparable("help now"))


if __name__ == "__main__":
    unittest.main()
