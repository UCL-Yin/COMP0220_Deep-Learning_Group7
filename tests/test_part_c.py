"""test_part_c.py - the Part C2 event split and the Part C3 states, metrics and two-head model."""
import unittest

import numpy as np
import pandas as pd
import torch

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


class SeparateLabelTests(unittest.TestCase):
    def test_states_follow_the_text_and_image_labels(self):
        frame = pd.DataFrame({"label_text": ["not_informative", "not_informative", "informative", "informative"],
                              "label_image": ["not_informative", "informative", "not_informative", "informative"]})
        states = [nb["C3_STATE_NAMES"][s] for s in nb["state_index"](frame)]
        self.assertEqual(states, ["neither", "image_only", "text_only", "both"])

    def test_head_scores_and_joint_correctness_come_from_the_states(self):
        states = np.array([0, 1, 2, 3])
        predicted = np.array([0, 3, 2, 1])      # pair 2: text wrong; pair 4: text wrong
        metrics = nb["state_metrics"](states, predicted)
        self.assertEqual(metrics["joint_correct"], 0.5)
        self.assertEqual(metrics["image_head_macro_f1"], 1.0)
        self.assertLess(metrics["text_head_macro_f1"], 1.0)

    def make_model(self, model_class):
        torch.manual_seed(0)
        return model_class("cnn", 50, num_filters=20, use_image=True, num_classes=4, hidden_size=32, dropout=0.0)

    def test_two_heads_loss_is_the_sum_of_the_two_binary_losses(self):
        model = self.make_model(nb["TwoHeadClassifier"]).eval()
        tokens, images = torch.randint(1, 50, (6, nb["MAX_TOKENS"])), torch.randn(6, 512)
        states = torch.tensor([0, 1, 2, 3, 3, 1])
        logits = nb["CrisisClassifier"].forward(model, tokens, images)
        text_loss = torch.nn.functional.cross_entropy(logits[:, :2], states // 2)
        image_loss = torch.nn.functional.cross_entropy(logits[:, 2:], states % 2)
        joint_loss = torch.nn.functional.cross_entropy(model(tokens, images), states)
        self.assertTrue(torch.allclose(joint_loss, text_loss + image_loss, atol=1e-6))
        # and the state probabilities are the product of the two heads' probabilities
        probs = torch.softmax(model(tokens, images), dim=1)
        product = torch.softmax(logits[:, :2], 1)[:, :, None] * torch.softmax(logits[:, 2:], 1)[:, None, :]
        self.assertTrue(torch.allclose(probs, product.flatten(1), atol=1e-6))

    def test_two_heads_and_four_class_head_start_from_the_same_weights(self):
        two_heads, four_class = self.make_model(nb["TwoHeadClassifier"]), self.make_model(nb["CrisisClassifier"])
        for x, y in zip(two_heads.parameters(), four_class.parameters()):
            self.assertTrue(torch.equal(x, y))

    def test_ids_name_the_target_and_the_output(self):
        nb["PART"].update({"c3_text": "C3", "c3_image": "C3", "c3_state": "C3"})
        config = {"model": "fusion_cnn", "lr": 0.003, "dropout": 0.1, "hidden": 512, "text_size": 50, "loss": "ce"}
        ids = [nb["make_experiment_id"]({**config, "task": task}, 0, "final") for task in ["c3_text", "c3_image", "c3_state"]]
        ids.append(nb["make_experiment_id"]({**config, "task": "c3_state", "output": "two_heads"}, 0, "final"))
        self.assertEqual(len(set(ids)), 4)
        self.assertTrue(ids[0].startswith("C3-text_final_fusion_cnn_lr"))
        self.assertIn("fusion_cnn_2heads_lr", ids[3])
        # IDs of earlier parts are unchanged, so their saved results are reused
        self.assertEqual(nb["make_experiment_id"]({**config, "task": "informative"}, 0, "final"),
                         "A_final_fusion_cnn_lr0.003_do0.1_h512_t50_d128_ce_s0")


if __name__ == "__main__":
    unittest.main()
