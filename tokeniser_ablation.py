"""Tokeniser ablation: does the choice of tokeniser change text-only TextCNN results?

Three tokenisers are compared. Everything else stays the same: the selected TextCNN settings,
the vocabulary rule (MIN_FREQ), the 64-token limit, the training budget and seeds 0, 1, 2.

  current - the notebook's tokeniser: words, numbers and apostrophes; all punctuation dropped
  ian     - Ian's tokeniser: words plus every punctuation mark and symbol
  hybrid  - repairs garbled characters, keeps "!" and "?", keeps numbers such as 7.1 whole,
            drops other punctuation and stray single letters

Models are compared on validation macro-F1 only (the test set is not used to choose a tokeniser).
The 'current' results are the notebook's final text_cnn runs, which use exactly this setup.

The script reuses the notebook's own code (data, model, training loop and energy logger), so every
run here is also logged in results/experiment_log.csv.

Run it from the coursework folder after the notebook has been executed:
    python tokeniser_ablation.py
"""
import html
import json
import re

import numpy as np
import pandas as pd

from notebook_code import load_notebook_code


# ---------------------------------------------------------------------------
# 1. Load the notebook's code (data, model, training loop, energy logger)
# ---------------------------------------------------------------------------
nb = load_notebook_code()


# ---------------------------------------------------------------------------
# 2. The two alternative tokenisers
# ---------------------------------------------------------------------------
def ian_tokenize(text):
    """Ian's tokeniser (src/crisismmd/dataset.py): keeps every punctuation mark and symbol."""
    text = html.unescape(str(text)).lower()
    text = re.sub(r"https?://\S+|www\.\S+", " <url> ", text)
    text = re.sub(r"(?<!\w)@\w+", " <user> ", text)
    return re.findall(r"<url>|<user>|\w+(?:['’]\w+)*|[^\w\s]", text)


def repair_garbled_text(text):
    """Many tweets were saved with the wrong character encoding, e.g. "Weâ€™re" instead of "We’re".
    Re-encoding each word fixes this; a word that cannot be re-encoded is kept as it is."""
    words = []
    for word in text.split(" "):
        try:
            words.append(word.encode("cp1252").decode("utf-8"))
        except (UnicodeEncodeError, UnicodeDecodeError):
            words.append(word)
    return " ".join(words)


def hybrid_tokenize(text):
    """Words and numbers, plus "!" and "?"; other punctuation and stray single letters are dropped."""
    text = repair_garbled_text(str(text))
    text = html.unescape(text).lower()
    text = text.replace("’", "'")                                    # curly apostrophe -> straight
    text = re.sub(r"https?://\S+|www\.\S+", " <url> ", text)
    text = re.sub(r"(?<!\w)@\w+", " <user> ", text)

    # numbers such as 7.1 or 10,000 | words such as don't | runs of ! or ?
    pieces = re.findall(r"<url>|<user>|\d+(?:[.,]\d+)*|[a-z0-9]+(?:'[a-z]+)*|!+|\?+", text)

    tokens = []
    for piece in pieces:
        if piece.startswith("!"):
            tokens.append("!")                                     # "!!!" counts as one "!"
        elif piece.startswith("?"):
            tokens.append("?")
        elif len(piece) == 1 and piece.isalpha() and piece not in ("a", "i", "u"):
            continue                                               # stray letter, e.g. from an emoji
        else:
            tokens.append(piece)
    return tokens


TOKENISERS = {"current": nb["tokenize"], "ian": ian_tokenize, "hybrid": hybrid_tokenize}


# ---------------------------------------------------------------------------
# 3. Run the comparison
# ---------------------------------------------------------------------------
selected_text_cnn = {
    "informative": json.load(open("results/A_selected_configs.json"))["text_cnn"],
    "humanitarian": json.load(open("results/B_selected_configs.json"))["text_cnn"],
}
notebook_make_experiment_id = nb["make_experiment_id"]
results = []
vocabulary_stats = []

for name, tokenize in TOKENISERS.items():

    # run_experiment names its result files with make_experiment_id. For the new tokenisers we add
    # the tokeniser name, so these runs get their own IDs and files.
    def make_experiment_id_with_tokeniser(config, seed, run_type):
        return notebook_make_experiment_id(config, seed, run_type) + f"_tok-{name}"

    for task in nb["TASKS"]:
        part = nb["PART"][task]
        frames = nb["data"][task]["frames"]

        # Tokenise and build the vocabulary with this tokeniser (logged like every other run)
        prep_run = nb["start_run"](f"{part}_tokeniser_ablation_prep_{name}", part=part, task=task,
                                   run_type="exploratory", stage="development", model="-", scaling="data",
                                   purpose=f"additional analysis: tokeniser ablation ({name}), tokenise and build vocabulary")
        nb["tokenize"] = tokenize               # the notebook's build_vocab and encode use this function
        vocab = nb["build_vocab"](frames["train"])

        dev_tokens = []
        for tweet in frames["dev"]["tweet_text"]:
            dev_tokens += tokenize(tweet)[:nb["MAX_TOKENS"]]
        unknown_share = np.mean([token not in vocab for token in dev_tokens])
        vocabulary_stats.append({"part": part, "tokeniser": name, "vocab_size": len(vocab),
                                 "mean_tokens_per_tweet": frames["train"]["tweet_text"].map(lambda t: len(tokenize(t))).mean(),
                                 "dev_unknown_token_share": unknown_share})

        if name == "current":
            # Same setup as the notebook's final text_cnn runs: reuse their saved results
            run_type = "final"
            nb["make_experiment_id"] = notebook_make_experiment_id
        else:
            run_type = "exploratory"
            nb["make_experiment_id"] = make_experiment_id_with_tokeniser
            nb["data"][task]["vocab"] = vocab
            for split in nb["SPLITS"]:
                nb["data"][task][split] = nb["make_tensors"](frames[split], vocab, task)
        nb["end_run"](prep_run, notes=f"vocabulary of {len(vocab)} tokens")

        for seed in nb["FINAL_SEEDS"]:
            result = nb["run_experiment"](selected_text_cnn[task], seed, run_type,
                                          purpose=f"additional analysis: tokeniser ablation ({name})")
            results.append({"part": part, "tokeniser": name, "seed": seed,
                            "val_macro_f1": result["val_macro_f1"], "best_epoch": result["best_epoch"],
                            "train_time_s": result["train_time_s"], "experiment_id": result["experiment_id"]})

    nb["tokenize"] = TOKENISERS["current"]
    nb["make_experiment_id"] = notebook_make_experiment_id


# ---------------------------------------------------------------------------
# 4. Save and print the results
# ---------------------------------------------------------------------------
per_seed = pd.DataFrame(results)
per_seed.to_csv("results/tokeniser_ablation_per_seed.csv", index=False)

summary = per_seed.groupby(["part", "tokeniser"])["val_macro_f1"].agg(["mean", "std"])
summary = summary.join(pd.DataFrame(vocabulary_stats).set_index(["part", "tokeniser"]))
summary.to_csv("results/tokeniser_ablation_summary.csv")
print(summary.round(4).to_string())
