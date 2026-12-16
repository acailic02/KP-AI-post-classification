import re

import torch
from sklearn.model_selection import train_test_split
from tokenizers import Tokenizer
from tokenizers.models import BPE, Unigram, WordLevel
from tokenizers.pre_tokenizers import Metaspace, WhitespaceSplit
from tokenizers.trainers import BpeTrainer, UnigramTrainer, WordLevelTrainer

PAD, UNK, MASK = 0, 1, 2
SPECIAL_TOKENS = ["<PAD>", "<UNK>", "<MASK>"]

CYRILLIC = {
    "а": "a", "б": "b", "в": "v", "г": "g", "д": "d", "ђ": "dj", "е": "e", "ж": "z", "з": "z", "и": "i",
    "ј": "j", "к": "k", "л": "l", "љ": "lj", "м": "m", "н": "n", "њ": "nj", "о": "o", "п": "p", "р": "r",
    "с": "s", "т": "t", "ћ": "c", "у": "u", "ф": "f", "х": "h", "ц": "c", "ч": "c", "џ": "dz", "ш": "s",
}
DIACRITICS = {"č": "c", "ć": "c", "š": "s", "ž": "z", "đ": "dj"}
LETTERS = str.maketrans({**CYRILLIC, **DIACRITICS})


def normalize_title(title):
    title = title.lower().translate(LETTERS)
    title = re.sub(r"(\d),(\d)", r"\1.\2", title)
    title = re.sub(r"[^a-z0-9./]", " ", title)
    title = re.sub(r"(?<!\d)[./]|[./](?!\d)", " ", title)
    return " ".join(title.split())


def clean_data(df):
    df = df.copy()
    df["title"] = df["name"].apply(normalize_title)
    df = df[df["title"] != ""]
    return df.drop_duplicates(subset=["title", "group_name"]).reset_index(drop=True)


def split_data(df, seed=42):
    key = df["title"].apply(lambda title: " ".join(sorted(set(title.split()))))
    unique = df.assign(key=key).drop_duplicates("key")

    train, rest = train_test_split(unique, test_size=0.2, stratify=unique["group_name"], random_state=seed)
    val, test = train_test_split(rest, test_size=0.5, stratify=rest["group_name"], random_state=seed)

    return df[key.isin(train["key"])], df[key.isin(val["key"])], df[key.isin(test["key"])]


def train_tokenizer(titles, vocab_size=8000):
    tokenizer = Tokenizer(BPE(unk_token="<UNK>", end_of_word_suffix="</w>"))
    tokenizer.pre_tokenizer = WhitespaceSplit()
    trainer = BpeTrainer(vocab_size=vocab_size, special_tokens=SPECIAL_TOKENS, end_of_word_suffix="</w>")
    tokenizer.train_from_iterator(titles, trainer)
    return tokenizer


def train_unigram_tokenizer(titles, vocab_size=8000):
    tokenizer = Tokenizer(Unigram())
    tokenizer.pre_tokenizer = Metaspace()
    trainer = UnigramTrainer(vocab_size=vocab_size, special_tokens=SPECIAL_TOKENS, unk_token="<UNK>")
    tokenizer.train_from_iterator(titles, trainer)
    return tokenizer


def train_word_tokenizer(titles, min_frequency=2):
    tokenizer = Tokenizer(WordLevel(unk_token="<UNK>"))
    tokenizer.pre_tokenizer = WhitespaceSplit()
    trainer = WordLevelTrainer(vocab_size=100_000, min_frequency=min_frequency, special_tokens=SPECIAL_TOKENS)
    tokenizer.train_from_iterator(titles, trainer)
    return tokenizer


def titles_to_indices(titles, tokenizer, max_len):
    indices = torch.full((len(titles), max_len), PAD, dtype=torch.long)
    for i, encoding in enumerate(tokenizer.encode_batch(list(titles))):
        ids = encoding.ids[:max_len]
        indices[i, :len(ids)] = torch.tensor(ids, dtype=torch.long)
    return indices
