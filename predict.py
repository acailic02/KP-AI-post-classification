import sys
from pathlib import Path

import torch
from tokenizers import Tokenizer

from models.Transformer import TransformerClassifier, TransformerEncoder
from utils.preprocessing import normalize_title, titles_to_indices


def load_model(path):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    config = saved["config"]
    encoder = TransformerEncoder(config["vocab_size"], config["d_model"], config["num_heads"],
                                 config["num_layers"], config["dropout"], saved["max_len"])
    model = TransformerClassifier(encoder, len(saved["classes"]))
    model.load_state_dict(saved["state_dict"])
    model.eval()
    return model, Tokenizer.from_str(saved["tokenizer"]), saved["classes"], saved["max_len"]


def predict_titles(titles, top=3, folder="saved_model/ansambl"):
    titles = [normalize_title(title) for title in titles]
    paths = sorted(Path(folder).glob("*.pt"))
    probabilities = 0
    for path in paths:
        model, tokenizer, classes, max_len = load_model(path)
        with torch.no_grad():
            outputs = model(titles_to_indices(titles, tokenizer, max_len))
        probabilities = probabilities + torch.softmax(outputs, dim=1) / len(paths)
    values, indices = probabilities.topk(top, dim=1)
    return [[(classes[i], p) for i, p in zip(row_indices, row_values)]
            for row_indices, row_values in zip(indices.tolist(), values.tolist())]


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    titles = sys.argv[1:] or [input("Naziv oglasa: ")]
    for title, predictions in zip(titles, predict_titles(titles)):
        print(title)
        if not normalize_title(title):
            print("  naziv nema nijednu reč")
            continue
        for group, probability in predictions:
            print(f"  {probability:6.1%}  {group}")
