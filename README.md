# Klasifikacija oglasa po grupama

Neuronska mreža koja iz **naziva oglasa** predviđa jednu od **40 grupa**. Model je ansambl šest malih Transformera, napisanih u PyTorch-u i treniranih od nule na tabeli `ml_dataset`, bez pretreniranih modela.

Na test skupu: accuracy **76,1%**, macro F1 **0,773**, a tačna grupa je među prva tri predloga u **92,2%** slučajeva.

- [IZVESTAJ.md](IZVESTAJ.md): priprema podataka, arhitektura, trening, metrike, rezultati i izbor modela
- [main.ipynb](main.ipynb): ceo postupak, sa izlazima i grafikonima

## Pokretanje

Istrenirani modeli su u folderu `saved_model/ansambl/`.

Komande su za PowerShell, iz korena projekta. Rađeno je na Python-u 3.14.

```powershell
python -m venv .venv
```

```powershell
.\.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cu128
```

Za računar bez NVIDIA kartice, umesto prethodne komande:

```powershell
.\.venv\Scripts\python.exe -m pip install torch
```

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

```powershell
.\.venv\Scripts\python.exe predict.py "Makita ugaona brusilica 125mm" "maska za varenje"
```

Za svaki naziv se ispisuju tri najverovatnije grupe:

```text
Makita ugaona brusilica 125mm
   84.6%  Električne brusilice
    2.4%  Aku alati
    1.7%  Električni
maska za varenje
   67.5%  Alati za zavarivanje | Delovi i oprema
   15.8%  HTZ oprema
    7.2%  Alati za zavarivanje
```

## Trening od početka

1. Kopirati `.env.example` u `.env` i upisati pristupne parametre baze. Fajl `.env` ne ide u git.
2. Preuzeti podatke (baza se samo čita):

```powershell
.\.venv\Scripts\python.exe utils\export_data.py
```

3. Otvoriti notebook i pokrenuti ćelije redom:

```powershell
.\.venv\Scripts\jupyter.exe notebook main.ipynb
```


## Struktura

| | |
|---|---|
| `main.ipynb` | podaci, trening, pretraga, konačan model i evaluacija |
| `models/Transformer.py` | encoder, klasifikator i MLM model |
| `utils/preprocessing.py` | normalizacija naziva, podela podataka, tokenizeri |
| `utils/training.py` | MLM pre-trening, trening i metrike |
| `utils/export_data.py` | izvoz tabele iz MySQL baze |
| `predict.py` | predikcija za nove nazive |
| `saved_model/ansambl/` | šest istreniranih Transformera koji zajedno čine ansambl |
| `images/` | grafikoni |
