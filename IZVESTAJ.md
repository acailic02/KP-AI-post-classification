# Izveštaj: klasifikacija oglasa po grupama

Konačan model je ansambl šest malih Transformera. Na test skupu ima **accuracy 76,1%** i **macro F1 0,773**, a tačna grupa je među prva tri predloga u **92,2%** slučajeva.

Uputstvo za pokretanje je u [README.md](README.md), a ceo postupak sa kodom i izlazima u [main.ipynb](main.ipynb).

## Priprema podataka

Tabela `ml_dataset` ima 177.084 naziva, 40 grupa i 8 kategorija. Nazivi su kratki, prosečno oko 6 reči. Većina grupa ima više od 4.000 naziva, a najmanja, „Za molere“, 891:

![Broj naziva po grupi i kategoriji](images/raspodela.png)


- **Normalizacija:** mala slova, latinica bez kvačica, bez interpunkcije. Cifre ostaju, jer dimenzije i oznake modela nose informaciju.
- **Duplikati:** isti naziv u istoj grupi ostaje samo jednom.
- **Podela:** udeo grupa je isti u sva tri skupa. Nazivi sa istim rečima uvek idu u isti skup, i kada je redosled reči drugačiji. Za svaki naziv se napravi ključ od njegovih reči poređanih po abecedi, pa se dele ključevi, a ne sami nazivi. Tako model na testu ne vidi naziv koji je već učio.

Trening skup služi za učenje, val skup za izbor modela, a test skup je korišćen samo jednom, na kraju.

## Arhitektura

Osnova je encoder iz rada *Attention Is All You Need*. Self-attention omogućava da vektor svake reči zavisi od ostalih reči u nazivu, pa „ključ“ pored „moment“ i „ključ“ pored „cevi“ dobijaju različite vektore. Jedan Transformer izgleda ovako:

![Arhitektura jednog Transformera](images/dijagram_transformer.png)

Ansambl čini šest takvih modela. Razlikuju se samo po tome kako dele naziv na tokene, a konačna verovatnoća je prosek njihovih verovatnoća:

![Ansambl šest Transformera](images/dijagram_ansambl.png)


Svi rečnici su napravljeni samo od trening naziva. Svaki `.pt` fajl sadrži težine modela i njegov tokenizer. Ansambl ukupno ima 26,7 miliona parametara.

## Trening

Svaki od šest modela se trenira u dva koraka:

1. **MLM pre-trening, 15 epoha.** Sakrije se 15% tokena i model ih pogađa na osnovu ostatka naziva. Grupe se ne koriste.
2. **Učenje grupa, najviše 15 epoha.** Optimizator je AdamW, a loss cross-entropy. Regularizacija: dropout 0,2, sakrivanje 20% tokena, weight decay 0,01, label smoothing 0,1 i rano zaustavljanje po macro F1 na val skupu.

![Tok treninga modela transformer_1](images/trening.png)

## Metrike

- **Accuracy** je udeo tačno pogođenih oglasa.
- **Precision** kaže koliko je predviđanja neke grupe tačno, **recall** koliko je oglasa te grupe pronađeno, a **F1** ih spaja u jednu ocenu.
- **Macro F1** je prosek F1 ocena svih 40 grupa. Svaka grupa vredi isto, pa se po ovoj meri bira model.
- **Top-3** je udeo oglasa kod kojih je tačna grupa među prva tri predloga.

Rezultati za svaku grupu su u poslednjem poglavlju notebook-a.

## Kako je izabran model

Polazna ideja je bila da srodni alati često imaju slične nazive, a pripadaju različitim grupama. Zato nije dovoljno gledati samo koje se reči javljaju, već i u kakvom su odnosu. Transformer je izabran jer kroz self-attention uči upravo te semantičke odnose između reči. Kao baseline je uzet TF-IDF sa logističkom regresijom, koji gleda samo koje se reči i delovi reči javljaju u nazivu.

Kako se transformer nije odvojio od baseline-a ni posle 30 isprobanih kombinacija hiperparametara, a ni podešavanje TF-IDF-a nije donelo veći pomak odlučio sam da probam ansambl. Isprobana su oba: ansambl TF-IDF modela je ostao na nivou jednog TF-IDF-a, a ansambl Transformera je bio nešto bolji, pa je on izabran.

Modeli su poređeni po macro F1 na val skupu:

| Pristup | Accuracy | Macro F1 |
|---|---|---|
| Obična neuronska mreža | 73,5% | 0,747 |
| Transformer bez MLM-a | 73,8% | 0,750 |
| Prvo kategorija, pa grupa | 73,8% | 0,751 |
| Transformer sa MLM-om | 74,3% | 0,755 |
| Najbolji Transformer iz pretrage (30 proba) | 74,4% | 0,755 |
| TF-IDF + logistička regresija | 74,9% | 0,762 |
| Ansambl TF-IDF modela | 74,9% | 0,763 |
| **Ansambl 6 malih Transformera** | **75,9%** | **0,770** |
| Ansambl 5 velikih Transformera | 76,0% | 0,772 |

- **MLM pre-trening** je doneo oko pola poena, pa ga koriste svi dalji modeli.
- **Pretraga hiperparametara** nije donela jasnog pobednika: prvih pet modela se razlikuje za manje od 0,002 F1. Veći Transformer nije bolji od manjeg.
- **Ansambl** je doneo najveći dobitak. Svaki član drugačije deli naziv na tokene, pa greše na različitim nazivima, a prosek poništava deo grešaka. Posle šestog člana dobitka više nema.
- **Mali ansambl** je izabran umesto velikog jer je razlika u granicama slučajnosti, a ima znatno manje parametara.

![Broj modela u ansamblu](images/ansambl.png)

Izabrani model je na kraju jednom proveren na **test skupu**:

| Model | Accuracy | Macro precision | Macro recall | Macro F1 |
|---|---|---|---|---|
| Jedan Transformer iz pretrage | 74,4% | 0,753 | 0,763 | 0,756 |
| TF-IDF + logistička regresija | 75,0% | 0,766 | 0,766 | 0,765 |
| **Ansambl 6 malih Transformera** | **76,1%** | **0,771** | **0,778** | **0,773** |

TF-IDF nije neuronska mreža i služi samo za poređenje. Blizu je jer u kratkim nazivima same reči nose najveći deo informacije.

Obična mreža, ansambl TF-IDF modela i ansambl velikih Transformera isprobani su usput i nisu u notebook-u.

## Zašto model overfituje

Najbolji pojedinačni Transformer ima accuracy 84% na treningu i 74% na val skupu. TF-IDF ima sličnu razliku (88% i 74%), a ima je i 24 puta manji Transformer (85% i 74%). Uzrok zato nije arhitektura ni veličina modela, već podaci.

Nazivi su kratki, a grupe veoma srodne, što se vidi i iz matrice konfuzije:

![Matrica konfuzije na test skupu](images/matrica_konfuzije.png)

Model retko meša nepovezane grupe. Najčešće meša one koje su i po značenju bliske:

- „Merni uređaji“ i „Za merenje“
- „Alati i oprema“ i „Poljoprivredni alati i oprema“
- „Alati za zavarivanje“ i njihovi „Delovi i oprema“
- električne alate i „Delovi i oprema“

Najslabije su opšte grupe, kao što su „Ostalo“ i „Ručni alat | Ostalo“, jer u njih može da spada skoro svaki alat. Grupe sa jasnim rečnikom, kao što su koferi za alat i motorne testere, model skoro uvek pogađa.

Zaključak je da model nema dovoljno jasnih primera po kojima bi razlikovao srodne grupe. Deo naziva zato nauči napamet, što na novim nazivima ne pomaže.

Overfitting je ublažen dropout-om, sakrivanjem 20% tokena tokom učenja grupa, weight decay-om, label smoothing-om i ranim zaustavljanjem. Nije uklonjen, jer je uzrok u podacima.

## Ideje za poboljšanje

Za sledeće ideje nije bilo vremena da se isprobaju, ali bi verovatno doprinele boljoj tačnosti:

- **Dodatne kolone.** Cena bi mogla da pomogne kod srodnih grupa, na primer da se razlikuje alat od delova za njega. Mogle bi da se koriste i slike oglasa, uz dodatnu konvolutivnu mrežu.
- **Pretrenirani jezički model.** Veći LLM već poznaje jezik i mnoge proizvode, pa bi na našem skupu bio samo fine-tunovan. Ovde nije korišćen jer zadatak traži sopstvenu mrežu.
- **RAG sistem.** Pre klasifikacije bi se na internetu potražio proizvod iz naziva, a model bi grupu birao na osnovu naziva i pronađenih podataka. To bi najviše pomoglo kod naziva koji sadrže samo marku i oznaku modela. Mana je sporija predikcija.
- **Težinsko glasanje u ansamblu.** Svaki Transformer bi dao tri glasa različite težine, za svoja prva tri predloga, umesto da se računa prosek verovatnoća. Ideja polazi od toga da je tačna grupa među prva tri predloga ansambla u 92,2% slučajeva.
