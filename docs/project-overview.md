# Projekt kg-format-benchmark: zamysł, architektura, przepływ i zmiany względem `main`

Dokument opisuje cały projekt od strony funkcjonalnej: po co jest, z jakich modułów się składa, jak
płyną dane i jakie kroki wykonuje każda komenda. Nie opisuje klas ani funkcji. Druga część
([Zmiany względem `main`](#część-ii-zmiany-względem-main)) zestawia to, co przybyło na gałęzi
`lg/second-phase-extensions`.

Szczegóły techniczne są w innych plikach:

- [second-phase.md](second-phase.md) – druga faza w szczegółach i lista rzeczy niezweryfikowanych;
- [project-migration-from-poc.md](project-migration-from-poc.md) – przejście z proof of concept, lista poprawionych błędów;
- [hiddenpathqa-open-answer.md](hiddenpathqa-open-answer.md) – zamiana HiddenPathQA na pytania otwarte;
- [kg-embeddings.md](kg-embeddings.md) – embeddingi KG: jak działają, ograniczenia, propozycje;
- [results-2026-12-07-text-formats-nothink.md](results-2026-12-07-text-formats-nothink.md) i
  [results-2026-12-07-triple-order.md](results-2026-12-07-triple-order.md) – pierwsze wyniki.

---

# Część I: zamysł i działanie projektu

## 1. Pytanie badawcze

Metody łączące grafy wiedzy (KG) z LLM-ami przekazują modelowi fakty z grafu w jakiejś postaci:
listy trójek, zdań, JSON-a, RDF-a, wektorów. W publikacjach ten wybór traktuje się zwykle jako
neutralny szczegół implementacji i często w ogóle się go nie podaje. Projekt sprawdza, czy słusznie:

1. **Pomiar.** O ile zmienia się trafność odpowiedzi LLM-a, gdy te same fakty podamy w innej postaci?
2. **Konsekwencje.** Czy te różnice mogą zmienić porównania i rankingi metod KG-LLM w literaturze?

Pytania badawcze:

| | Pytanie | Stan |
| --- | --- | --- |
| RQ1 | Jak duży jest efekt formatu przy stałym podgrafie i czy jest taki sam dla różnych modeli i rozmiarów? | pierwszy pomiar zrobiony (wyniki z 2026-12-07) |
| RQ2 | Jak format oddziałuje z nazewnictwem encji, kolejnością trójek, rozmiarem podgrafu i szumem? | kolejność zmierzona (`triple_order`) |
| RQ3 | Czy przy równym budżecie treningowym prefiks z embeddingów KG wygrywa z dostrojonym tekstem? | warunek `kg_embedding` zaimplementowany, nietrenowany; brak porównania z tekstem |
| RQ4 | Czy opublikowane rankingi metod przetrwają zamianę formatu? | wstępne obserwacje w wynikach |
| RQ5 | Czy efekt jest inny dla encji popularnych i rzadkich? | nie rozpoczęte |

## 2. Zasada naczelna: zmienia się tylko reprezentacja

Dla każdego pytania budowany jest **jeden** podgraf: z ustalonym ziarnem, raz, zapisany na dysk.
Każdy format, model i warunek czyta dokładnie tę samą listę trójek. Zmienia się tylko sposób
zapisania faktów w prompcie. Wszystko inne jest wspólne dla wszystkich warunków:

- treść promptu poza blokiem faktów,
- instrukcja odpowiedzi,
- dekodowanie: zachłanne (greedy), ze stałym limitem tokenów,
- ocena odpowiedzi,
- data wpisywana przez szablon czatu, ustalona na sztywno.

Dlatego różnica w wyniku między dwoma warunkami wynika z reprezentacji, a nie z innego podgrafu,
innego promptu czy losowości.

Każdy przebieg ma też warunek odniesienia **`no_kg`**: model odpowiada bez żadnych faktów, z własnej
wiedzy. Podgrafy są typu **oracle**, czyli zawsze zawierają ścieżkę do odpowiedzi. Wyniki mierzą więc,
jak dobrze model **czyta** dany format, a nie jak dobrze działa wyszukiwanie faktów.

## 3. Pojęcia

| Pojęcie | Znaczenie |
| --- | --- |
| Trójka | `(podmiot, relacja, obiekt)`, np. `(Inception, directed by, Christopher Nolan)`. W ChronoQG może mieć czas obowiązywania (`from 1876 to 1878`). |
| Podgraf (subgraph) | trójki podane modelowi dla jednego pytania: **dowody** (ścieżka od encji z pytania do odpowiedzi) i **dystraktory** (sąsiednie lub losowe trójki), łącznie zwykle 40, przetasowane |
| Bezpieczny dystraktor | trójka, która nie ma tej samej pary `(podmiot, relacja)` ani `(relacja, obiekt)` co któryś dowód; w przeciwnym razie mogłaby wprowadzić drugą poprawną odpowiedź |
| Slice | stała, wylosowana z ziarnem próbka pytań benchmarku, każde z podgrafem; plik `data/slices/<benchmark>.jsonl` |
| Warunek (condition) | sposób podania faktów: `no_kg`, `edge_list`, `natural_language`, `json`, `turtle`, `kg_embedding` |
| Kolejność trójek | `as_built` (kolejność ze slice'a, przetasowana) lub `grouped_by_subject` (pogrupowana po podmiocie, jak w JSON i Turtle) |
| Thinking | tryb rozumowania modelu: model najpierw „myśli” tekstem, potem odpowiada; ocenia się tylko odpowiedź |
| Aliasy | inne nazwy poprawnej odpowiedzi z Wikidata (`USA` dla `United States`); dają drugi wynik obok ścisłego |
| Hits@1 | czy pierwsza podana odpowiedź jest poprawna |
| F1 | zgodność zbioru podanych odpowiedzi ze zbiorem poprawnych |

## 4. Architektura

### 4.1 Moduły

Kod jest w `src/kg_format_benchmark/`. Każdy moduł robi jedną rzecz:

| Moduł | Odpowiedzialność | Wejście → wyjście |
| --- | --- | --- |
| `models/` | słownik dziedziny: trójka, pytanie (otwarte / wielokrotnego wyboru), lista warunków, kolejność trójek, **formaty** (jeden plik na format) | trójki → tekst w danym formacie |
| `benchmarks/` | pobieranie surowych danych, przerobienie każdego benchmarku na wspólny schemat pytań, dobór dystraktorów, zapis slice'ów | pliki z HF/GitHub → `data/slices/*.jsonl` |
| `aliases/` | wyszukanie poprawnych odpowiedzi w Wikidata i zapis ich innych nazw | slice'y → `data/aliases/*.json` |
| `prompts/` | brzmienie promptu (jedno miejsce) i składanie promptu dla pary pytanie × warunek | pytanie + warunek + kolejność → prompt (system + user) |
| `llm/` | uruchamianie modeli z Hugging Face: wybór urządzenia i precyzji, szablon czatu, thinking, oddzielenie rozumowania od odpowiedzi, wstawianie wektorów KG do wejścia modelu, katalog modeli z datami wydania | prompt → odpowiedź + rozumowanie + liczby tokenów + czas |
| `kge/` | embeddingi KG: TransE, enkoder zamieniający wektory TransE na wektory wejściowe LLM-a, trening enkodera, zapis i odczyt artefaktów | trójki → wektory „miękkich tokenów” |
| `scoring/` | normalizacja tekstu, rozbicie odpowiedzi na encje, Hits@1 i F1, z aliasami i bez | odpowiedź + złota odpowiedź (+ aliasy) → wynik |
| `pipeline/` | konfiguracje YAML i ich walidacja, pętla eksperymentu, folder przebiegu, manifest, logi, podsumowania, trening KGE | config → folder `runs/<przebieg>/` |
| `cli/`, `main.py` | komendy `kgfb …` | linia poleceń → wywołanie modułu |

### 4.2 Zależności między modułami

```mermaid
flowchart TD
    cli["cli / main.py<br/>(komendy kgfb)"]
    pipeline["pipeline<br/>(config, runner, summary,<br/>kge_training)"]
    benchmarks["benchmarks<br/>(download, sources,<br/>distractors, build)"]
    aliases["aliases<br/>(Wikidata, pliki aliasów)"]
    prompts["prompts<br/>(templates, builder)"]
    llm["llm<br/>(HF backend, catalog,<br/>reasoning, soft_prompt)"]
    kge["kge<br/>(TransE, encoder,<br/>training, artifacts)"]
    scoring["scoring<br/>(normalize, open answers,<br/>choices)"]
    models["models<br/>(Triple, Question, Condition,<br/>ordering, formats)"]

    cli --> pipeline
    cli --> benchmarks
    cli --> aliases
    pipeline --> benchmarks
    pipeline --> aliases
    pipeline --> prompts
    pipeline --> llm
    pipeline --> kge
    pipeline --> scoring
    prompts --> models
    benchmarks --> models
    aliases --> scoring
    llm --> kge
    kge --> models
    scoring --> models
```

`models/` nie zależy od niczego, wszystko inne korzysta z niego. Tylko `pipeline/` łączy elementy w
eksperyment. Formaty i ocena są czystymi funkcjami, więc testy jednostkowe nie potrzebują modelu ani
danych.

### 4.3 Dane na dysku

```text
data/
  raw/                    surowe pobrania (~2 GB, git-ignored)
  slices/<benchmark>.jsonl         slice'y ewaluacyjne (100 pytań na benchmark, w repo)
  slices/train/<benchmark>.jsonl   slice'y treningowe dla enkodera KGE (rozłączne z ewaluacyjnymi)
  aliases/<benchmark>.json         aliasy odpowiedzi z Wikidata (w repo, można poprawiać ręcznie)
  aliases/.lookups/                postęp przerwanego pobierania aliasów (tymczasowy)
  kge/transe.pt                    wytrenowany TransE (git-ignored)
  kge/encoders/<model>.pt          enkoder dla każdego LLM-a (git-ignored)
configs/*.yaml            definicje eksperymentów
runs/<przebieg>/          wyniki przebiegów (git-ignored)
```

## 5. Przepływ end-to-end

```mermaid
flowchart TD
    A["kgfb slices"] -->|"data/slices/*.jsonl<br/>(100 pytań + podgraf na benchmark)"| B
    A2["kgfb slices --split train"] -->|"data/slices/train/*.jsonl"| K
    B["kgfb aliases<br/>(opcjonalnie)"] -->|"data/aliases/*.json"| R
    A --> R
    K["kgfb train-kge configs/kge.yaml<br/>(tylko dla kg_embedding)"] -->|"data/kge/transe.pt<br/>data/kge/encoders/*.pt"| R
    A --> K
    R["kgfb run configs/X.yaml"] -->|"runs/&lt;przebieg&gt;/<br/>predictions.jsonl, summary.md, manifest.json"| S
    R -.->|"przerwany?"| RR["kgfb run --resume runs/&lt;przebieg&gt;"]
    RR --> S
    S["kgfb summarize / kgfb show<br/>analiza w pandas"] --> D["docs/results-*.md<br/>(opis wyników)"]
```

Kolejność pracy:

1. `kgfb slices` – raz; slice'y są w repo, więc zwykle ten krok jest już zrobiony.
2. `kgfb aliases` – raz; pliki też są w repo.
3. Tylko gdy eksperyment używa `kg_embedding`: `kgfb slices --split train`, potem `kgfb train-kge`.
4. `kgfb run <config>` – właściwy eksperyment, dowolnie wiele razy z różnymi konfiguracjami.
5. `summary.md` z folderu przebiegu, `kgfb show` dla pojedynczych pytań, własne analizy na `predictions.jsonl`.

## 6. Krok po kroku: co robi każda komenda

### 6.1 `kgfb slices`: budowa pytań i podgrafów

Domyślnie przetwarza trzy benchmarki z otwartymi odpowiedziami: BioStrat-QA, HiddenPathQA i ChronoQG.
LatamQA-Cine (pytania ABCD) tylko po jawnym podaniu nazwy. Dla każdego benchmarku:

1. **Pobranie** surowych plików do `data/raw/`; pliki już pobrane nie są pobierane ponownie.
2. **Odczyt i filtrowanie** pytań do takich, które da się uczciwie zadać. Reguły są osobne dla każdego benchmarku:
   - **BioStrat-QA** (medycyna, PrimeKG): pytania testowe, losowane po równo dla 1, 2 i 3 hopów. Złote
     odpowiedzi to nazwy wszystkich poprawnych encji. Dowody to ścieżka referencyjna.
   - **HiddenPathQA** (Wikidata, 2–6 hopów): źródłowo pytania 5-opcyjne. Odpowiedzią zostaje treść
     poprawnej opcji. Pytanie odpada, jeśli to zdanie, „żadna z powyższych”, goły identyfikator `Q123`
     albo encja, której nie ma na ścieżce. Dowody to złote ścieżki, a dystraktory pochodzą ze ścieżek
     kandydujących (bez technicznych relacji Wikimedia). Szczegóły:
     [hiddenpathqa-open-answer.md](hiddenpathqa-open-answer.md).
   - **ChronoQG** (fakty z czasem, CronKG/EventKG, 1–3 hopy): po równo z każdego z czterech splitów.
     Odpadają pytania z encjami bez etykiet. Trójki mają lata obowiązywania.
3. **Losowanie** pytań generatorem z ustalonym ziarnem (domyślnie 0).
4. **Dystraktory.** Podgraf zaczyna się od dowodów. Brakujące miejsca do 40 trójek wypełniają najpierw
   bezpieczne trójki sąsiadujące z encjami z dowodów, a gdy ich zabraknie – bezpieczne trójki losowe.
   Dowodów nigdy się nie przycina.
5. **Przetasowanie** całego podgrafu (to samo ziarno). Tak powstaje kolejność `as_built`.
6. **Zapis** pytań do JSONL we wspólnym schemacie i wypisanie rozmiarów podgrafów.

Zapisane pytanie zawiera: `id`, `kind` (`open` / `multiple_choice`), `text`, `q_entities`, `answers`
(albo `options` i `answer`), `subgraph` (lista trójek) i `meta` (np. liczbę hopów).

**`--split train`** buduje drugi, rozłączny zestaw pytań do treningu enkodera KGE. Robi to tak samo,
ale z ziarnem przesuniętym o 1000 i z usunięciem pytań ze slice'a ewaluacyjnego.

### 6.2 `kgfb aliases`: synonimy odpowiedzi

1. Zbiera wszystkie unikalne złote odpowiedzi ze slice'a.
2. Dla każdej szuka w Wikidata elementu, którego **angielska etykieta** brzmi dokładnie tak samo. Gdy
   pasuje kilka elementów, bierze najwyżej oceniony przez wyszukiwarkę Wikidata.
3. Każde dopasowanie od razu dopisuje do `data/aliases/.lookups/<benchmark>.jsonl`. Przerwane pobieranie
   (limit zapytań, Ctrl+C) wznawia się od miejsca przerwania.
4. Pobiera paczkami etykiety i angielskie aliasy znalezionych elementów.
5. Zapisuje `data/aliases/<benchmark>.json`: dla każdej odpowiedzi jej QID (lub `null`) i aliasy. Plik
   postępu jest wtedy usuwany.
6. Zapytania mają stałą przerwę (0,5 s) i ogólny User-Agent. Odpowiedzi 429 i 5xx są ponawiane z
   rosnącym czasem oczekiwania, z uwzględnieniem nagłówka `Retry-After`.

Filtrowanie aliasów odbywa się przy ocenie, osobno dla każdego pytania. Alias jest **odrzucany**, gdy:

- ma mniej niż 2 znaki po normalizacji,
- jest nazwą innej encji z podgrafu tego pytania,
- jest inną złotą odpowiedzią.

Bez tego model dostałby punkt za przepisanie z faktów encji, która nie jest odpowiedzią.

### 6.3 `kgfb train-kge`: embeddingi KG

Ten krok jest potrzebny tylko dla warunku `kg_embedding`. Konfiguracja: `configs/kge.yaml`.

```mermaid
flowchart LR
    S1["slice'y ewaluacyjne<br/>+ treningowe"] -->|"wszystkie trójki<br/>(bez czasu)"| T["TransE<br/>(64 wymiary, 100 epok)"]
    T -->|"data/kge/transe.pt"| E
    S2["slice'y treningowe<br/>(pytania + odpowiedzi)"] --> E["Trening enkodera<br/>dla każdego LLM-a<br/>(LLM zamrożony)"]
    L["LLM<br/>(Qwen3.5 / Gemma 4)"] --> E
    E -->|"data/kge/encoders/&lt;model&gt;.pt"| RUN["kgfb run<br/>(warunek kg_embedding)"]
```

1. **TransE.** Uczony na wszystkich trójkach ze slice'ów ewaluacyjnych i treningowych, żeby każda encja,
   która może pojawić się w przebiegu, miała wektor. Czas jest pomijany, bo TransE go nie modeluje. Jeśli
   `transe.pt` już istnieje, jest używany ponownie; `--retrain` wymusza nowy trening.
2. **Enkoder dla każdego LLM-a.** Każda trójka daje 3 wektory (podmiot, relacja, obiekt), a fakt z datą
   dostaje czwarty, zbudowany z cech lat. Każdy wektor powstaje tak:
   - zamrożony wektor TransE przechodzi przez małą sieć (dwie warstwy),
   - dodawany jest uczony wektor roli,
   - wynik jest skalowany do średniej normy embeddingów tokenów danego LLM-a.
3. **Trening.** Prompt jest dokładnie taki jak w eksperymencie dla warunku `kg_embedding`. W miejscu
   faktów stoją wektory, a model ma wygenerować złotą odpowiedź (`odp1 | odp2` + token końca). Uczy się
   tylko enkoder; wagi LLM-a się nie zmieniają.
4. **Zapis** enkodera z metadanymi: straty w kolejnych epokach, czas, lista pytań treningowych.
   Ponowne wytrenowanie TransE unieważnia wszystkie enkodery i wymusza ich ponowny trening.

Ustawienie `triple_order` musi być takie samo przy treningu i w przebiegu.

### 6.4 `kgfb run`: eksperyment

```mermaid
flowchart TD
    C["config YAML"] --> V{"walidacja"}
    V -->|"błędy: lista wszystkich problemów"| X["stop, nic nie powstaje"]
    V -->|"OK"| Q["wybór pytań ze slice'ów<br/>(limit / lista id)"]
    Q --> EN{"kg_embedding w warunkach?<br/>czy enkodery istnieją?"}
    EN -->|"brak"| X
    EN -->|"OK"| F["nowy folder runs/&lt;nazwa&gt;/<br/>config.yaml"]
    F --> P["zadania = pytanie × warunek<br/>+ aliasy pytania<br/>+ gotowy prompt<br/>→ prompts.jsonl"]
    P --> M["manifest.json<br/>(środowisko, sumy kontrolne,<br/>ustawienia)"]
    M --> LOOP["dla każdego modelu (osobno, po kolei)"]
    LOOP --> LOAD["załadowanie modelu<br/>(+ enkoder KGE)"]
    LOAD --> GEN["dla każdego niezrobionego zadania:<br/>generacja → ocena → dopisanie<br/>wiersza do predictions.jsonl"]
    GEN --> FREE["zwolnienie pamięci modelu"]
    FREE --> LOOP
    LOOP -->|"wszystkie modele"| SUM["summary.csv + summary.md"]
```

Kroki szczegółowo:

1. **Walidacja konfiguracji**, zanim cokolwiek się uruchomi. Wszystkie problemy są wypisywane naraz.
   Config jest odrzucany, gdy:
   - zawiera nieznane klucze, benchmarki, warunki, id pytań albo pola w nazwie przebiegu;
   - ten sam model z tym samym trybem thinking występuje dwa razy;
   - `thinking: true` dotyczy modelu bez trybu rozumowania;
   - model nie ma znanej daty wydania (z katalogu albo z pola `released:`);
   - **benchmark nie jest nowszy od modelu**, czyli grozi kontaminacja.
2. **Wybór pytań** ze slice'ów: wszystkie, pierwsze N (`limit`, `--limit`) albo podane id.
3. **Sprawdzenie enkoderów.** Jeśli przebieg zawiera `kg_embedding`, a któregoś enkodera brakuje,
   przebieg kończy się od razu z poleceniem uruchomienia `train-kge`.
4. **Folder przebiegu.** Nazwa powstaje ze znacznika czasu i parametrów, np.
   `2026-12-07_0954_full_text_nothink_bio-hpqa-chrono_300q_qwen0.8b-qwen2b-gemma2b_all`. Do folderu
   trafia pełny config z wartościami domyślnymi.
5. **Zadania i prompty.** Dla każdego pytania i każdego warunku powstaje prompt (opis w punkcie 7):
   - trójki są ustawiane w kolejności `triple_order`;
   - formaty tekstowe renderują je jako tekst;
   - `kg_embedding` wstawia znacznik `<kg-embeddings>` i dołącza listę trójek do zakodowania;
   - `no_kg` zastępuje fakty instrukcją „odpowiedz z własnej wiedzy”.

   Do zadania dołączane są przefiltrowane aliasy pytania. Wszystkie prompty trafiają do `prompts.jsonl`.
6. **Manifest.** Zapisuje:
   - commit gita i niezacommitowane zmiany, wersje pakietów, platformę;
   - sumy kontrolne slice'ów i plików aliasów, listę id pytań;
   - ustawienia dekodowania, kolejność trójek, przypiętą datę szablonu czatu.
7. **Pętla po modelach.** W pamięci jest zawsze tylko jeden model. Dla każdego modelu:
   - załadowanie z Hugging Face, z wyborem urządzenia (`cuda`, `mps`, `cpu`) i precyzji (`dtype`);
   - zapis do manifestu rewizji modelu z Huba, urządzenia, limitu tokenów, daty wydania i danych enkodera;
   - przejście po wszystkich zadaniach, których ten model jeszcze nie wykonał;
   - po każdej generacji (opis w 6.5) natychmiastowe dopisanie wiersza do `predictions.jsonl`;
   - błąd generacji zapisuje się jako wiersz z polem `error`, a przebieg idzie dalej;
   - na koniec log z Hits@1 dla każdego warunku i zwolnienie pamięci, także po błędzie.
8. **Zakończenie.** Manifest dostaje status `finished`; powstają `summary.csv` i `summary.md`. Przy
   Ctrl+C lub awarii status to `interrupted` albo `failed`, z podpowiedzią, jak wznowić przebieg.

**`--resume`** wczytuje config z folderu, pomija generacje zakończone sukcesem, ponawia te z błędem i
dopisuje czas wznowienia do manifestu. Zrobione generacje nigdy się nie gubią, bo każdy wiersz jest
zapisywany od razu.

### 6.5 Jedna generacja

```mermaid
sequenceDiagram
    participant R as runner
    participant L as llm (HF backend)
    participant K as enkoder KGE
    participant S as scoring

    R->>L: prompt (system + user [+ trójki do zakodowania])
    L->>L: szablon czatu modelu<br/>(stała data, enable_thinking = on/off;<br/>gdy model nie przyjmuje roli system,<br/>system trafia do treści użytkownika)
    alt warunek tekstowy / no_kg
        L->>L: model.generate (greedy)
    else kg_embedding
        L->>K: trójki
        K-->>L: 3–4 wektory na trójkę
        L->>L: tekst przed i po znaczniku → tokeny,<br/>wektory wstawione w miejsce znacznika,<br/>własna pętla greedy z cache
    end
    L->>L: dekodowanie z tokenami specjalnymi →<br/>rozdzielenie rozumowania i odpowiedzi →<br/>usunięcie tokenów specjalnych
    L-->>R: odpowiedź, rozumowanie, tokeny (prompt, soft, odpowiedź), czas
    R->>S: odpowiedź + złote odpowiedzi
    S-->>R: Hits@1, F1 (ściśle)
    R->>S: odpowiedź + złote odpowiedzi + aliasy
    S-->>R: Hits@1, F1 (z aliasami)
    R->>R: dopisanie wiersza do predictions.jsonl
```

- **Thinking.** Qwen oznacza rozumowanie `<think>…</think>`, Gemma 4 kanałem
  `<|channel>thought…<channel|>`. Rozumowanie jest zapisywane osobno (`reasoning`, `reasoning_tokens`),
  a oceniana jest tylko odpowiedź po nim. Jeśli limit tokenów skończy się w trakcie rozumowania,
  odpowiedź jest pusta: to błąd parsowania, widoczny też w `truncated_rate`.
- **Limity tokenów.** Bez thinking 48 nowych tokenów, z thinking `thinking_max_new_tokens` (domyślnie 1024).
- **Gemma 4 z wektorami.** Gemma 4 liczy dodatkowe embeddingi dla każdej warstwy z identyfikatorów
  tokenów. Dla pozycji z wektorami KG używany jest identyfikator tokenu dopełnienia (tak jak
  `transformers` robi dla obrazów). Zwykłe `generate()` tego nie obsługuje, stąd własna pętla.

### 6.6 `kgfb summarize`, `kgfb show`

- `summarize` przelicza `summary.csv` i `summary.md` z `predictions.jsonl`, bez uruchamiania modeli.
  Dla każdej kombinacji benchmark × model × warunek liczy:
  - n,
  - Hits@1 i F1 (ściśle i z aliasami),
  - tokeny promptu i odpowiedzi, tokeny rozumowania,
  - czas,
  - odsetek błędów parsowania i obciętych odpowiedzi, liczbę błędów.

  Do tego dwie siatki modele × warunki: ścisła i z aliasami.
- `show --question ID [--prompts]` pokazuje jedno pytanie we wszystkich modelach i warunkach: odpowiedź,
  co z niej odczytano, aliasy, trafienie i opcjonalnie dokładne prompty.

## 7. Prompt

Prompt jest jeden dla wszystkich warunków. Zmienia się tylko opis formatu i blok faktów:

```text
[system]  You are a question answering assistant.
[user]    Below are facts from a knowledge graph, written as {opis formatu}.

          {fakty w danym formacie | <kg-embeddings>}

          Using these facts, answer the question.
          Question: {pytanie}
          Reply with only the answer entity name(s), most likely first, separated by ' | '. No explanation.
```

W `no_kg` pierwsza część to „Answer the question from your own knowledge.”. Pytania ABCD dostają
jeszcze listę opcji i instrukcję „Reply with only the letter…”.

Przykład: te same dwie trójki w każdym warunku.

| Warunek | Blok faktów |
| --- | --- |
| `edge_list` | `(Inception, directed by, Christopher Nolan)`<br>`(Christopher Nolan, born in, London)` |
| `natural_language` | `Inception directed by Christopher Nolan. Christopher Nolan born in London.` |
| `json` | `{"Inception": {"directed by": "Christopher Nolan"}, "Christopher Nolan": {"born in": "London"}}` (z wcięciami) |
| `turtle` | `@prefix ex: <http://example.org/> .`<br>`ex:Inception ex:directed_by ex:Christopher_Nolan .`<br>`ex:Christopher_Nolan ex:born_in ex:London .` |
| `kg_embedding` | `<kg-embeddings>` → 6 wektorów (2 trójki × 3) wstawionych bezpośrednio do wejścia modelu |
| `no_kg` | brak faktów |

Fakty z czasem (ChronoQG):

- `edge_list` – czwarty element `from 1876 to 1878`;
- `natural_language` – fraza na końcu zdania;
- `json` – klucze `start` / `end` (albo `time`);
- `turtle` – adnotacja Turtle 1.2 `{| ex:start "1876" ; ex:end "1878" |}`;
- `kg_embedding` – czwarty wektor.

JSON i Turtle z natury grupują trójki po podmiocie. Przy `triple_order: as_built` zmienia się więc nie
tylko format, ale też kolejność faktów. `grouped_by_subject` daje wszystkim formatom tę samą,
pogrupowaną kolejność.

## 8. Ocena odpowiedzi

1. **Normalizacja** obu stron:
   - usunięcie przedrostka `ex:`,
   - małe litery,
   - interpunkcja i `_` zamienione na spacje,
   - usunięcie przedimków a / an / the.

   Dzięki temu `ex:Hooker\'s` i `Hooker's` dają to samo.
2. **Rozbicie odpowiedzi** na encje po `|`. Gdy separatora nie ma, odpowiedź jest dzielona po
   przecinkach, chyba że w całości jest poprawną nazwą (`Washington, D.C.`).
3. **Hits@1:** czy pierwsza encja jest poprawna. **F1:** zgodność zbioru podanych encji ze zbiorem złotych.
4. **Wersja z aliasami** robi to samo, ale każda zaakceptowana nazwa wskazuje na swoją złotą odpowiedź.
   Dwie nazwy tej samej odpowiedzi liczą się jako jedna.
5. Ścisły wynik zostaje zawsze. Wynik z aliasami jest dodatkowy, a różnica między nimi mówi, ile wyniku
   zależy od formy powierzchniowej.
6. Pytania ABCD (tylko LatamQA) mają osobną ocenę liter, z obsługą odpowiedzi przepisujących treść opcji.

Nie ma częściowego dopasowania (złota odpowiedź zawarta w dłuższym tekście), bo daje fałszywe trafienia:
`black comedy` zawiera `comedy`.

## 9. Kontaminacja: dlaczego modele i benchmarki mają daty

Model, który widział pytania benchmarku w treningu, odpowiada z pamięci, a format wygląda wtedy lepiej
lub gorzej, niż jest naprawdę. Dlatego każdy benchmark i każdy model ma datę wydania, a config parujący
model z benchmarkiem, który **nie jest nowszy** od modelu, zostaje odrzucony.

| Model | Wydany | Benchmark | Wydany |
| --- | --- | --- | --- |
| Qwen3.5-0.8B / 2B / 4B | 2026-03-02 | ChronoQG | 2026-07 |
| Gemma 4 E2B / E4B | 2026-04-02 | BioStrat-QA | 2026-08 |
| (Qwen2.5, Llama 3.2, OLMo 2 – starsze) | 2024–2025 | HiddenPathQA | 2026-11-09 |
| | | LatamQA-Cine (wyłączony, ABCD) | 2026-09 |

Same fakty (Wikidata, PrimeKG) są starsze i modele mogą je znać. To właśnie mierzy `no_kg`. W pierwszym
przebiegu `no_kg` dał 0,00–0,17 Hits@1, co zgadza się z brakiem kontaminacji par pytanie–odpowiedź.

## 10. Konfiguracje

| Plik | Do czego |
| --- | --- |
| `smoke.yaml` | 1 pytanie, Qwen3.5-0.8B, 2 warunki: test, czy wszystko działa |
| `pilot.yaml` | 1 pytanie na benchmark × 3 modele × 5 warunków tekstowych |
| `reasoning.yaml` | te same modele z thinking i bez |
| `ordering.yaml` | wszystkie formaty w kolejności `grouped_by_subject` |
| `full_text_nothink.yaml` | wszystkie pytania × 3 modele bez thinking × 5 warunków tekstowych (pierwszy pełny przebieg) |
| `full_text.yaml` | jw., ale każdy model z thinking i bez |
| `full.yaml` | wszystko, łącznie z `kg_embedding` (wymaga `train-kge`) |
| `kge.yaml` | konfiguracja treningu TransE i enkoderów |

## 11. Zapis przebiegu (folder `runs/<przebieg>/`)

| Plik | Zawartość |
| --- | --- |
| `config.yaml` | dokładna konfiguracja, z wartościami domyślnymi i `--limit` |
| `manifest.json` | status i czasy; środowisko (commit, niezacommitowane zmiany, wersje pakietów); dla każdego modelu rewizja z Huba, urządzenie, thinking, limit tokenów, data wydania, enkoder KGE z sumą kontrolną; sumy kontrolne slice'ów i aliasów |
| `prompts.jsonl` | prompt każdej pary pytanie × warunek |
| `predictions.jsonl` | jeden wiersz na generację: odpowiedź, rozumowanie, co z niej odczytano, złote odpowiedzi i aliasy, oba wyniki, tokeny, obcięcie, czas, urządzenie, metadane pytania, błąd |
| `summary.csv`, `summary.md` | podsumowania i siatki Hits@1 |
| `run.log` | postęp, szczegóły generacji, pełne ślady błędów |

Z `predictions.jsonl` da się przeliczyć każdą tabelę bez ponownego uruchamiania modeli.

---

# Część II: zmiany względem `main`

Gałąź `lg/second-phase-extensions` ma 4 commity ponad `main`: 73 pliki, około +5000 / −300 linii.

| Commit | Zakres |
| --- | --- |
| `e1d3885 init` | cała druga faza: nowe modele i thinking, aliasy, `kg_embedding`, benchmarki bez kontaminacji, poprawki błędów, testy, dokumentacja |
| `4adf809 fix for wikdata requests limits` | ponawianie zapytań do Wikidata, wznawianie pobierania aliasów, pobrane pliki `data/aliases/*.json` |
| `06b5468 fixed cuda, added nothink config, summarized results` | PyTorch z CUDA na Windows, configi `full_text*.yaml`, pierwsze wyniki |
| `17c8c28 ordering corrected` | Qwen3.5-0.8B dodany do `ordering.yaml`, wyniki eksperymentu z kolejnością |

## 12. Stan na `main` (punkt wyjścia)

- 4 benchmarki budowane i uruchamiane domyślnie, w tym LatamQA-Cine z pytaniami ABCD.
- Modele: Qwen2.5-1.5B, Llama-3.2-1B, OLMo-2-1B, wszystkie starsze od benchmarków, ale bez żadnej kontroli dat.
- 5 warunków: `no_kg` i 4 formaty tekstowe. Brak embeddingów.
- Brak trybu rozumowania, jeden limit tokenów.
- Tylko ścisła ocena, bez synonimów odpowiedzi.
- Błędy z listy „Known, not fixed” (opisane niżej) nadal obecne.

## 13. Co się zmieniło

### 13.1 Modele i rozumowanie

| Było | Jest |
| --- | --- |
| Qwen2.5 / Llama 3.2 / OLMo 2 | domyślnie **Qwen3.5-0.8B, Qwen3.5-2B, Gemma 4 E2B**; większe (Qwen3.5-4B, Gemma 4 E4B) i stare modele są w katalogu |
| brak trybu rozumowania | `thinking: true/false` dla każdego modelu; ten sam model może wystąpić w obu trybach (klucz `…+thinking`, w nazwie folderu `-think`) |
| tryb domyślny szablonu czatu | `enable_thinking` przekazywane zawsze jawnie, bo niektóre modele domyślnie myślą |
| jeden limit tokenów | osobny limit dla thinking (`thinking_max_new_tokens`) |
| tylko odpowiedź | rozumowanie zapisywane osobno (`reasoning`, `reasoning_tokens`), oceniana tylko odpowiedź |
| precyzja zależna od urządzenia | `generation.dtype` (`auto` / `float32` / `bfloat16` / `float16`), np. żeby zmieścić Gemmę 4 w RAM na CPU |
| PyTorch z PyPI (na Windows tylko CPU) | na Windows PyTorch z CUDA 13.2 (`pyproject.toml`, indeks `pytorch-cu132`); macOS i Linux bez zmian |

### 13.2 Benchmarki bez kontaminacji i bez ABCD

| Było | Jest |
| --- | --- |
| brak dat | każdy benchmark ma datę wydania, każdy model też (katalog lub `released:`); config odrzuca parę, w której benchmark nie jest nowszy od modelu |
| LatamQA-Cine budowany i uruchamiany | **wyłączony, nie usunięty**: `kgfb slices` i configi go pomijają, ale działa po podaniu nazwy |
| 4 benchmarki w `full.yaml` | ChronoQG, BioStrat-QA, HiddenPathQA: wszystkie z otwartymi odpowiedziami i nowsze od Qwen3.5 i Gemmy 4 |

### 13.3 Synonimy odpowiedzi (aliasy)

- Nowa komenda `kgfb aliases` i moduł `aliases/` (opis w 6.2). Pobrane pliki `data/aliases/*.json`
  dla trzech benchmarków są w repo.
- Każda predykcja ma dwa wyniki: ścisły (`hits_at_1`, `f1`, jak dawniej) i z aliasami (`hits_at_1_alias`,
  `f1_alias`). `summary.md` ma dwie siatki.
- Pobieranie jest odporne na limity Wikidata: ponawia zapytania z rosnącą przerwą, respektuje
  `Retry-After`, zapisuje postęp na bieżąco i wznawia się po przerwaniu (commit `4adf809`).

### 13.4 Embeddingi KG jako kolejny sposób kodowania grafu

- Nowy warunek `kg_embedding`, moduł `kge/`, komenda `kgfb train-kge`, config `kge.yaml` (opis w 6.3).
- Nowy podział slice'ów: `kgfb slices --split train` daje pytania treningowe, rozłączne z ewaluacyjnymi.
- Backend LLM wstawia wektory w miejsce znacznika w prompcie. Prompt jest poza tym identyczny jak dla
  formatów tekstowych.
- Liczby tokenów obejmują wektory, a `soft_tokens` liczy je osobno, żeby można było porównywać przy
  równym budżecie tokenów.
- `kg_embedding` nie wchodzi do `conditions: all`, bo wymaga wcześniejszego treningu. Trzeba go dopisać
  jawnie. Przebieg bez wytrenowanych enkoderów kończy się od razu z poleceniem `train-kge`.

### 13.5 Poprawione błędy z dokumentacji

| Błąd | Poprawka | Wpływ na wyniki |
| --- | --- | --- |
| `relation_label` ucinał relacje opisowe na ostatniej kropce | dzielone są tylko identyfikatory typu `a.b.c` | 4 trójki LatamQA, nic w benchmarkach z otwartymi odpowiedziami |
| kolizje nazw w Turtle (`Hooker's` i `Hooker s` → `ex:Hooker_s`) | bezstratne kodowanie nazw (`ex:Hooker\'s` vs `ex:Hooker_s`) | tekst Turtle zmienia się dla nazw z interpunkcją; ocena bez zmian |
| JSON i Turtle zmieniają kolejność faktów razem z formatem | ustawienie `triple_order: grouped_by_subject` dla wszystkich formatów | domyślne `as_built` daje identyczne prompty jak wcześniej |
| odpowiedzi oddzielone przecinkami czytane jako jedna | podział po przecinkach, gdy brak `\|`, chyba że całość to poprawna nazwa | może podnieść wyniki odpowiedzi ignorujących separator |
| brak aliasów odpowiedzi | punkt 13.3 | nowe wyniki `*_alias` |
| stratyfikacja BioStrat zakładała numerację hopów od 1 | reszta trafia do najmniejszych liczb hopów według pozycji | ten sam slice dla obecnych danych |
| README linkował do nieistniejącego `docs/hiddenpathqa-open-answer.md` | plik napisany | – |

### 13.6 Pipeline, CLI, zapis

- Config: pola `thinking`, `released`, `max_new_tokens` dla modelu; `thinking_max_new_tokens` i `dtype`
  w `generation`; `aliases_dir`, `kge_dir`, `triple_order`; nowe pole `{order}` w nazwie przebiegu.
- Walidacja: duplikaty modeli, thinking na modelu bez tego trybu, nieznana data wydania, kontaminacja.
- `predictions.jsonl`: nowe pola `model_name`, `thinking`, `triple_order`, `gold_aliases`,
  `hits_at_1_alias`, `f1_alias`, `reasoning`, `reasoning_tokens`, `soft_tokens`.
- Manifest: identyfikacja modeli po kluczu z `+thinking`, sumy kontrolne aliasów, kolejność trójek, dane enkodera KGE.
- `summary`: kolumny z aliasami (stare przebiegi bez nich dostają wyniki ścisłe), średnia tokenów rozumowania.
- `show`: pokazuje aliasy i trafienie z aliasami.
- CLI: `slices --split eval|train`, nowe komendy `aliases` i `train-kge`.

### 13.7 Configi, testy, dokumentacja

- Configi: zaktualizowane `smoke`, `pilot`, `full`; nowe `reasoning`, `ordering`, `kge`, `full_text`, `full_text_nothink`.
- Testy: nowe `test_aliases.py` i `test_kge.py`; zaktualizowane testy formatów, oceny, promptów, LLM,
  pipeline'u, CLI i źródeł benchmarków.
- Dokumentacja:
  - nowe: `second-phase.md`, `hiddenpathqa-open-answer.md`, dwa raporty z wynikami i ten plik;
  - zaktualizowane: README, `CLAUDE.md`, `project-migration-from-poc.md`.

## 14. Stan obecny

**Działa i zostało uruchomione** (wg raportów z 2026-12-07, RTX 4070 Laptop):

- Pełny przebieg 3 modele × 5 warunków tekstowych × 300 pytań bez thinking: 4500 generacji, 0 błędów.
- Wyniki:
  - fakty podnoszą Hits@1 z 0,00–0,17 do 0,20–0,68;
  - efekt formatu jest największy dla najmniejszego modelu: Turtle traci do 22 punktów na HiddenPathQA dla Qwen3.5-0.8B;
  - nie ma jednego najlepszego formatu;
  - aliasy zmieniają wyniki o najwyżej 0,06.
- Eksperyment z kolejnością:
  - kolejność ma dla 0,8B wpływ podobnego rzędu co składnia;
  - około połowy straty Turtle u 0,8B wynikało z kolejności;
  - przy zmianie kolejności rankingi formatów się przesuwają.
- Pobrane aliasy dla trzech benchmarków.

**Jeszcze nie działa albo nie zostało sprawdzone:**

- **Thinking.** Przy dekodowaniu greedy rozumowanie się zapętla: 22 z 23 prób doszło do limitu 1024
  tokenów i skończyło się pustą odpowiedzią. Potrzebny jest większy limit, zabezpieczenie przed
  pętlami albo świadoma decyzja o innym dekodowaniu dla thinking. To ostatnie łamie jednak zasadę
  „wszystko poza reprezentacją jest stałe”, więc trzeba to opisać.
- **`kg_embedding`.** Enkodery nie są wytrenowane. Ścieżka z wektorami (szczególnie Gemma 4) nie była
  uruchomiona na prawdziwym modelu.
- **Porównanie z dostrojonym tekstem** przy tym samym budżecie treningowym (RQ3) nie jest zaimplementowane.
- **Statystyka.** Raporty podają nieskorygowane testy McNemara. Po korekcie Holma żaden efekt kolejności
  nie jest istotny. Brakuje przedziałów ufności (bootstrap) i modelu mieszanego.
- **Drobna niespójność w README.** Sekcja o instalacji na Windows mówi, że PyTorch z PyPI działa tylko na
  CPU i trzeba ręcznie zainstalować wersję CUDA. Od commita `06b5468` `uv sync` robi to sam (wymaga
  sterownika NVIDIA obsługującego CUDA 13.2). Dla starych kart, np. GTX 9xx, ten build nie zadziała.

## 15. Następne kroki (wg raportów z wynikami)

1. Zacommitować stan kodu i configów używany w przebiegach, żeby manifesty wskazywały czysty commit.
2. Więcej kolejności trójek (kilka ziaren tasowania, dowody na początku / na końcu), żeby zmierzyć
   wariancję kolejności na tle efektu formatu.
3. Naprawić ustawienia thinking i powtórzyć przebieg z thinking.
4. Wytrenować enkodery KGE i uruchomić `kg_embedding` (RQ3), potem dodać do porównania dostrojony tekst.
5. Dodać statystykę (bootstrap, McNemar z korektą Holma, model mieszany) i porównania przy równym budżecie tokenów.
