# Embeddingi KG (`kg_embedding`): jak działają, implementacja, ograniczenia

Warunek `kg_embedding` podaje modelowi ten sam podgraf co formaty tekstowe, ale jako wektory, a nie
tekst. Ten dokument wyjaśnia, o co w tym chodzi, jak to działa w naszym kodzie (`kge/`,
`llm/soft_prompt.py`, `pipeline/kge_training.py`), jakie jest główne ograniczenie obecnego projektu i
co z nim zrobić. Projekt techniczny jest też w [second-phase.md](second-phase.md), w sekcji 5, a ogólny
przepływ w [project-overview.md](project-overview.md).

> **Status:** kod jest napisany, ale ani razu nie został uruchomiony na prawdziwym modelu. Enkodery nie
> są wytrenowane.

## 1. Punkt wyjścia: model i tak dostaje wektory, nie tekst

LLM nie czyta liter. Tekst jest cięty na tokeny, a każdy token zamieniany na wektor z tabeli
embeddingów modelu (w Qwen3.5-0.8B około 1000 liczb). Model przetwarza tylko ten ciąg wektorów:

```
"Inception directed by"  →  [Inc][eption][ directed][ by]  →  w1 w2 w3 w4  →  transformer
```

Pomysł **soft promptu**: zamiast brać wektory z tabeli tokenów, wstawiamy do tego ciągu **własne
wektory**. Model ich nie odróżnia od „prawdziwych” tokenów, bo widzi tylko liczby. Warunek
`kg_embedding` podaje więc podgraf jako wektory zamiast tekstu.

## 2. Skąd biorą się te wektory: dwa etapy

### Etap A: TransE (embedding grafu)

TransE (`kge/transe.py`) uczy się wektora (u nas 64 liczby) dla każdej encji i każdej relacji. Dla
prawdziwej trójki ma zachodzić:

```
wektor(Inception) + wektor(directed by) ≈ wektor(Christopher Nolan)
```

Dla trójek fałszywych (z losowo podmienionym podmiotem albo obiektem) suma ma wyraźnie nie pasować.
Po treningu wektor encji koduje jej położenie w grafie: z kim i jakimi relacjami jest połączona.
**TransE nic nie wie o nazwie encji.** „Christopher Nolan” to dla niego punkt nr 1834, a nie napis.

- Uczony raz, na wszystkich trójkach ze slice'ów ewaluacyjnych i treningowych. Każda encja, która może
  pojawić się w przebiegu, ma więc wektor.
- Czas faktów jest pomijany (TransE go nie modeluje). Dokłada go dopiero enkoder.
- Po treningu jest zamrożony. Plik: `data/kge/transe.pt`.
- Ustawienia domyślne: 64 wymiary, 100 epok, margines 1, odległość L1.

### Etap B: enkoder (tłumacz między przestrzeniami)

Wektory TransE (64 liczby) żyją w innej przestrzeni niż wektory tokenów LLM-a: mają około 1000–2000
liczb i inne znaczenie osi. Enkoder (`kge/encoder.py`) tłumaczy jedno na drugie. Dla każdej trójki
tworzy 3 wektory, a dla faktu z datą 4:

```
podmiot:  TransE(Inception)          → MLP encji    + wektor roli „podmiot”
relacja:  TransE(directed by)        → MLP relacji  + wektor roli „relacja”
obiekt:   TransE(Christopher Nolan)  → MLP encji    + wektor roli „obiekt”
[czas:    cechy sin/cos lat 1876–78  → MLP czasu    + wektor roli „czas”]
```

- **MLP** to mała sieć: dwie warstwy, 512 neuronów w środku.
- **Wektor roli** mówi modelowi, czy patrzy na podmiot, relację, obiekt czy czas. Spełnia tę rolę co
  nawiasy i przecinki w `edge_list`.
- Każdy wynikowy wektor jest **skalowany do średniej długości embeddingów tokenów danego LLM-a**. Bez
  tego wektory mogłyby być wielokrotnie „głośniejsze” od tekstu i rozbić model.
- Enkoder jest **osobny dla każdego LLM-a**, bo każdy model ma inną przestrzeń wektorów. Pliki:
  `data/kge/encoders/<model>.pt`.

## 3. Jak wygląda prompt w czasie przebiegu

Prompt jest identyczny jak dla formatów tekstowych. Jedyna różnica: w miejscu faktów stoi znacznik.

```
Below are facts from a knowledge graph, written as knowledge graph embeddings (...).

<kg-embeddings>

Using these facts, answer the question.
Question: Where was the director of Inception born?
Reply with only the answer entity name(s)...
```

Backend (`llm/huggingface.py`, `llm/soft_prompt.py`) wykonuje kolejno:

1. Renderuje prompt przez szablon czatu jako tekst.
2. Tnie go na część **przed** znacznikiem i część **po** nim. Obie tokenizuje i zamienia na zwykłe
   wektory tokenów.
3. Podaje enkoderowi trójki podgrafu (w kolejności `triple_order`) i dostaje np. 40 × 3 = 120 wektorów.
4. Skleja wszystko w jeden ciąg:

   ```
   [tokeny: "...written as ... embeddings"] [120 wektorów KG] [tokeny: "Using these facts... Question: ..."]
   ```

5. Model generuje odpowiedź normalnie, token po tokenie, tekstem. Dekodowanie jest zachłanne (greedy),
   tak samo jak w pozostałych warunkach.

**Koszt.** Tekstowy `edge_list` dla 40 trójek to około 1200 tokenów, a `kg_embedding` to 120–160
wektorów. Dlatego zapisujemy `soft_tokens` obok `prompt_tokens`: przy porównaniu formatów przy równym
budżecie tokenów ta różnica ma znaczenie.

**Gemma 4.** Ten model liczy dla każdej warstwy dodatkowy embedding z **numeru tokenu**. Nasze wektory
nie mają numeru tokenu, więc w tych miejscach podajemy numer tokenu dopełnienia (`pad`). Tak samo
`transformers` robi dla obrazów. Standardowe `generate()` tego nie obsługuje, dlatego `kg_embedding`
używa własnej pętli generowania z cache, z tą samą regułą argmax co `generate(do_sample=False)`.

## 4. Trening enkodera (`kgfb train-kge`)

- **LLM jest zamrożony**: jego wagi się nie zmieniają. Uczą się tylko MLP i wektory ról, czyli kilka
  milionów parametrów.
- Dane to osobne pytania treningowe z `kgfb slices --split train`, rozłączne z ewaluacyjnymi.
- Dla każdego pytania treningowego:
  1. budujemy dokładnie taki prompt jak w sekcji 3, z wektorami z enkodera;
  2. celem jest złota odpowiedź, np. `London` + token końca;
  3. liczymy, jak bardzo model „nie chce” wygenerować tej odpowiedzi (cross-entropy);
  4. gradient przechodzi przez zamrożony LLM aż do enkodera i poprawia tylko enkoder.
- Domyślnie 3 epoki, gradient akumulowany co 8 pytań (`configs/kge.yaml`).
- Enkoder uczy się produkować takie wektory, żeby zamrożony LLM odpowiadał na ich podstawie poprawnie.
  Uczy się „mówić językiem wejściowym” danego modelu.
- Enkoder trenowany jest bez trybu thinking i używany bez zmian w przebiegach `+thinking`.
  `triple_order` musi być taki sam przy treningu i w przebiegu.

Kolejność kroków:

```bash
uv run kgfb slices --split train --num-questions 300
uv run kgfb train-kge configs/kge.yaml
uv run kgfb run configs/full.yaml     # kg_embedding musi być jawnie w conditions
```

## 5. Po co to w badaniu

Formaty tekstowe różnią się tylko składnią i model zawsze czyta w nich nazwy. `kg_embedding` to
zupełnie inny sposób podania tych samych faktów, typowy dla metod KG-LLM z literatury (soft prompty,
adaptery grafowe).

Pytanie **RQ3**: czy przy równym budżecie treningowym prefiks wektorowy wygrywa z tekstem? Do pełnej
odpowiedzi brakuje drugiej strony porównania, czyli tekstu dostrojonego z tym samym budżetem. Ta część
nie jest zaimplementowana.

## 6. Główne ograniczenie obecnego projektu

Model ma odpowiedzieć **nazwą** (`London`), a w warunku `kg_embedding` **nigdzie nie widzi nazw
encji**. Widzi tylko wektory z TransE, które nazw nie znają.

- Żeby odpowiedzieć „London”, LLM musi rozpoznać w wektorze Londyn. Enkoder może się tego nauczyć tylko
  dla encji, które **pojawiły się jako odpowiedzi w pytaniach treningowych**. W praktyce działa to jak
  zapamiętana tabela: wektor nr 1834 ↦ „coś, co model kojarzy z Londynem”.
- Pytania ewaluacyjne dotyczą w większości **innych** encji: w BioStrat to tysiące genów i leków, w
  HiddenPathQA i ChronoQG rzadkie encje z Wikidata. Dla nich wektor TransE nie niesie żadnej informacji
  o nazwie, więc enkoder nie ma z czego jej odtworzyć.

**Spodziewany skutek:** `kg_embedding` w obecnej postaci wyjdzie w okolicach `no_kg`. Nie dlatego, że
wektory źle oddają strukturę grafu, tylko dlatego, że zadanie wymaga zamiany wektora na nazwę, której
w danych nie ma. Taki wynik trzeba tak właśnie opisać, a nie jako „embeddingi przegrywają z tekstem”.

## 7. Jak to naprawić

**Częste nieporozumienie:** LLM nie ma w środku gotowych „embeddingów encji”, które dałoby się
wyciągnąć. Ma tylko embeddingi tokenów, czyli kawałków słów. „Christopher Nolan” to dla niego kilka
tokenów, a nie jeden wektor encji.

Literatura obchodzi ten problem na trzy sposoby:

1. **Wektor encji z jej nazwy przepuszczonej przez LLM, plus TransE.**
   - Nazwę encji przepuszczamy przez ten sam LLM i bierzemy jego reprezentację: średnią embeddingów
     tokenów nazwy albo stan ukryty z ostatniej warstwy.
   - Taki wektor jest już w przestrzeni modelu, a model wie, jaka nazwa za nim stoi. TransE dokłada
     strukturę grafu.
   - Działa też dla encji, których nie było w treningu, bo tożsamość jest zakodowana w samym wektorze.
   - Zmiana w kodzie jest mała: inicjalizacja wektora encji w `kge/encoder.py` i jednorazowe
     wyliczenie wektorów nazw dla każdego modelu.
2. **Hybryda:** wektory KG plus lista nazw encji z podgrafu, podana tekstem. Wektory niosą strukturę,
   a tekst daje modelowi słownictwo do odpowiedzi. To jeszcze prostsze, ale część informacji idzie
   wtedy tekstem.
3. **Zadanie z kandydatami:** model wybiera odpowiedź z podanej tekstem listy. U nas odpada, bo
   używamy tylko pytań otwartych.

Proponowany zestaw warunków:

| Warunek | Wektor encji | Co mierzy |
| --- | --- | --- |
| `kg_embedding` (obecny) | tylko TransE | czy sama struktura wystarcza; spodziewany wynik bliski `no_kg` |
| `kg_embedding_named` (do dodania) | embedding nazwy z LLM-a + TransE | wektory niosące tożsamość encji; uczciwy rywal formatów tekstowych |
| hybryda (opcjonalnie) | TransE + nazwy encji tekstem | wektory dla struktury, tekst dla nazw |

Najważniejszy jest `kg_embedding_named`. Tylko on daje sensowną odpowiedź na RQ3: czy wektor jest
lepszy od tekstu, gdy oba niosą tę samą informację.

## 8. Open-weight a open-source: czy rodzaj modelu coś zmienia

| | Wagi | Dane treningowe | Kod treningu | Przykłady |
| --- | --- | --- | --- | --- |
| open-weight | publiczne | tajne | zwykle nie | Qwen3.5, Gemma 4, Llama (używane w projekcie) |
| open-source (w pełni otwarte) | publiczne | publiczne | publiczny | OLMo (AI2), Pythia (EleutherAI), częściowo SmolLM |
| zamknięte (API) | niedostępne | tajne | nie | GPT, Claude, Gemini |

**Dla embeddingów** wystarczą otwarte wagi. Każdy model open-weight pozwala:

- odczytać tabelę embeddingów tokenów,
- podać własne wektory zamiast tokenów,
- przepuścić gradient przez zamrożony model.

Model w pełni open-source **nie ułatwia** samej techniki, a jawne dane treningowe do niej nie są
potrzebne. Ani większy, ani bardziej otwarty model nie rozwiązuje problemu z sekcji 6: dostałby te same
wektory bez nazw. Modeli zamkniętych nie da się w ogóle użyć do `kg_embedding`, bo przyjmują tylko tekst.

Różnice wynikają z **architektury**, nie z otwartości. Gemma 4 wymagała własnej pętli generowania
(sekcja 3). Qwen3.5 i OLMo mają zwykłą architekturę.

**Gdzie model open-source pomaga naprawdę:** w osobnym pytaniu, czy model **zna** fakty z podgrafu.

- Przy Qwen i Gemmie możemy to tylko szacować po wyniku `no_kg`.
- Przy modelu z jawnymi danymi (np. OLMo i korpus Dolma) można sprawdzić w danych treningowych,
  czy pytania benchmarku albo dane fakty tam były. AI2 udostępnia do tego wyszukiwarkę n-gramów
  infini-gram i OLMoTrace.
- Wtedy RQ5 (fakty zapamiętane a nieznane) dostaje twardą miarę: częstość faktu w danych treningowych.
- `allenai/OLMo-2-0425-1B-Instruct` jest już w `llm/catalog.py` (wydany w 2025, przed benchmarkami),
  więc można go dodać do configu bez zmian w kodzie. Nie ma trybu thinking. To, czy nowsze wersje OLMo
  go mają i kiedy wyszły, trzeba sprawdzić, zanim się je doda do katalogu.

Proponowany podział ról:

- **Do embeddingów:** Qwen3.5 i Gemma 4, plus wariant `kg_embedding_named`.
- **Do pytania, czy model zna fakty:** OLMo jako model z jawnymi danymi treningowymi. To osobna oś
  badania.
