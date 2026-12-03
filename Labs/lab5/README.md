# Lab 5: histogram w OpenMP

**Zadanie:** wielowątkowy program liczący histogram losowej tablicy N liczb. Trzeba wybrać jedną metodę synchronizacji, która zapobiega wyścigom (race condition), i uzasadnić wybór. Do tego assercja: suma histogramu musi być równa N.

Rozwiązanie jest w pliku `histogram.c`. Przykład prowadzącego (`sample.c`) został bez zmian: pokazuje tylko 3 metody synchronizacji (atomic, lock, critical) na jednym liczniku.

## Uruchomienie

```bash
gcc -fopenmp histogram.c -o histogram
./histogram
```

## Przykładowy wynik

```
...
100 occurs 989779 times
Total numbers = 100000000 (N = 100000000) - assertion OK
Threads: 16
Parallel time:   10.447 ms
Sequential time: 61.299 ms
```

## Jak działa

1. Losuje 100 mln liczb z przedziału <0;100>.
2. Każdy wątek OpenMP dostaje swoją część tablicy (`#pragma omp for`) i liczy ją do **własnego, lokalnego** histogramu. Tu nie ma żadnej synchronizacji, bo każdy wątek pisze tylko do swojej tablicy.
3. Na końcu każdy wątek dodaje swój lokalny histogram do globalnego w `#pragma omp critical`.
4. Dwie assercje: suma histogramu równa się N (wymóg zadania), a każdy kubełek zgadza się z wersją na 1 wątku.

## Wybór synchronizacji: `critical`, i dlaczego

Sekcja `critical` wykonuje się tylko **raz na wątek**, czyli 16 razy, a nie raz na element (100 mln razy).

| Metoda | Ile synchronizacji | Problem |
|---|---|---|
| `atomic` na każdym elemencie | 100 mln | wątki ciągle czekają na te same kubełki (jest ich tylko 101) |
| `lock` na każdym elemencie | 100 mln | to samo, a do tego lock jest droższy niż atomic |
| `critical` na każdym elemencie | 100 mln | najwolniejsze: tylko jeden wątek naraz w całej sekcji |
| **lokalny histogram + `critical` na końcu** | **16** | brak |

`critical` wybrałem, bo przy 16 wykonaniach jej koszt jest pomijalny, a kod pozostaje najprostszy: zwykła pętla w bloku. Atomic przy scalaniu też by zadziałał, ale wymagałby 101 osobnych operacji na wątek, bez żadnego zysku.

## Wyniki (Ryzen 7 9800X3D, 16 wątków, N = 100 mln)

| Wersja | Czas |
|---|---|
| 1 wątek | ~61 ms |
| 16 wątków | ~10 ms (~6×) |

Przyspieszenie nie jest 16×, bo pętla jest bardzo prosta: więcej czasu zajmuje czytanie 400 MB danych z pamięci niż samo liczenie, a przepustowość pamięci jest wspólna dla wszystkich rdzeni.
