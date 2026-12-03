# Lab 6: quicksort w OpenMP z zagnieżdżoną równoległością

**Zadanie:** quicksort w OpenMP z użyciem zagnieżdżonej równoległości (nested parallelism), **bez tasków**.

Rozwiązanie jest w pliku `quicksort.c`. Przykład prowadzącego (`sample.c`) został bez zmian: pokazuje tylko, jak działa zagnieżdżanie regionów równoległych.

## Uruchomienie

```bash
gcc -fopenmp quicksort.c -o quicksort
./quicksort
```

## Przykładowy wynik

```
Parallel:   sorted, 333.091 ms
Sequential: sorted, 925.043 ms
Speedup: 2.78x
```

## Jak działa

1. Funkcja `quickSort` dzieli tablicę względem pivota (element środkowy): mniejsze na lewo, większe na prawo.
2. Obie połowy sortuje `#pragma omp parallel sections num_threads(2)`: każda sekcja to jeden wątek i jedna połowa.
3. Każda sekcja wywołuje `quickSort` rekurencyjnie, który **otwiera nowy region równoległy wewnątrz poprzedniego**. To jest właśnie zagnieżdżona równoległość: 1 → 2 → 4 → 8 → 16 wątków.
4. Na końcu program sprawdza, czy tablica jest posortowana, i porównuje czas z wersją na 1 wątku.

## Decyzje i dlaczego

| Decyzja | Dlaczego |
|---|---|
| `parallel sections` zamiast `task` | Zadanie zabrania tasków. Sekcje to naturalny podział na „lewa” i „prawa” połowa. |
| `omp_set_max_active_levels(MAX_DEPTH)` | Włącza zagnieżdżanie. To nowsza wersja `omp_set_nested(1)` z przykładu, które jest oznaczone jako przestarzałe. |
| `omp_set_dynamic(0)` | Bez tego OpenMP mógłby po cichu dać mniej wątków, niż prosimy. |
| `MAX_DEPTH = 4` | 2⁴ = 16 wątków na najgłębszym poziomie, tyle ile ma procesor. Głębiej byłoby więcej wątków niż rdzeni. |
| Kawałki poniżej 10 000 elementów bez nowego regionu | Otwarcie regionu równoległego kosztuje więcej niż posortowanie małego kawałka. |
| Wersja sekwencyjna = ta sama funkcja startująca od `MAX_DEPTH` | Bez osobnego kodu: przy głębokości ≥ `MAX_DEPTH` żaden region nie jest otwierany. |

## Wyniki (Ryzen 7 9800X3D, N = 10 mln)

| Wersja | Czas |
|---|---|
| 1 wątek | ~930 ms |
| zagnieżdżone OpenMP | ~330 ms (~2,8×) |

**Dlaczego nie 16×:** pierwszy podział całej tablicy (10 mln elementów) robi jeden wątek, bo dopiero po nim są dwie połowy do rozdzielenia. Potem dwa wątki dzielą po 5 mln, cztery po 2,5 mln itd. Te pierwsze poziomy są wąskim gardłem (prawo Amdahla), a więcej wątków ich nie przyspieszy. To cecha tej metody, a nie błąd.
