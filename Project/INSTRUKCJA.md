# Projekt Merge Sort – instrukcja

Etapy 2 (OpenMP) i 3 (CUDA) są zaimplementowane, przetestowane i zmierzone. Ten plik opisuje, co zostało do zrobienia, jak wszystko uruchomić, jak działa kod i co powiedzieć na prezentacji.

## 1. Co musisz zrobić przed wysłaniem

1. **Wpisz e-mail w raportach.** W `Raport_etap2.odt` i `Raport_etap3.odt` pole „Email” jest puste, bo nie wiem, którego adresu (studenckiego?) chcesz użyć.
2. **Wyeksportuj raporty do PDF.** Otwórz `.odt` w LibreOffice lub Wordzie i wybierz *Plik → Eksportuj do PDF*. W kontenerze nie ma LibreOffice, więc nie mogłem tego zrobić ani zobaczyć raportu po wypełnieniu: przejrzyj go, zanim wyślesz.
3. **Pomiary na serwerach KASK.** Wytyczne projektu mówią, że testy powinny być robione „na serwerach w laboratorium KASK”. Obecne wyniki są z Twojego komputera (Ryzen 7 9800X3D + RTX 5080). Jeśli prowadzący tego wymaga, uruchom oba programy na serwerze i przepisz wyniki (patrz punkt 2). Zapytaj prowadzącego, czy wyniki z własnego sprzętu wystarczą.
4. **Wyślij na eNauczanie** zawartość folderów:
   - `do_wyslania/etap2/`: raport w PDF, `mergesort_omp.cpp`, `common.h`, `mergepath.h`
   - `do_wyslania/etap3/`: raport w PDF, `mergesort_cuda.c` (to jest `.cu` ze zmienionym rozszerzeniem, zgodnie z wymaganiem), `common.h`, `mergepath.h`

   Jeśli zmienisz coś w kodzie, uruchom `./przygotuj_wysylke.sh`, a foldery zostaną utworzone od nowa.
5. **Napisz maila do prowadzącego**, że projekt jest gotowy do prezentacji online.

## 2. Jak uruchomić

```bash
cd /workspace/Project/src

# etap 2 – OpenMP (~1 min)
g++ -O3 -fopenmp mergesort_omp.cpp -o mergesort_omp
./mergesort_omp

# etap 3 – CUDA (~10 s)
nvcc -O3 -arch=native mergesort_cuda.cu -o mergesort_cuda
./mergesort_cuda
```

Oba programy przyjmują opcjonalnie `[N] [liczba_powtórzeń]`, np. `./mergesort_cuda 100000000 10`. Domyślnie N = 50 mln, 10 powtórzeń.

Wersja przemianowana na `.c` (ta z folderu `do_wyslania/etap3`) kompiluje się z flagą `-x cu`:
`nvcc -O3 -arch=native -x cu mergesort_cuda.c -o mergesort_cuda`

**Co wypisują:**
- `mergesort_omp`: czas `std::sort` dla porównania, potem tabelka: liczba wątków (1, 2, 4, 8, 16) | średni czas | niepewność | przyspieszenie | efektywność.
- `mergesort_cuda`: czasy „jeden kernel”, „wiele kerneli”, `thrust::sort` i kopiowania danych, a na końcu przyspieszenie jednego kernela względem wielu.
- Oba na końcu wypisują `All results are equal to std::sort.` Każdy wynik jest sprawdzany i przy błędzie program kończy się komunikatem `ERROR`.

Wyniki, które są w raportach, zapisałem w `wyniki/` (`openmp.txt`, `cuda.txt`, `cuda_rozmiary.txt`).

## 3. Na czym polega merge sort

Sortowanie przez scalanie: dwa **posortowane** ciągi łatwo połączyć w jeden posortowany. Wystarczy porównywać ich pierwsze elementy i brać mniejszy.

```
[3 8] + [1 5]  ->  1 (z prawego), 3 (z lewego), 5 (z prawego), 8 (z lewego)  ->  [1 3 5 8]
```

Wersja **bottom-up**, użyta w projekcie, robi to „od dołu”:

```
[5][2][8][1][9][3][7][4]       odcinki długości 1 są posortowane same z siebie
[2 5][1 8][3 9][4 7]           scal pary -> odcinki długości 2
[1 2 5 8][3 4 7 9]             -> długości 4
[1 2 3 4 5 7 8 9]              -> długości 8, koniec
```

Przejść jest `log₂ N`, a każde to jedno przejście po całej tablicy, więc złożoność wynosi O(N log N). Wybrałem bottom-up zamiast rekurencji, bo każde przejście to jedna prosta pętla, którą łatwo podzielić między wątki, i to identycznie na CPU i na GPU.

## 4. Jak to jest zaimplementowane

### Pliki

| Plik | Co zawiera |
|---|---|
| `src/mergepath.h` | **serce projektu**: scalanie z podziałem pracy (*merge path*), wspólne dla CPU i GPU |
| `src/common.h` | generowanie losowych danych i liczenie średniej oraz niepewności |
| `src/mergesort_omp.cpp` | etap 2: wersja OpenMP i pomiary dla 1–16 wątków |
| `src/mergesort_cuda.cu` | etap 3: wersja CUDA (jeden kernel i wiele kerneli), Thrust, pomiary |

### Dwie fazy (tak samo na CPU i GPU)

**Faza 1: małe kawałki w szybkiej pamięci.** Pierwsze przejścia scalają krótkie odcinki. Opłaca się je zrobić w małym kawałku tablicy, który mieści się w szybkiej pamięci:
- CPU: kawałek 32 768 liczb (128 KB) mieści się w cache L2 rdzenia. Każdy wątek bierze całe kawałki i sortuje je sam (`#pragma omp parallel for`).
- GPU: kafelek 1024 liczb w pamięci współdzielonej bloku. Blok 1024 wątków sortuje go razem.

**Faza 2: przejścia po całej tablicy.** Scalanie coraz dłuższych odcinków, aż zostanie jeden. Tu jest główny problem: **w ostatnim przejściu jest tylko jedna para do scalenia**. Gdyby każdy wątek dostał jedną parę, 15 z 16 wątków by czekało.

### Merge path – jak podzielić jedno scalanie między wiele wątków

Zamiast dzielić **wejście** (pary), dzielimy **wynik**: przy 2 wątkach i 8 elementach wątek 0 liczy wynik[0..3], a wątek 1 liczy wynik[4..7]. Wątek 1 musi tylko wiedzieć, od których miejsc w obu ciągach zaczyna się jego część. Znajduje to wyszukiwaniem binarnym (funkcja `coRank`):

```
a = [1 4 7 9]   b = [2 3 8 10]   wynik = [1 2 3 4 | 7 8 9 10]

wątek 1 zaczyna od pozycji 4: pierwsze 4 elementy wyniku (1 2 3 4) to 2 z a i 2 z b
-> wątek 1 zaczyna scalać od a[2] = 7 i b[2] = 8, i liczy 7 8 9 10
```

Dzięki temu w **każdym** przejściu każdy wątek ma dokładnie tyle samo pracy i wątki w ogóle się nie synchronizują w trakcie przejścia. Jedyna synchronizacja to czekanie na koniec przejścia.

Funkcja `mergePassRange(src, dst, n, width, początek, koniec)` liczy wybrany fragment wyniku jednego przejścia. Fragment może zaczynać się w środku scalania i obejmować kilka par. Ta sama funkcja jest wywoływana:
- na CPU: raz na wątek, fragment = N / liczba wątków,
- na GPU: raz na wątek GPU, fragment = 16 elementów.

### Sortowanie kafelka na GPU (faza 1)

W pamięci współdzielonej każdy wątek pilnuje jednego elementu i sam liczy, gdzie ten element trafi po scaleniu:

```
nowa pozycja = pozycja w swoim odcinku + ile elementów z sąsiedniego odcinka jest przed nim

[3 8] + [1 5]: element 8 -> pozycja 1 + 2 mniejsze po prawej (1, 5) = 3   -> [1 3 5 8], 8 na miejscu 3
```

Przy równych wartościach lewy odcinek idzie pierwszy (`<` po jednej stronie, `<=` po drugiej), więc dwa równe elementy nigdy nie trafią na to samo miejsce. Ostatni, niepełny kafelek jest dopełniany `INT_MAX`, a dopełnienie nie jest zapisywane z powrotem.

### Jeden kernel i wiele kerneli (etap 3)

Między przejściami fazy 2 wszystkie wątki GPU muszą poczekać, aż poprzednie przejście się skończy. Są dwa sposoby:

| | Wiele kerneli | Jeden kernel |
|---|---|---|
| Jak | osobny kernel na każde przejście (17 dla 50 mln) | jeden kernel kooperacyjny, przejścia oddziela `grid.sync()` |
| Synchronizacja | koniec kernela | `grid.sync()` (Cooperative Groups) |
| Bloki | tyle, ile trzeba (~12 tys.) | tylko tyle, ile GPU zmieści naraz (84), w pętli po pracy |
| Uruchomienie | `<<<bloki, wątki>>>` | `cudaLaunchCooperativeKernel` |

**Uwaga o interpretacji zadania:** „single kernel vs multiple kernels” zrozumiałem jako to samo sortowanie uruchomione jako jeden kernel albo jako seria kerneli. Gdyby prowadzący miał na myśli coś innego, np. kernel na 1 wątku GPU, daj znać, to dopiszę.

### Pomiary

- Dane: 50 mln losowych `int` ze stałym ziarnem, więc identyczne dane w każdym uruchomieniu i w obu wersjach.
- 10 powtórzeń każdego wariantu. W CUDA jest dodatkowo 1 rozgrzewka, której nie liczę, bo pierwsze uruchomienie ładuje kod na kartę.
- Mierzone jest samo sortowanie: na CPU `omp_get_wtime()`, na GPU `cudaEvent`. Kopiowanie CPU ↔ GPU jest mierzone osobno.
- **Niepewność** = odchylenie standardowe / √10, czyli standardowa niepewność średniej (typ A). Szczegóły niżej.

### Co znaczy niepewność

Każde uruchomienie trwa trochę inaczej: wpływają na to inne procesy, taktowanie procesora i stan cache. Dlatego każdą wersję mierzę 10 razy i liczę ([common.h](src/common.h), funkcja `stats`):

1. **Średnia** `t̄` = suma czasów / 10.
2. **Odchylenie standardowe** `s = √(Σ(tᵢ − t̄)² / (n − 1))` mówi, o ile **pojedynczy** pomiar zwykle różni się od średniej.
3. **Niepewność średniej** `u = s / √n` mówi, o ile może się mylić **sama średnia**. Średnia z 10 pomiarów jest √10 ≈ 3,16 razy pewniejsza niż jeden pomiar.

To ta sama „niepewność typu A” co na laborkach z fizyki. Wynik zapisuje się jako `0,01875 ± 0,00003 s`.

**Do czego się przydaje:** pokazuje, czy różnica między wersjami jest prawdziwa, czy to szum. Jeden kernel ma 0,01875 ± 0,00003 s, wiele kerneli 0,02017 ± 0,00018 s. Różnica wynosi 0,0014 s, czyli jest kilkadziesiąt razy większa od niepewności, więc jeden kernel naprawdę jest szybszy. Gdyby różnica była rzędu niepewności, nie dałoby się powiedzieć, która wersja wygrywa.

### Oprowadzenie po kodzie CUDA

Plik [src/mergesort_cuda.cu](src/mergesort_cuda.cu). Najlepiej czytać od `main`, a potem schodzić w dół.

**1. `main`: przygotowanie**

- Argumenty programu: N i liczba powtórzeń.
- Sprawdzenie, czy karta obsługuje *cooperative launch*. Bez tego wersja z jednym kernelem nie działa.
- `cudaOccupancyMaxActiveBlocksPerMultiprocessor` mówi, ile bloków po 1024 wątki mieści się naraz na jednym SM. Na RTX 5080 jest to 1, a SM jest 84, więc jeden kernel dostaje **84 bloki**. Dlaczego to ważne, wyjaśnia punkt 5.
- Losowe dane i wzorzec z `std::sort` do sprawdzania wyników.
- Trzy bufory na GPU:
  - `dInput` to oryginalne, nieposortowane dane, których nikt nie rusza;
  - `dData` to bufor, w którym trwa sortowanie;
  - `dTmp` to bufor pomocniczy, bo scalanie nie może pisać tam, skąd czyta.
- Osobny pomiar kopiowania CPU → GPU → CPU, żeby było wiadomo, ile kosztuje przesyłanie danych.
- Trzy pomiary: wiele kerneli, jeden kernel i thrust.

**2. `measure`: jak mierzę**

- Pętla zaczyna od `r = -1`. To rozgrzewka, której nie liczę, bo pierwsze uruchomienie jest wolniejsze (inicjalizacja, ładowanie kodu kernela).
- Przed każdym pomiarem kopiuję `dInput` do `dData`, czyli przywracam nieposortowane dane. Kopia idzie GPU → GPU, więc jest szybka.
- `cudaEvent` to stoper na GPU. Mierzy czas pracy karty, a nie czas wywołania funkcji na CPU, które jest asynchroniczne.
- Funkcja sortująca **zwraca wskaźnik na bufor z wynikiem**. Zależnie od tego, czy przejść było parzyście, czy nieparzyście wiele, wynik ląduje w `dData` albo w `dTmp`.
- Wynik wraca na CPU i jest porównywany z `std::sort`. Przy jakiejkolwiek różnicy program kończy się błędem.

**3. `sortTile`: faza 1, serce programu**

Jeden blok sortuje 1024 elementy w pamięci współdzielonej (`a` i `b` to tablice `__shared__`). Każdy wątek pilnuje **jednego** elementu.

- Wątek wczytuje swój element. W ostatnim, niepełnym kafelku brakujące miejsca wypełnia `INT_MAX`: te wartości trafią na koniec i nie są zapisywane z powrotem.
- Jest 10 przejść, o szerokościach 1, 2, 4, …, 512. W każdym wątek liczy, gdzie jego element wyląduje po scaleniu:
  `nowa pozycja = moja pozycja we własnym odcinku + ile elementów z sąsiedniego odcinka jest przede mną`.

Przykład dla `[5 2 8 1]`:

```
width=1, pary [5][2] i [8][1]:
  wątek z 5 (lewy):  pozycja 0 + ile w [2] jest < 5  = 0+1 = 1
  wątek z 2 (prawy): pozycja 0 + ile w [5] jest ≤ 2  = 0+0 = 0     -> [2 5 1 8]
width=2, para [2 5][1 8]:
  2 -> 0 + |{1}|   = 1      5 -> 1 + |{1}|   = 2
  1 -> 0 + 0       = 0      8 -> 1 + |{2,5}| = 3                   -> [1 2 5 8]
```

- Lewy odcinek liczy elementy `<` (`lowerBound`), prawy liczy `≤` (`upperBound`). Dzięki tej asymetrii dwa równe elementy nigdy nie trafią na tę samą pozycję, a ten z lewej zostaje pierwszy, więc sortowanie jest stabilne.
- `__syncthreads()`: wszyscy kończą przejście, zanim ktokolwiek zacznie następne.
- Zamiana `src` z `dst` (ping-pong) zamiast kopiowania.

**4. Wiele kerneli: `tileSortKernel`, `mergePassKernel`, `sortMultiKernel`**

- `tileSortKernel` uruchamia jeden blok na kafelek. Dla 50 mln to 48 829 bloków.
- W `mergePassKernel` każdy wątek liczy swoje 16 elementów wyniku przez `mergePassRange` z [mergepath.h](src/mergepath.h). Ta funkcja sama znajduje swoją parę odcinków, a wyszukiwaniem binarnym (`coRank`) miejsce startu.
- `sortMultiKernel`: CPU w pętli uruchamia jeden kernel na każde przejście (16 razy) i zamienia bufory. Uruchomienia są asynchroniczne: CPU tylko wrzuca je do kolejki, a GPU wykonuje je po kolei. **Koniec kernela jest barierą**, więc następne przejście nie ruszy, dopóki poprzednie nie skończy się w całości.

**5. Jeden kernel: `singleSortKernel`, `sortSingleKernel`**

Algorytm jest ten sam, tylko zamiast wielu uruchomień jest jedno, a barierą między przejściami jest `grid.sync()`. To synchronizacja **wszystkich wątków na całym GPU**, nie tylko w jednym bloku.

Haczyk: `grid.sync()` działa tylko wtedy, gdy wszystkie bloki są na karcie **jednocześnie**. Przy 48 829 blokach część czekałaby w kolejce na wolny SM, a bloki już działające czekałyby w `grid.sync()` na tamte, czyli nastąpiłoby **zakleszczenie**. Dlatego:

- uruchamiam tylko 84 bloki, tyle, ile karta mieści naraz, przez `cudaLaunchCooperativeKernel` (zwykłe `<<<>>>` nie gwarantuje, że wszystkie bloki będą aktywne naraz);
- każdy blok i wątek robi w pętli wiele porcji pracy: kafelki co 84 i fragmenty wyniku co `step`. Taki wzorzec to *grid-stride loop*.

CPU nie widzi, co działo się w kernelu. Żeby wiedzieć, w którym buforze jest wynik, `sortSingleKernel` liczy tę samą liczbę przejść co kernel.

**6. Reszta**

- `sortThrust`: gotowy `thrust::sort`, tylko jako punkt odniesienia.
- `CHECK`: każde wywołanie CUDA jest sprawdzane. Bez tego błąd GPU przechodzi po cichu i zamiast wyniku dostaje się śmieci.

## 5. Wyniki w skrócie (N = 50 mln)

| Wersja | Czas [s] | Względem 1 wątku |
|---|---:|---:|
| `std::sort` (1 wątek) | 2,867 | – |
| OpenMP, 1 wątek | 3,438 | 1× |
| OpenMP, 8 wątków | 0,516 | 6,7× |
| OpenMP, 16 wątków | 0,315 | 10,9× |
| CUDA, wiele kerneli | 0,0202 | 170× |
| CUDA, jeden kernel | 0,0188 | 183× |
| `thrust::sort` | 0,0058 | 590× |

## 6. Pytania, które mogą paść na prezentacji

**Dlaczego 16 wątków daje tylko ~11×, a nie 16×?**
Procesor ma 8 fizycznych rdzeni. Wątki 9–16 to SMT (hyperthreading) i dzielą rdzeń z innym wątkiem. Do tego faza 2 czyta i zapisuje całą tablicę w każdym przejściu, więc ogranicza ją przepustowość pamięci RAM, wspólna dla wszystkich rdzeni. Do 8 wątków efektywność wynosi 83–95%.

**Dlaczego 1 wątek jest wolniejszy od `std::sort`?**
`std::sort` to introsort, zoptymalizowany przez lata i działający w miejscu. Merge sort potrzebuje drugiego bufora i więcej ruchu w pamięci. Różnica to ~20%, a za to merge sort dobrze się zrównolegla.

**Dlaczego Thrust jest szybszy?**
`thrust::sort` dla liczb całkowitych używa **radix sorta**, który nie porównuje elementów i ma złożoność O(N). To inny algorytm, więc porównanie pokazuje „ile da się wycisnąć z GPU”, a nie konkurencyjny merge sort. Przy 1 mln elementów mój merge sort jest od Thrusta ~2,7× szybszy, bo Thrust ma stały narzut.

**Dlaczego jeden kernel jest szybszy, a przy 1 mln wolniejszy?**
Jeden kernel oszczędza 16 uruchomień kerneli, a `grid.sync()` jest tańsze niż koniec kernela i start następnego, stąd +5–10% przy dużych danych. Ale kernel kooperacyjny może mieć tylko tyle bloków, ile mieści się naraz na GPU (84 po 1024 wątki). Przy małych danych to ograniczenie i koszt `grid.sync()` przeważają.

**Co to jest merge path?**
Patrz punkt 4: dzielimy wynik na równe części i każdy wątek wyszukiwaniem binarnym znajduje, od którego miejsca w obu ciągach zaczyna. Wątki nie czekają na siebie i mają tyle samo pracy.

**Czy wynik jest poprawny / stabilny?**
Każdy wynik jest porównywany z `std::sort`, element po elemencie. Scalanie jest stabilne: przy równych wartościach pierwszeństwo ma lewy odcinek.

**Dlaczego kawałek 32 768 na CPU i 1024 na GPU?**
32 768 liczb to 128 KB, czyli z dwoma buforami 256 KB, co mieści się w 1 MB cache L2 rdzenia. 1024 to maksymalna liczba wątków w bloku GPU, przy 1 elemencie na wątek.

**Ile jest kerneli w wersji „wiele kerneli”?**
1 (faza 1) + log₂(N / 1024) przejść. Dla 50 mln: 1 + 16 = 17.
