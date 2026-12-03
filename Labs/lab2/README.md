# Lab 2: histogram

**Zadanie:** wylosować N liczb z przedziału <0;MAX> i policzyć, ile razy wystąpiła każda z nich (histogram). Trzeba przygotować dwie wersje: bez strumieni (`default.cu`) i ze strumieniami (`streams.cu`).

## Uruchomienie

```bash
nvcc default.cu -o default
nvcc streams.cu -o streams
./default
./streams
```

## Przykładowy wynik

```
0 occurs 98789 times
1 occurs 98731 times
...
100 occurs 98731 times
Found 10000000 total numbers
Kernel execution time: 13.448 ms
```

Każda liczba wypada około 99 tys. razy (10 mln / 101 możliwych wartości). „Found 10000000 total numbers” to suma wszystkich kubełków: jeśli równa się N, nic się nie zgubiło.

## Co zmieniłem w przykładach

Przykład prowadzącego liczył tylko parzyste i nieparzyste, czyli histogram z 2 kubełkami. Wystarczyło zamienić liczniki na tablicę:

1. **Kernel**: każdy wątek dolicza swoją liczbę do jej kubełka.
   ```c
   // było:
   if(matrix[my_index] % 2) atomicAdd(odd, 1);
   else                     atomicAdd(even, 1);

   // jest:
   atomicAdd(&histogram[matrix[my_index]], 1);
   ```
2. **Przedział**: `#define MAX 100`, losowanie przez `rand()%(MAX+1)`.
3. **Pamięć**: zamiast `hEven`/`hOdd` i `dEven`/`dOdd` jedna tablica `hHistogram`/`dHistogram` o rozmiarze `MAX+1`.
4. **Wypisanie**: pętla po wszystkich kubełkach i suma kontrolna.
5. **Tylko w `streams.cu`**: usunięty zbędny `malloc` dla `hMatrix`. Był od razu nadpisywany przez `cudaMallocHost`, więc pamięć wyciekała.

Logika strumieni została bez zmian.

## Czym różnią się obie wersje

- **default.cu**: najpierw kopiuje wszystkie dane na kartę, potem liczy. Kroki idą jeden po drugim.
- **streams.cu**: dzieli dane na 4 kawałki, każdy w osobnym strumieniu (`cudaMemcpyAsync` + kernel). Gdy kawałek 1 jest liczony, kawałek 2 się kopiuje, więc kopiowanie i liczenie nakładają się w czasie. Dane na CPU są w pamięci przypiętej (`cudaMallocHost`), bez której kopiowanie asynchroniczne by nie działało.

## Wyniki (RTX 5080, N = 10 mln)

| Wersja | Czas (z kopiowaniem) |
|---|---|
| default | ~13 ms |
| streams | ~11 ms |

Tutaj „Kernel execution time” obejmuje też kopiowanie i tak ma być: strumienie przyspieszają właśnie kopiowanie razem z liczeniem. Sam kernel w obu wersjach jest taki sam.
