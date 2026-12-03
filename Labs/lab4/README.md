# Lab 4: czy liczba jest pierwsza

**Zadanie:** sprawdzić, czy liczba jest pierwsza. Trzeba przygotować dwie wersje: bez Unified Memory (`raw.cu`) i z nią (`unified.cu`).

Oba pliki powstały z przerobienia przykładów prowadzącego (tam była suma ciągu arytmetycznego). Obsługa błędów i struktura zostały takie same.

## Uruchomienie

```bash
nvcc raw.cu -o raw
nvcc unified.cu -o unified
echo 97 | ./raw
echo 97 | ./unified
```

Przykładowy wynik: `97 is prime`

## Jak działa

Liczba `n` jest pierwsza, jeśli nie dzieli się przez żadną liczbę od 2 do √n. Wystarczy sprawdzić do √n, bo każdy większy dzielnik ma swoją parę poniżej √n (np. 100 = 4 × 25).

1. CPU liczy `limit = √n` i uruchamia tyle wątków, żeby każdy dostał jeden dzielnik.
2. Każdy wątek sprawdza swój dzielnik: `divisor = numer wątku + 2`.
3. Jeśli `n % divisor == 0`, wątek ustawia flagę `isPrime = 0`.
4. Flaga startuje z wartością 1 (pierwsza). Jeśli żaden wątek jej nie zmieni, liczba jest pierwsza.

Wiele wątków może jednocześnie zapisać `0` do flagi, ale to nie problem: wszystkie zapisują tę samą wartość, więc nie trzeba atomic.

Liczby mniejsze od 2 program od razu odrzuca jako niepierwsze, bez uruchamiania GPU.

## Czym różnią się obie wersje

Różnią się tylko tym, jak flaga `isPrime` trafia na kartę i z powrotem.

| | raw.cu | unified.cu |
|---|---|---|
| Alokacja | `cudaMalloc` (pamięć tylko GPU) | `cudaMallocManaged` (wspólna dla CPU i GPU) |
| Ustawienie flagi na 1 | `cudaMemcpy` z CPU na GPU | zwykłe `*isPrime = 1` na CPU |
| Odczyt wyniku | `cudaMemcpy` z GPU na CPU | `cudaDeviceSynchronize()`, potem zwykły odczyt |

Z Unified Memory kod jest krótszy, bo CUDA sama przenosi dane tam, gdzie są potrzebne.

## Sprawdzone przypadki (RTX 5080)

| Liczba | Wynik |
|---|---|
| 1 | not prime |
| 2 | prime |
| 97 | prime |
| 1000000007 (10⁹+7) | prime |
| 999999999989 | prime |
| 1000000000000 (10¹²) | not prime |
| 4294967297 (2³²+1) | not prime (= 641 × 6700417) |

Obie wersje dają identyczne wyniki. Liczba jest wczytywana jako `long long`, więc działa do około 9 × 10¹⁸.
