# Lab 1: średnia z N losowych liczb

**Zadanie:** policzyć średnią z N losowych liczb całkowitych z przedziału <A;B>. Trzeba przygotować dwie wersje: bez pamięci współdzielonej (`raw.cu`) i z nią (`shared.cu`).

Oba pliki powstały z przerobienia przykładów prowadzącego (tam był histogram). Struktura, nazwy zmiennych i pomiar czasu zostały takie same.

## Uruchomienie

```bash
nvcc raw.cu -o raw
nvcc shared.cu -o shared
echo "10000000 0 100" | ./raw      # N A B
echo "10000000 0 100" | ./shared
```

N musi zmieścić się w `int` i w pamięci karty: rozsądnie do około 1 mld.

## Przykładowy wynik

```
The kernel will run with: 9766 blocks
GPU average = 50.494158
CPU average = 50.494158
Kernel time: 0.245 ms
Total time (with memory copies): 3.775 ms
```

- **GPU average**: średnia policzona na karcie, czyli wynik zadania.
- **CPU average**: ta sama średnia policzona pętlą na CPU, tylko do sprawdzenia. Jeśli obie są równe, kernel liczy dobrze.
- **Kernel time**: sam kernel.
- **Total time**: całość, razem z kopiowaniem danych na kartę i z powrotem.

## Jak działa

### raw.cu: bez pamięci współdzielonej

Każdy wątek bierze jedną liczbę i dodaje ją do jednej globalnej sumy przez `atomicAdd`.

`atomicAdd` jest potrzebny, bo dodanie to 3 kroki (odczyt, dodanie, zapis). Bez niego dwa wątki mogłyby jednocześnie odczytać tę samą sumę i jedno dodanie by przepadło. `atomicAdd` wykonuje te kroki jako jedną nierozdzielną instrukcję sprzętową. To nie mutex, ale skutek jest podobny: wątki piszące pod ten sam adres czekają w kolejce.

Wada: 10 mln wątków stoi w kolejce do **jednej** zmiennej.

### shared.cu: z pamięcią współdzieloną

1. Każdy blok (1024 wątki) kopiuje swoje liczby do szybkiej pamięci współdzielonej bloku.
2. Wątki sumują je parami: 1024 → 512 → 256 → … → 1. Każdy wątek pisze w inne miejsce, więc nie trzeba atomic, tylko `__syncthreads()`, żeby poczekać na resztę bloku.
3. Jeden wątek na blok robi `atomicAdd` do globalnej sumy.

Zamiast 10 mln operacji atomowych jest ich tylko **9766**, po jednej na blok.

## Wyniki (RTX 5080, N = 10 mln)

| Wersja | Kernel time | Total time |
|---|---|---|
| raw | ~4,5 ms | ~8 ms |
| shared | **~0,25 ms** | ~3,8 ms |

Sam kernel shared jest kilkanaście razy szybszy. W całkowitym czasie różnica jest mniejsza, bo większość zajmuje kopiowanie danych, które w obu wersjach jest takie samo.

Pierwsze uruchomienie bywa wolniejsze (karta ładuje kod kernela), więc warto odpalić program 2–3 razy.

## Szczegóły

- **Suma jest 64-bitowa** (`unsigned long long`), bo przy milionach liczb `int` by się przepełnił.
- **Liczby ujemne też działają.** `atomicAdd` nie ma wersji dla `long long` ze znakiem, więc dodaję jako `unsigned long long`. Arytmetyka bez znaku działa modulo 2⁶⁴, więc dodanie `-5` daje ten sam efekt co odjęcie 5. Na końcu rzutuję sumę z powrotem na `long long`.
