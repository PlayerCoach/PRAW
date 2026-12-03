# Lab 7: CUDA + OpenMP razem – zbiór Mandelbrota

**Zadanie:** dowolny problem, który zyskuje na użyciu CUDA i OpenMP jednocześnie, inny niż przykład. Przykład prowadzącego (`sample.c`, `sample.cu`) sprawdzał, czy liczba jest pierwsza, i został bez zmian.

**Wybrany problem:** obraz zbioru Mandelbrota 2048×2048. Każdy piksel liczy się niezależnie, a obliczenia są ciężkie (do 2000 iteracji na piksel), więc i GPU, i wiele rdzeni CPU mają tu co robić.

## Pliki

| Plik | Co zawiera |
|---|---|
| `mandelbrot.h` | funkcja liczenia jednego piksela, wspólna dla CPU i GPU |
| `mandelbrot.cu` | część CUDA: kernel i funkcje wywoływane z C |
| `main.c` | część OpenMP: 4 tryby liczenia i porównanie czasów |

## Uruchomienie

Tak samo jak przykład z PDF-a:

```bash
nvcc -c mandelbrot.cu -o mandelbrot.o
nvcc -Xcompiler -fopenmp main.c mandelbrot.o -o mandelbrot
./mandelbrot
```

## Przykładowy wynik

```
Image 2048x2048, max 2000 iterations, 16 CPU threads (15 in GPU + OpenMP)

CPU 1 thread:     7587.8 ms
CPU OpenMP:        497.7 ms  (15.2x)
GPU:                50.0 ms  (151.7x)  different pixels: 380
GPU + OpenMP:       44.0 ms  (172.3x)  different pixels: 342

In GPU + OpenMP the GPU computed 1408 of 2048 rows, CPU the rest
```

## Jak działa

Program liczy ten sam obraz na 4 sposoby i porównuje czasy:

1. **CPU, 1 wątek**: punkt odniesienia; ten obraz służy też do sprawdzania pozostałych.
2. **CPU, OpenMP**: `parallel for schedule(dynamic)` po wierszach. `dynamic`, bo wiersze w środku obrazu liczą się dużo dłużej niż na brzegach, więc stały podział dałby jednym wątkom dużo więcej pracy niż innym.
3. **GPU**: jeden wątek CUDA na piksel, obraz liczony porcjami po 128 wierszy.
4. **GPU + OpenMP razem**: wspólny licznik wierszy, z którego każdy bierze kolejną pracę:
   - wątek OpenMP nr 0 obsługuje GPU i bierze duże porcje (128 wierszy),
   - pozostałe wątki liczą na CPU po jednym wierszu,
   - licznik jest chroniony przez `#pragma omp atomic capture`.

   Kto skończy, ten bierze następne wiersze, więc szybsze GPU samo dostaje więcej pracy (tu ~1400 z 2048 wierszy) i nikt nie czeka bezczynnie. Nie trzeba ręcznie ustalać, ile ma liczyć CPU, a ile GPU.

## Decyzje i dlaczego

| Decyzja | Dlaczego |
|---|---|
| Mandelbrot | Piksele są niezależne i obliczeniowo ciężkie, więc GPU daje ogromny zysk. Problem jest też wyraźnie inny niż przykład. |
| Wspólna funkcja w `mandelbrot.h` (`__host__ __device__`) | CPU i GPU liczą dokładnie ten sam kod, więc wyniki można porównać. |
| Pamięć GPU alokowana raz (`gpuInit`) | Alokacja przy każdej porcji kosztowałaby więcej niż liczenie. |
| Pierwsze wywołanie GPU poza pomiarem | Pierwsze wywołanie CUDA inicjalizuje kartę (kilkadziesiąt ms), co zafałszowałoby czas. |
| W trybie hybrydowym 15 wątków zamiast 16 | Przy wszystkich 16 zajętych wątek sterujący GPU czeka na przydział procesora, a GPU stoi bezczynnie. Hybryda była wtedy wolniejsza od samego GPU. Z jednym wolnym wątkiem jest stabilnie szybsza. |

## Wyniki (RTX 5080 + Ryzen 7 9800X3D)

| Tryb | Czas | Przyspieszenie |
|---|---|---|
| CPU, 1 wątek | ~7600 ms | 1× |
| CPU, OpenMP (16 wątków) | ~500 ms | ~15× |
| GPU | ~50–55 ms | ~140–150× |
| **GPU + OpenMP** | **~44–46 ms** | **~165–172×** |

**Dlaczego hybryda daje tylko ~10% więcej niż samo GPU:** GPU jest około 10× szybsze niż wszystkie rdzenie CPU razem, więc CPU może dorzucić najwyżej około 1/11 pracy. Teoretyczne minimum to 1 / (1/50 + 1/500) ≈ 45 ms, a wynik ~44–46 ms jest praktycznie w tym punkcie.

## „different pixels” – skąd różnice

Kilkaset z 4,2 mln pikseli (< 0,01%) ma na GPU inną liczbę iteracji niż na CPU. To nie błąd: GPU liczy `x*x - y*y + cx` jedną instrukcją FMA (mnożenie i dodawanie z jednym zaokrągleniem), a CPU osobno. Różnica na ostatnim bicie wyniku czasem zmienia liczbę iteracji dla punktów leżących tuż na granicy zbioru.

Po kompilacji z `nvcc -fmad=false` (bez FMA) różnic jest 0, ale GPU jest wtedy około 10% wolniejsze, dlatego zostawiłem domyślne ustawienia.
