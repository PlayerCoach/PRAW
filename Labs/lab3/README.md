# Lab 3: quicksort z dynamic parallelism

**Zadanie:** zaimplementować quicksort z użyciem dynamic parallelism, czyli kernela, który sam uruchamia kolejne kernele bez udziału CPU.

Rozwiązanie jest w pliku `quicksort.cu`. Przykłady prowadzącego (`dynamic_parallelism.cu`, `integration.cu`, `flat-comp-cdp.cu`) są bez zmian.

## Uruchomienie

```bash
nvcc -rdc=true quicksort.cu -o quicksort
./quicksort
```

Flaga `-rdc=true` jest wymagana: bez niej kernel nie może uruchamiać innych kerneli.

## Jak działa

1. CPU uruchamia jeden kernel dla całej tablicy (100 000 liczb).
2. Kernel wybiera pivot (element środkowy) i przestawia tablicę: mniejsze na lewo, większe na prawo.
3. Kernel **sam uruchamia 2 kernele potomne**, jeden dla lewej i jeden dla prawej połowy. Każdy dostaje osobny strumień, więc obie połowy sortują się jednocześnie.
4. Każdy potomek robi to samo, rekurencyjnie, aż kawałki będą małe.
5. Na końcu CPU sprawdza, czy tablica jest posortowana.

## Decyzje i dlaczego

| Decyzja | Dlaczego |
|---|---|
| Kawałki poniżej 32 elementów idą do insertion sorta | Uruchomienie kernela dla kilku liczb kosztuje więcej niż samo sortowanie. |
| Limit głębokości 16 (`MAX_DEPTH`) | GPU ma sprzętowy limit zagnieżdżania kerneli (24 poziomy). Przy pechowym pivocie rekurencja mogłaby go przekroczyć, więc głębsze poziomy kończą się insertion sortem. |
| Podniesiony `cudaLimitDevRuntimePendingLaunchCount` | Domyślnie GPU trzyma w kolejce tylko 2048 oczekujących kerneli, a tutaj może ich być dużo więcej. |
| Brak `cudaDeviceSynchronize` w kernelu | Rodzic nie musi czekać na dzieci, bo każde sortuje inny kawałek tablicy. Jeden `cudaDeviceSynchronize` na CPU czeka na całe drzewo kerneli. Synchronizacja w kernelu jest wycofana od CUDA 12. |

## Wydajność

Każdy kernel działa na **1 wątku**, a samo dzielenie tablicy odbywa się po kolei. Równoległość bierze się tylko z tego, że wiele kerneli działa jednocześnie.

To klasyczne podejście z przykładów NVIDII, ale wolne: około 175 ms dla 100 tys. liczb na RTX 5080, podczas gdy zwykły `qsort` na CPU zrobiłby to w kilka ms. Zadanie demonstruje mechanizm dynamic parallelism, a nie szybkie sortowanie.
