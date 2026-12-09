#!/bin/bash
# Copies the files for eNauczanie into do_wyslania/etap2 and do_wyslania/etap3.
# Stage 3: eNauczanie does not accept .cu, so mergesort_cuda.cu is copied as mergesort_cuda.c
cd "$(dirname "$0")"
rm -rf do_wyslania
mkdir -p do_wyslania/etap2 do_wyslania/etap3

cp Raport_etap2.odt src/mergesort_omp.cpp src/common.h src/mergepath.h do_wyslania/etap2/
cp Raport_etap3.odt src/common.h src/mergepath.h do_wyslania/etap3/
cp src/mergesort_cuda.cu do_wyslania/etap3/mergesort_cuda.c

ls -R do_wyslania
