NVCC ?= nvcc
NVCCFLAGS ?= -std=c++17
NVCC_HOST_COMPILER ?= g++-11
PYTHON ?= python3
INPUT ?= benchmarks/small/tof_3.qasm
CIRCUIT_LIMIT ?= 50
LINK_TRIALS ?= 4
LOG_SCALE ?= 0

ifeq ($(LOG_SCALE),1)
TIMELINE_SCALE_FLAG := --log-scale
TIMELINE_OUTPUT := results/thread_timeline_log.svg
else
TIMELINE_SCALE_FLAG :=
TIMELINE_OUTPUT := results/thread_timeline.svg
endif

.PHONY: all run draw benchmark optimize link-benchmark timeline serve-site
.DELETE_ON_ERROR:

all: qcog

qcog: src/main.cpp src/circuit.cpp src/qasm.cpp src/optimizer.cu src/circuit.h src/qasm.h src/optimizer.h
	$(NVCC) -ccbin $(NVCC_HOST_COMPILER) $(NVCCFLAGS) src/main.cpp src/circuit.cpp src/qasm.cpp src/optimizer.cu -o $@

run: qcog
	./qcog -f "$(INPUT)" > output.qasm

draw: run
	$(PYTHON) draw_circuit.py output.qasm circuit.png

benchmark: qcog
	$(PYTHON) benchmarks/run_optimizer_benchmarks.py --binary ./qcog --input-dir benchmarks --output optimizer_results.csv --limit "$(CIRCUIT_LIMIT)"

optimize: qcog
	$(PYTHON) benchmarks/run_optimizer_benchmarks.py --binary ./qcog --input-dir benchmarks --output optimizer_results.csv --limit "$(CIRCUIT_LIMIT)" --save-qasm-dir results/optimized

link-benchmark: qcog
	$(PYTHON) benchmarks/run_link_benchmark.py --binary ./qcog --input-dir benchmarks --limit "$(CIRCUIT_LIMIT)" --trials "$(LINK_TRIALS)" --output-dir results/link-benchmark

timeline: qcog
	@test -n "$(CIRCUIT)" || (echo "Usage: make timeline CIRCUIT=benchmarks/small/circuit.qasm" && exit 1)
	$(PYTHON) benchmarks/run_optimizer_benchmarks.py --binary ./qcog --circuit "$(CIRCUIT)" --output /tmp/qcog_timeline_results.csv --timeline results/thread_timeline.csv
	$(PYTHON) benchmarks/plot_thread_timeline.py results/thread_timeline.csv --output "$(TIMELINE_OUTPUT)" $(TIMELINE_SCALE_FLAG)

serve-site:
	cd pages && bundle exec jekyll serve --destination ../_site

CXX ?= c++
.PHONY: test test-gpu test-all test-commutation test-phase-merge
test: tests/qasm_test
	./tests/qasm_test benchmarks/small/tof_*.qasm benchmarks/small/vqe_4.qasm

tests/qasm_test: tests/qasm_test.cpp src/circuit.cpp src/qasm.cpp src/circuit.h src/qasm.h
	$(CXX) -std=c++17 -Wall -Wextra -Isrc src/circuit.cpp src/qasm.cpp tests/qasm_test.cpp -o $@

test-gpu: tests/gpu_test tests/commutation_test tests/phase_merge_test
	./tests/gpu_test benchmarks/hadamard/*.qasm
	./tests/commutation_test
	./tests/phase_merge_test

test-commutation: tests/commutation_test
	./tests/commutation_test

test-phase-merge: tests/phase_merge_test
	./tests/phase_merge_test

test-all: test test-gpu

tests/gpu_test: tests/gpu_test.cu src/circuit.cpp src/qasm.cpp src/optimizer.cu src/circuit.h src/qasm.h src/optimizer.h
	$(NVCC) -ccbin $(NVCC_HOST_COMPILER) $(NVCCFLAGS) -Isrc src/circuit.cpp src/qasm.cpp src/optimizer.cu tests/gpu_test.cu -o $@

tests/commutation_test: tests/commutation_test.cu src/circuit.cpp src/qasm.cpp src/optimizer.cu src/circuit.h src/qasm.h src/optimizer.h
	$(NVCC) -ccbin $(NVCC_HOST_COMPILER) $(NVCCFLAGS) -Isrc src/circuit.cpp src/qasm.cpp tests/commutation_test.cu -o $@

tests/phase_merge_test: tests/phase_merge_test.cu src/circuit.cpp src/qasm.cpp src/optimizer.cu src/circuit.h src/qasm.h src/optimizer.h
	$(NVCC) -ccbin $(NVCC_HOST_COMPILER) $(NVCCFLAGS) -Isrc src/circuit.cpp src/qasm.cpp tests/phase_merge_test.cu -o $@
