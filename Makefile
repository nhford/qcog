NVCC ?= nvcc
NVCCFLAGS ?= -std=c++17
NVCC_HOST_COMPILER ?= g++-11
PYTHON ?= python3
QCEC_PYTHON ?= .venv-qcec/bin/python
INPUT ?= benchmarks/small/tof_3.qasm

.PHONY: all run draw benchmark serve-site
.DELETE_ON_ERROR:

all: qcog

qcog: src/main.cpp src/circuit.cpp src/qasm.cpp src/optimizer.cu src/circuit.h src/qasm.h src/optimizer.h
	$(NVCC) -ccbin $(NVCC_HOST_COMPILER) $(NVCCFLAGS) src/main.cpp src/circuit.cpp src/qasm.cpp src/optimizer.cu -o $@

run: qcog
	./qcog -f "$(INPUT)" > output.qasm

draw: run
	$(PYTHON) draw_circuit.py output.qasm circuit.png

benchmark: qcog
	$(PYTHON) benchmarks/run_optimizer_benchmarks.py --binary ./qcog --input-dir benchmarks --output optimizer_results.csv

serve-site:
	BUNDLE_GEMFILE=pages/Gemfile bundle exec jekyll serve

CXX ?= c++
.PHONY: test test-gpu test-all test-commutation test-phase-merge test-equivalence test-fused
test-equivalence:
	$(QCEC_PYTHON) -m unittest discover -s tests -p 'test_equivalence.py' -v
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

test-fused: tests/fused_rewrite_test
	./tests/fused_rewrite_test

test-all: test test-gpu

tests/gpu_test: tests/gpu_test.cu src/circuit.cpp src/qasm.cpp src/optimizer.cu src/circuit.h src/qasm.h src/optimizer.h
	$(NVCC) -ccbin $(NVCC_HOST_COMPILER) $(NVCCFLAGS) -Isrc src/circuit.cpp src/qasm.cpp src/optimizer.cu tests/gpu_test.cu -o $@

tests/commutation_test: tests/commutation_test.cu src/circuit.cpp src/qasm.cpp src/optimizer.cu src/circuit.h src/qasm.h src/optimizer.h
	$(NVCC) -ccbin $(NVCC_HOST_COMPILER) $(NVCCFLAGS) -Isrc src/circuit.cpp src/qasm.cpp tests/commutation_test.cu -o $@

tests/phase_merge_test: tests/phase_merge_test.cu src/circuit.cpp src/qasm.cpp src/optimizer.cu src/circuit.h src/qasm.h src/optimizer.h
	$(NVCC) -ccbin $(NVCC_HOST_COMPILER) $(NVCCFLAGS) -Isrc src/circuit.cpp src/qasm.cpp tests/phase_merge_test.cu -o $@

tests/fused_rewrite_test: tests/fused_rewrite_test.cu src/circuit.cpp src/qasm.cpp src/optimizer.cu src/circuit.h src/qasm.h src/optimizer.h
	$(NVCC) -ccbin $(NVCC_HOST_COMPILER) $(NVCCFLAGS) -Isrc src/circuit.cpp src/qasm.cpp tests/fused_rewrite_test.cu -o $@
