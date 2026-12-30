# AeroEuler2D Makefile - Compile on login node (has /usr/include/c++/11)
# Usage:
#   source /home/apps/oneapi/2026.1/oneapi-vars.sh --force
#   make all

ifeq ($(origin CXX),default)
  CXX := mpiicpx
endif
CXXFLAGS_BASE := -std=c++17 -g -Wall -Wextra -I. -Icommon

BIN_DIR := ../bin

V0_FLAGS := -O2 -no-vec
V1_FLAGS := -O2
V2_FLAGS := -O3 -xCORE-AVX512 -qopt-zmm-usage=high -fp-model fast=1 -qopenmp-simd
V3_FLAGS := -O3 -xCORE-AVX512 -qopt-zmm-usage=high -fp-model fast=1 -qopenmp

TARGETS := $(BIN_DIR)/v0_baseline \
           $(BIN_DIR)/v1_soa_memory \
           $(BIN_DIR)/v2_avx512_simd \
           $(BIN_DIR)/v3_mpi_overlap_hybrid

.PHONY: all clean opt-report

all: $(TARGETS)

$(BIN_DIR)/v0_baseline: v0_baseline.cpp common/aero_common.hpp | $(BIN_DIR)
	$(CXX) $(CXXFLAGS_BASE) $(V0_FLAGS) $< -o $@

$(BIN_DIR)/v1_soa_memory: v1_soa_memory.cpp common/aero_common.hpp | $(BIN_DIR)
	$(CXX) $(CXXFLAGS_BASE) $(V1_FLAGS) $< -o $@

$(BIN_DIR)/v2_avx512_simd: v2_avx512_simd.cpp common/aero_common.hpp | $(BIN_DIR)
	$(CXX) $(CXXFLAGS_BASE) $(V2_FLAGS) $< -o $@

$(BIN_DIR)/v3_mpi_overlap_hybrid: v3_mpi_overlap_hybrid.cpp common/aero_common.hpp | $(BIN_DIR)
	$(CXX) $(CXXFLAGS_BASE) $(V3_FLAGS) $< -o $@

opt-report: v2_avx512_simd.cpp common/aero_common.hpp | $(BIN_DIR)
	@mkdir -p ../build
	$(CXX) $(CXXFLAGS_BASE) $(V2_FLAGS) -qopt-report=3 -qopt-report-file=../build/v2.optrpt v2_avx512_simd.cpp -o $(BIN_DIR)/v2_avx512_simd

$(BIN_DIR):
	mkdir -p $(BIN_DIR)

clean:
	rm -f $(TARGETS)
