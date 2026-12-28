UNAME_S := $(shell uname -s)
UNAME_M := $(shell uname -m)

PYTHON ?= python3
CXXFLAGS = -O3 -std=c++17 -Wall -Wextra -Iinclude -flto -fPIC

ifeq ($(UNAME_S),Darwin)
    CXX ?= clang++
    FRAMEWORKS = -framework Accelerate
    LDFLAGS = -shared -undefined dynamic_lookup
    CXXFLAGS += -DACCELERATE_NEW_LAPACK
    ifeq ($(UNAME_M),arm64)
        ARCH_FLAGS ?= -mcpu=native
        CXXFLAGS += $(ARCH_FLAGS) -ffast-math
    else
        ARCH_FLAGS ?= -march=native
        CXXFLAGS += $(ARCH_FLAGS) -ffast-math
    endif
    TARGET = libneuron_unified.dylib
else
    CXX ?= g++
    FRAMEWORKS =
    LDFLAGS = -shared
    ARCH_FLAGS ?= -march=native
    CXXFLAGS += $(ARCH_FLAGS) -ffast-math -pthread
    TARGET = libneuron_unified.so
endif

all: $(TARGET) benchmark_native validate_native

$(TARGET): src/spiking_network_unified.cpp include/simd_utils.h include/spiking_network_unified.h
	$(CXX) $(CXXFLAGS) $(LDFLAGS) src/spiking_network_unified.cpp -o $(TARGET) $(FRAMEWORKS)

benchmark_native: src/benchmark_native.cpp src/spiking_network_unified.cpp include/simd_utils.h include/spiking_network_unified.h
	$(CXX) $(CXXFLAGS) src/benchmark_native.cpp src/spiking_network_unified.cpp -o benchmark_native $(FRAMEWORKS)

validate_native: src/validate_native.cpp src/spiking_network_unified.cpp include/simd_utils.h include/spiking_network_unified.h
	$(CXX) $(CXXFLAGS) src/validate_native.cpp src/spiking_network_unified.cpp -o validate_native $(FRAMEWORKS)

test: all
	$(PYTHON) -m unittest discover -s tests -v

clean:
	rm -f $(TARGET) benchmark_native validate_native *.o

.PHONY: all test clean
