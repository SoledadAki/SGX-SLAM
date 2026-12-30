# Build native CUDA C++ operator library for SGX-SLAM
# Default target: Jetson Orin NX / Orin Nano (Ampere sm_87, JetPack 5.x / CUDA 11.4)
# Override for other GPUs, e.g.: make ARCH=sm_86 CXX_HOST=g++

NVCC      ?= $(shell which nvcc 2>/dev/null || echo /usr/local/cuda/bin/nvcc)
ARCH      ?= sm_87
CXX_HOST  ?= $(shell which g++-9 2>/dev/null || which g++ 2>/dev/null)
TARGET    := libsgx_cuda.so
SRC       := sgx_cuda_kernels.cu

NVCC_FLAGS := -O3 -arch=$(ARCH) --shared -Xcompiler -fPIC -lcublas
ifneq ($(CXX_HOST),)
NVCC_FLAGS += -ccbin $(CXX_HOST)
endif

.PHONY: all clean

all: $(TARGET)

$(TARGET): $(SRC)
	$(NVCC) $(NVCC_FLAGS) $< -o $@
	@ls -lh $@

clean:
	rm -f $(TARGET)
