SHELL := /usr/bin/env bash
MAKEFLAGS += -r
.SUFFIXES:

NCCLDIR ?= ../../../../..
COCCL_ROOT ?= ../../..
BUILDDIR ?= $(abspath $(NCCLDIR)/build)
SUBOBJDIR ?= $(BUILDDIR)/obj/coccl-extend/compressor_plugin
CMAKE ?= cmake
COCCL_CMAKE_JOBS ?= $(shell nproc 2>/dev/null || echo 8)

# Codec source tree and GPU arch. The codec is HIP-ported and lives outside
# this repository; point DIETGPU_SRC_ROOT elsewhere if it is checked out
# somewhere else.
DIETGPU_SRC_ROOT ?= /root/dietgpu
HIP_ARCH ?= gfx936

OBJDIR := $(SUBOBJDIR)/dietgpu/cmake
LIBDIR := $(SUBOBJDIR)/libcompress
PLUGIN_SO := $(LIBDIR)/libdietgpu.so

all: dietgpu.build

.PHONY: dietgpu.configure dietgpu.build clean
dietgpu.configure:
	@mkdir -p $(OBJDIR) $(LIBDIR)
	$(CMAKE) -S . -B $(OBJDIR) \
	  -DCMAKE_BUILD_TYPE=Release \
	  -DDIETGPU_SRC_ROOT=$(DIETGPU_SRC_ROOT) \
	  -DCMAKE_LIBRARY_OUTPUT_DIRECTORY=$(abspath $(LIBDIR)) \
	  -DCMAKE_ARCHIVE_OUTPUT_DIRECTORY=$(abspath $(OBJDIR)/lib) \
	  -DCOCCL_INCLUDE_DIR=$(abspath $(COCCL_ROOT)/include) \
	  -DCOCCL_NCCL_INCLUDE_DIR=$(abspath $(BUILDDIR)/include) \
	  -DCMAKE_HIP_ARCHITECTURES=$(HIP_ARCH)

dietgpu.build: dietgpu.configure
	+$(CMAKE) --build $(OBJDIR) --target dietgpu \
	  --parallel $(COCCL_CMAKE_JOBS)
	@test -f $(PLUGIN_SO)

clean:
	rm -rf $(SUBOBJDIR)/dietgpu
	rm -f $(PLUGIN_SO)
