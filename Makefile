CMAKE ?= cmake
BUILD_DIR ?= build-agentari
BUILD_TYPE ?= Release
BUILD_JOBS ?= $(shell getconf _NPROCESSORS_ONLN 2>/dev/null || printf '2')

.PHONY: all console app test clean run

# The default target is the SDL-free, SSH-friendly build so `make` works on a
# disconnected machine with only a C++20 compiler and CMake installed.
all: console

console:
	$(CMAKE) -S . -B "$(BUILD_DIR)" -DCMAKE_BUILD_TYPE="$(BUILD_TYPE)" -DAGENTARI_BUILD_APP=OFF
	$(CMAKE) --build "$(BUILD_DIR)" --parallel "$(BUILD_JOBS)"

app:
	$(CMAKE) -S . -B "$(BUILD_DIR)" -DCMAKE_BUILD_TYPE="$(BUILD_TYPE)" -DAGENTARI_BUILD_APP=ON
	$(CMAKE) --build "$(BUILD_DIR)" --target agent-ari --parallel "$(BUILD_JOBS)"

test: console
	ctest --test-dir "$(BUILD_DIR)" --output-on-failure

run: console
	./"$(BUILD_DIR)"/agentari-console

clean:
	$(CMAKE) --build "$(BUILD_DIR)" --target clean
