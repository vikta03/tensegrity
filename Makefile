CXX      ?= g++
TARGET   ?= tensegrity
ARCH     ?= native
CXXFLAGS := -std=c++20 -O3 -DNDEBUG -flto -pthread \
            -DCADENZA_V2_TM -DC4_TM_SAFE \
            -DS1A_BUGFIX -DS1B_CORRHIST -DS1B_V2 \
            -DCADENZA_ID_NAME='"Tensegrity 4.1"' \
            -Isrc

ifeq ($(ARCH),native)
  CXXFLAGS += -march=native
  ifneq ($(filter x86_64 amd64,$(shell uname -m 2>/dev/null)),)
    CXXFLAGS += -DOPT_PEXT
  endif
else ifeq ($(ARCH),avxvnni)
  CXXFLAGS += -march=haswell -mavxvnni -mtune=generic -DOPT_PEXT
else ifeq ($(ARCH),avx2)
  CXXFLAGS += -march=haswell -mtune=generic -DOPT_PEXT
else ifeq ($(ARCH),avx2-nopext)
  CXXFLAGS += -march=haswell -mtune=generic
else ifeq ($(ARCH),portable)
  CXXFLAGS +=
endif

SRCS := src/bitboard.cpp src/main.cpp src/movegen.cpp src/movepick.cpp \
        src/nnue_v2.cpp src/position.cpp src/search.cpp src/timeman.cpp \
        src/tt.cpp src/uci.cpp

.PHONY: all verify clean

all: $(TARGET)

$(TARGET): $(SRCS)
	$(CXX) $(CXXFLAGS) $(SRCS) -o $(TARGET)

verify: $(SRCS)
	$(CXX) $(filter-out -O3 -DNDEBUG -flto,$(CXXFLAGS)) -O2 -g $(SRCS) -o $(TARGET)-verify

clean:
	rm -f $(TARGET) $(TARGET)-verify $(TARGET).exe
