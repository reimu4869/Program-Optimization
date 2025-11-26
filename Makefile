CXX = g++
CC  = gcc

CXXFLAGS = -O3 -fopenmp -std=c++17 -Wall -I./generator -I./include
CFLAGS   = -O3 -fopenmp -std=c11   -Wall -I./generator -I./include

OPT_FLAGS = -pthread -march=native -funroll-loops -D_GLIBCXX_PARALLEL 

TARGET = bfsblitz

GENERATOR_SRC = \
    generator/graph_generator.c \
    generator/make_graph.c \
    generator/utils.c \
    generator/splittable_mrg.c 
    #generator/mrg_transitions.c

GENERATOR_OBJ = $(GENERATOR_SRC:.c=.o)

BFS_OBJ = bfs.o #bfs_parlay.o

all: $(TARGET)

# 最终链接
$(TARGET): $(GENERATOR_OBJ) $(BFS_OBJ)
	$(CXX) -o $(TARGET) $(GENERATOR_OBJ) $(BFS_OBJ) -fopenmp -g

# C 文件使用 gcc
generator/%.o: generator/%.c
	$(CC) $(CFLAGS) $(OPT_FLAGS) -c $< -o $@

# C++ 文件使用 g++
%.o: %.cpp
	$(CXX) $(CXXFLAGS) $(OPT_FLAGS) -c $< -o $@

clean:
	rm -f $(GENERATOR_OBJ) $(BFS_OBJ) $(TARGET)