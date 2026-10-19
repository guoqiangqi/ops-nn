# Graph proto CMake integration tests

Run with `python -m unittest discover -s tests/ut/cmake -p test_merge_graph_headers.py -v`.

The tests configure and build the real `merge_graph_headers` CMake target, execute the full production `merge_proto.py` CLI, and use existing repository prototype headers. They cover an empty selection retaining common prototypes, a selected ReluGrad prototype merged with the common prototypes, and a genuinely missing selected header still failing. The fixtures use real repository headers and the complete production merge script; they do not execute an NPU. The pre-commit hook pins CMake 3.27.9.
