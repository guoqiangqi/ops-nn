mv main.cpp.bak main.cpp
mkdir build -p; cd build
cmake ..; make -j
./qbmmv3_tiling_runner
