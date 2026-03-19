  mkdir -p build; cd build
  cmake ..; make -j
  python3 ../qbmmv3_custom_test.py
