  mkdir -p build; cd build
  cmake ..; make -j 15
  python3 ../qbmmv3_custom_test.py
