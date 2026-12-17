#!/bin/bash


cmake --build ./build-tests -j

ctest --test-dir ./build-tests -R 'tensor' --output-on-failure
