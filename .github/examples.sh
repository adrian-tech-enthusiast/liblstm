#!/bin/bash
#
# +----------------------------------------------------------------------+
# | Copyright 2024-2026 Adrián Morelos                                   |
# +----------------------------------------------------------------------+
# | This source file is subject to the Apache License 2.0 that is        |
# | bundled with this package in the file LICENSE, and is available      |
# | through the World Wide Web at                                        |
# | <https://www.apache.org/licenses/LICENSE-2.0>.                       |
# |                                                                      |
# | SPDX-License-Identifier: Apache-2.0                                  |
# +----------------------------------------------------------------------+
# | Author: Adrián Morelos <https://github.com/adrian-tech-enthusiast>   |
# +----------------------------------------------------------------------+

# @file examples.sh
# @brief Compiles the examples with the library, and runs each one with two seeds, all at the same time.
#
# An example fails when too few of its answers are right: 950 of 1,000 for examples/add_text.c, and
# 190 of 200 for examples/read_numbers.c. It also fails when it takes longer than a minute.
# Run .github/build.sh first: it builds the library, and gets the libraries of .github/deps.txt.
#
# @usage
#   .github/examples.sh

EXAMPLES=(add_text read_numbers);   # The programs in the folder examples/.
EXAMPLE_SECONDS=60;                 # The time that one run may take.
SEEDS=(1 2);                        # One run of each example for each.

# Find the library, and the libraries it needs.
script_path=$(readlink -f "$0");
github_path=$(dirname "$script_path");
PROJECT_PATH=$(dirname "$github_path");
pins_path="$PROJECT_PATH/build/deps/unit-tests";
output_path="$PROJECT_PATH/build/examples";
if [ ! -f "$PROJECT_PATH/bin/liblstm.so" ] || [ ! -d "$pins_path/tests/lib" ]; then
  echo "Error: the library is not built. Run .github/build.sh first." >&2;
  exit 1;
fi;
mkdir -p "$output_path" || exit 1;

# Compile each one. Three of the libraries belong to the examples only, and stand with those of the
# tests.
for example in "${EXAMPLES[@]}"; do
  "${CC:-gcc}" -std=c11 -O2 -Wall -Wextra -Werror \
    -I"$PROJECT_PATH/include" -I"$pins_path/include" -I"$pins_path/tests/include" \
    -o "$output_path/$example" "$PROJECT_PATH/examples/$example.c" \
    -L"$PROJECT_PATH/bin" -L"$pins_path/lib" -L"$pins_path/tests/lib" \
    -llstm -ltraining -ladamw -ldataset -ldense -lparameter -lmatrixmath_serializer -ljson -lfile -lstr -lmatrixmath -lprng -lallocator -lm;
  if [ $? -ne 0 ]; then
    echo "Error: examples/$example.c did not compile." >&2;
    exit 1;
  fi;
done;

# Run each one with each seed, and wait for all of them.
export LD_LIBRARY_PATH="$PROJECT_PATH/bin:$pins_path/lib:$pins_path/tests/lib";
runs=();
process_ids=();
for example in "${EXAMPLES[@]}"; do
  for seed in "${SEEDS[@]}"; do
    timeout "$EXAMPLE_SECONDS" "$output_path/$example" "$seed" > "$output_path/$example $seed.txt" &
    runs+=("$example $seed");
    process_ids+=("$!");
  done;
done;
failed_count=0;
for index in "${!runs[@]}"; do
  run=${runs[$index]};
  wait "${process_ids[$index]}";
  status=$?;
  echo "$run:";
  cat "$output_path/$run.txt";
  if [ "$status" -eq 124 ]; then
    echo "Error: $run took longer than $EXAMPLE_SECONDS seconds." >&2;
    failed_count=$((failed_count + 1));
  elif [ "$status" -ne 0 ]; then
    echo "Error: $run ended with $status." >&2;
    failed_count=$((failed_count + 1));
  fi;
done;
if [ "$failed_count" -ne 0 ]; then
  exit 1;
fi;
