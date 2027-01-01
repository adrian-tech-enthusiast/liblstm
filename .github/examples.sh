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
# @brief Compiles examples/add_text.c with the library, and runs it with two seeds at the same time.
#
# The example fails when fewer than 950 of its 1,000 sums are right, or when it takes longer than
# a minute.
# Run .github/build.sh first: it builds the library, and gets the libraries of .github/deps.txt.
#
# @usage
#   .github/examples.sh

EXAMPLE_SECONDS=60;   # The time that one run may take.
SEEDS=(1 2);          # One run for each.

# Find the library, and the libraries it needs.
script_path=$(readlink -f "$0");
github_path=$(dirname "$script_path");
PROJECT_PATH=$(dirname "$github_path");
pins_path="$PROJECT_PATH/build/deps/unit-tests";
output_path="$PROJECT_PATH/build/examples";
if [ ! -f "$PROJECT_PATH/bin/liblstm.so" ] || [ ! -d "$pins_path/lib" ]; then
  echo "Error: the library is not built. Run .github/build.sh first." >&2;
  exit 1;
fi;
mkdir -p "$output_path" || exit 1;

# Compile it with the libraries that its first comment names.
"${CC:-gcc}" -std=c11 -O2 -Wall -Wextra -Werror \
  -I"$PROJECT_PATH/include" -I"$pins_path/include" \
  -o "$output_path/add_text" "$PROJECT_PATH/examples/add_text.c" \
  -L"$PROJECT_PATH/bin" -L"$pins_path/lib" \
  -llstm -ldense -lparameter -lmatrixmath_serializer -ljson -lfile -lstr -lmatrixmath -lprng -lallocator -lm;
if [ $? -ne 0 ]; then
  echo "Error: examples/add_text.c did not compile." >&2;
  exit 1;
fi;

# Run it with each seed, and wait for all of them.
export LD_LIBRARY_PATH="$PROJECT_PATH/bin:$pins_path/lib";
process_ids=();
for seed in "${SEEDS[@]}"; do
  timeout "$EXAMPLE_SECONDS" "$output_path/add_text" "$seed" > "$output_path/seed_$seed.txt" &
  process_ids+=("$!");
done;
failed_count=0;
for index in "${!SEEDS[@]}"; do
  seed=${SEEDS[$index]};
  wait "${process_ids[$index]}";
  status=$?;
  echo "Seed $seed:";
  cat "$output_path/seed_$seed.txt";
  if [ "$status" -eq 124 ]; then
    echo "Error: the example with seed $seed took longer than $EXAMPLE_SECONDS seconds." >&2;
    failed_count=$((failed_count + 1));
  elif [ "$status" -ne 0 ]; then
    echo "Error: the example with seed $seed ended with $status." >&2;
    failed_count=$((failed_count + 1));
  fi;
done;
if [ "$failed_count" -ne 0 ]; then
  exit 1;
fi;
