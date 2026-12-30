/*
  +----------------------------------------------------------------------+
  | Copyright 2024-2026 Adrián Morelos                                   |
  +----------------------------------------------------------------------+
  | This source file is subject to the Apache License 2.0 that is        |
  | bundled with this package in the file LICENSE, and is available      |
  | through the World Wide Web at                                        |
  | <https://www.apache.org/licenses/LICENSE-2.0>.                       |
  |                                                                      |
  | SPDX-License-Identifier: Apache-2.0                                  |
  +----------------------------------------------------------------------+
  | Author: Adrián Morelos <https://github.com/adrian-tech-enthusiast>   |
  +----------------------------------------------------------------------+
*/

/**
 * @file main.c
 * @brief The program of the tests: runs every group, counts its memory, and gives it a folder of
 *   its own.
 */

#include <stdlib.h>
#include <allocator_counter.h>
#include <test.h>
#include "allocation_unit_tests.h"
#include "lstm_cell_unit_tests.h"
#include "lstm_gradient_unit_tests.h"
#include "lstm_learning_unit_tests.h"
#include "lstm_model_file_unit_tests.h"
#include "lstm_model_unit_tests.h"
#include "lstm_output_unit_tests.h"
#include "lstm_pair_file_unit_tests.h"
#include "lstm_pair_unit_tests.h"

/**
 * Run every group of tests.
 *
 * @return int
 *   EXIT_SUCCESS when all of them passed, and no file was left; otherwise EXIT_FAILURE.
 */
int main(void) {
  struct allocator_counter *counter = allocator_counter_of_program();
  if (allocator_counter_install(counter) != 0) {
    (void)unit_test_report("the counter", 0, "it stands before malloc()"); // The program ends with a failure anyway.
    return EXIT_FAILURE;
  }

  // The folder is new in each run, so that two runs at the same time don't write the same files.
  if (unit_test_enter_folder("build") != 0) {
    return EXIT_FAILURE;
  }
  const struct unit_test_group groups[] = {
    {"the cell", run_lstm_cell_unit_tests},
    {"the kinds of output", run_lstm_output_unit_tests},
    {"the gradients", run_lstm_gradient_unit_tests},
    {"the model", run_lstm_model_unit_tests},
    {"the file of a model", run_lstm_model_file_unit_tests},
    {"the encoder-decoder", run_lstm_pair_unit_tests},
    {"the file of an encoder-decoder", run_lstm_pair_file_unit_tests},
    {"missing memory", run_allocation_unit_tests},
    {"learning", run_lstm_learning_unit_tests},
  };
  size_t group_count = sizeof(groups) / sizeof(groups[0]);
  int status = unit_test_run_groups(groups, group_count, allocator_counter_blocks_of_context, counter);
  if (unit_test_leave_folder() != 0) {
    return EXIT_FAILURE;
  }
  return status;
}
