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
 * @brief The entry point of the unit tests: it runs every group and fails when a test fails.
 */

#include <allocator_counter_groups.h>
#include <test.h>
#include "allocation_unit_tests.h"
#include "cell_unit_tests.h"
#include "classes_unit_tests.h"
#include "first_weights_unit_tests.h"
#include "gradient_unit_tests.h"
#include "impossible_counts_unit_tests.h"
#include "learning_unit_tests.h"
#include "model_file_unit_tests.h"
#include "model_unit_tests.h"
#include "output_unit_tests.h"
#include "pair_file_unit_tests.h"
#include "pair_unit_tests.h"
#include "status_unit_tests.h"
#include "text_unit_tests.h"

/**
 * Run every group. A group that leaves a block of memory or an open file fails.
 *
 * @return int
 *   EXIT_SUCCESS when every check passed, otherwise EXIT_FAILURE.
 */
int main(void) {
  static const struct unit_test_group groups[] = {
    {"the first weights", run_first_weights_unit_tests, NULL},
    {"a cell", run_cell_unit_tests, NULL},
    {"the gradients", run_gradient_unit_tests, NULL},
    {"the output and the loss", run_output_unit_tests, NULL},
    {"a model", run_model_unit_tests, NULL},
    {"learning", run_learning_unit_tests, NULL},
    {"an encoder with a decoder", run_pair_unit_tests, NULL},
    {"classes as a matrix", run_classes_unit_tests, NULL},
    {"counts that no array can have", run_impossible_counts_unit_tests, NULL},
    {"texts of models", run_text_unit_tests, NULL},
    {"the sentences of the statuses", run_status_unit_tests, NULL},
    {"missing memory", run_allocation_unit_tests, NULL},
    {"the file of a model", run_model_file_unit_tests, "build"},
    {"the file of a pair", run_pair_file_unit_tests, "build"},
  };
  return allocator_counter_run_groups(groups, sizeof(groups) / sizeof(groups[0]));
}
