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
 * @file print_main.c
 * @brief The program that prints a cell and a result, for the comparison with
 *   tests/expected/print.txt.
 */

#include <stdlib.h>
#include "../include/lstm.h"

/**
 * Give 0, 1/4, 1/2 and 3/4, and then begin again: a generator.
 *
 * @param void *state
 *   How many numbers it gave, an int.
 *
 * @return double
 *   The next number.
 */
static double give_quarters(void *state) {
  int *given_count = state;
  double value = (*given_count % 4) / 4.0;
  *given_count += 1;
  return value;
}

/**
 * Print a small cell and a training result. tests/expected/print.txt has what they must print.
 *
 * A gate has 5 columns and 1 row, and the output 1 column and 5 rows. So r = sqrt(6 / 6) is 1 for
 * each of them, and the generator makes the weights -1, -0.5, 0 and 0.5.
 *
 * @return int
 *   EXIT_SUCCESS when the cell was created; otherwise EXIT_FAILURE.
 */
int main(void) {
  int given_count = 0;
  const struct lstm_cell_options options = {.input_size = 4, .states_size = 1, .output_size = 5, .output = LSTM_OUTPUT_CLASS, .learning_rate = 0.125};
  struct lstm_cell *cell = lstm_cell_create(&options, give_quarters, &given_count);
  if (cell == NULL) {
    return EXIT_FAILURE;
  }
  lstm_cell_print(cell);
  lstm_cell_destroy(cell);
  const struct lstm_cell_training_result result = {.loss = 0.5, .perplexity = 1.625, .accuracy = 0.75};
  lstm_cell_training_result_print(&result);

  // Nothing to print.
  lstm_cell_print(NULL);
  lstm_cell_training_result_print(NULL);
  return EXIT_SUCCESS;
}
