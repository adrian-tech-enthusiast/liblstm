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
 * @brief The program that writes a model, a cell and a pair as text, for the comparison with
 *   tests/expected/print.txt.
 */

#include <stdio.h>
#include <stdlib.h>
#include "../include/lstm_cell.h"
#include "../include/lstm_model.h"
#include "../include/lstm_pair.h"

/**
 * Give 0, 1/4, 1/2 and 3/4, and then begin again: a generator.
 *
 * @param void *context
 *   How many numbers it gave, a size_t.
 *
 * @return double
 *   The next number.
 */
static double give_quarters(void *context) {
  size_t *given_count = context;
  double value = (double)(*given_count % 4) / 4.0;
  *given_count += 1;
  return value;
}

/**
 * Write a small model, a small cell and a small pair. tests/expected/print.txt has what they must
 * write.
 *
 * A gate of the model has 5 columns and 1 row, and the output 1 column and 5 rows. So r =
 * sqrt(6 / 6) is 1 for each of them, and the generator makes the weights -1, -0.5, 0 and 0.5.
 *
 * @return int
 *   EXIT_SUCCESS when all three were written, otherwise EXIT_FAILURE.
 */
int main(void) {
  size_t given_count = 0;
  const struct lstm_model_options options = {.input_size = 4, .states_size = 1, .output_size = 5, .output = LSTM_OUTPUT_CLASS, .learning_rate = 0.125};
  const struct lstm_cell_shape shape = {.input_size = 4, .states_size = 1};
  const struct lstm_pair_options pair_options = {.input_size = 1, .states_size = 2, .class_count = 2, .learning_rates = {.encoder = 1e-15, .decoder = 0.25}, .gradient_limit = 1.0};
  struct lstm_model *model = NULL;
  struct lstm_cell *cell = NULL;
  struct lstm_pair *pair = NULL;
  enum lstm_status status = lstm_model_create(&options, give_quarters, &given_count, &model);
  enum lstm_status cell_status = lstm_cell_create(&shape, give_quarters, &given_count, &cell);
  enum lstm_status pair_status = lstm_pair_create(&pair_options, give_quarters, &given_count, &pair);
  if (status == LSTM_OK && cell_status == LSTM_OK && pair_status == LSTM_OK) {
    status = lstm_model_write_text(model, stdout);
    cell_status = lstm_cell_write_text(cell, stdout);
    pair_status = lstm_pair_write_text(pair, stdout);
  }
  lstm_model_destroy(&model);
  lstm_cell_destroy(&cell);
  lstm_pair_destroy(&pair);
  return (status == LSTM_OK && cell_status == LSTM_OK && pair_status == LSTM_OK) ? EXIT_SUCCESS : EXIT_FAILURE;
}
