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
 * @file lstm_sequence.c
 * @brief A matrix as a sequence, with a row for each step. The model and the encoder-decoder check
 *   their sequences here, and run them through a cell.
 */

#include <num.h>
#include "lstm_cell_forward.h"
#include "lstm_log.h"
#include "lstm_output.h"
#include "lstm_sequence.h"

/** {@inheritdoc} */
int lstm_internal_batch_check_lists(const struct lstm_batch *batch) {
  if (batch->inputs == NULL || batch->expected == NULL || batch->count == 0) {
    return lstm_internal_refuse("A training needs at least one sequence, with its input and its expected output.");
  }
  return 0;
}

/** {@inheritdoc} */
int lstm_internal_sequence_find_most_rows(struct matrix *const *matrices, size_t count) {
  int most_rows = 0;
  for (size_t i = 0; i < count; i++) {
    if (matrices[i]->rows > most_rows) {
      most_rows = matrices[i]->rows;
    }
  }
  return most_rows;
}

/** {@inheritdoc} */
const double* lstm_internal_sequence_row(const struct matrix *matrix, int row) {
  return &matrix->items[(size_t)row * (size_t)matrix->columns];
}

/** {@inheritdoc} */
void lstm_internal_sequence_write_row(struct matrix *matrix, int row, const struct vector *values) {
  double *place = &matrix->items[(size_t)row * (size_t)matrix->columns];
  num_copy(values->items, place, (size_t)matrix->columns);
}

/** {@inheritdoc} */
int lstm_internal_sequence_check_input(const struct lstm_cell *cell, const struct matrix *input) {
  if (!matrix_has_values(input) || input->columns != cell->input_size) {
    return lstm_internal_refuse("A sequence needs a matrix with input_size columns, a row for each step, and its array of numbers.");
  }
  for (int row = 0; row < input->rows; row++) {
    const double *numbers = lstm_internal_sequence_row(input, row);
    if (!num_are_finite(numbers, (size_t)cell->input_size)) {
      return lstm_internal_refuse("An input of a sequence isn't a finite number.");
    }
  }
  return 0;
}

/** {@inheritdoc} */
int lstm_internal_sequence_check_expected(const struct lstm_cell *cell, const struct matrix *expected, int most_rows) {
  if (expected == NULL || expected->columns != cell->output_size) {
    return lstm_internal_refuse("A sequence needs a matrix of expected outputs with output_size columns.");
  }
  if (expected->rows < 1 || expected->rows > most_rows) {
    return lstm_internal_refuse("A sequence needs from one expected output to as many as it has steps.");
  }
  if (!matrix_has_values(expected)) {
    return lstm_internal_refuse("An expected output of a sequence has no array of numbers.");
  }
  for (int row = 0; row < expected->rows; row++) {
    const double *answer = lstm_internal_sequence_row(expected, row);
    if (!lstm_internal_output_is_allowed(cell->output_kind, answer, cell->output_size)) {
      return lstm_internal_refuse("An expected output of a sequence isn't finite, or isn't a probability where the model gives one.");
    }
  }
  return 0;
}

/** {@inheritdoc} */
int lstm_internal_sequence_run(struct lstm_cell *cell, const struct matrix *input) {
  for (int step = 0; step < input->rows; step++) {
    const double *numbers = lstm_internal_sequence_row(input, step);
    lstm_internal_cell_take_input(cell, step, numbers);
  }
  return lstm_internal_cell_run_steps(cell, input->rows);
}
