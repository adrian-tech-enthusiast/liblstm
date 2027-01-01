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
 * @file check.c
 * @brief Questions about the matrices, the vectors and the examples of a program.
 */

#include <stdbool.h>
#include <num.h>
#include "check.h"

/** {@inheritdoc} */
bool lstm_internal_has_shape(const struct matrix *matrix, size_t row_count, size_t column_count) {
  return matrix_has_values(matrix) && matrix->row_count == row_count && matrix->column_count == column_count;
}

/** {@inheritdoc} */
bool lstm_internal_has_size(const struct lstm_states *states, size_t states_size) {
  if (!vector_has_values(states->hidden_state) || !vector_has_values(states->cell_state)) {
    return false;
  }
  return states->hidden_state->count == states_size && states->cell_state->count == states_size;
}

/** {@inheritdoc} */
bool lstm_internal_is_finite(const struct matrix *matrix) {
  size_t value_count = matrix_count_values(matrix);
  return num_are_finite(matrix->items, value_count);
}

/** {@inheritdoc} */
bool lstm_internal_has_finite_states(const struct lstm_states *states) {
  return num_are_finite(states->hidden_state->items, states->hidden_state->count) && num_are_finite(states->cell_state->items, states->cell_state->count);
}

/** {@inheritdoc} */
enum lstm_status lstm_internal_check_input(const struct matrix *input, size_t input_size) {
  if (!matrix_has_values(input) || input->column_count != input_size) {
    return LSTM_BAD_ARGUMENT;
  }
  return lstm_internal_is_finite(input) ? LSTM_OK : LSTM_NOT_FINITE;
}
