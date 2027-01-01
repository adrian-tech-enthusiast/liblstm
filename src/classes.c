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
 * @file classes.c
 * @brief Classes as a matrix with a 1 in each row, and back to the likeliest class of each row.
 */

#include "../include/lstm_classes.h"
#include "check.h"
#include "output.h"

/** {@inheritdoc} */
enum lstm_status lstm_classes_to_matrix(size_t class_count, const size_t *classes, size_t step_count, struct matrix **matrix_out) {
  if (matrix_out == NULL) {
    return LSTM_BAD_ARGUMENT;
  }
  *matrix_out = NULL;
  if (class_count == 0 || classes == NULL || step_count == 0) {
    return LSTM_BAD_ARGUMENT;
  }
  for (size_t step = 0; step < step_count; step++) {
    if (classes[step] >= class_count) {
      return LSTM_BAD_ARGUMENT;
    }
  }
  struct matrix *matrix = matrix_create(step_count, class_count);
  if (matrix == NULL) {
    return LSTM_NO_MEMORY;
  }
  for (size_t step = 0; step < step_count; step++) {
    matrix_get_row(matrix, step)[classes[step]] = 1.0;
  }
  *matrix_out = matrix;
  return LSTM_OK;
}

/** {@inheritdoc} */
enum lstm_status lstm_matrix_to_classes(const struct matrix *matrix, size_t *classes_out, size_t step_count) {
  if (!matrix_has_values(matrix) || classes_out == NULL || step_count != matrix->row_count) {
    return LSTM_BAD_ARGUMENT;
  }
  if (!lstm_internal_is_finite(matrix)) {
    return LSTM_NOT_FINITE;
  }
  for (size_t step = 0; step < step_count; step++) {
    const double *row = matrix_view_row(matrix, step);
    classes_out[step] = lstm_internal_output_find_class(row, matrix->column_count);
  }
  return LSTM_OK;
}
