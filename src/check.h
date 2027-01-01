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
 * @file check.h
 * @brief Questions about the matrices, the vectors and the examples of a program.
 */

#ifndef CHECK_H
#define CHECK_H

#include <stdbool.h>
#include <stddef.h>
#include <matrixmath.h>
#include "../include/lstm_cell.h"
#include "../include/lstm_status_codes.h"

/**
 * Tell whether a matrix has its values and a size.
 *
 * @param const struct matrix *matrix
 *   The matrix, or NULL.
 * @param size_t row_count
 *   How many rows it has to have.
 * @param size_t column_count
 *   How many columns it has to have.
 *
 * @return bool
 *   True when it has all of them.
 */
bool lstm_internal_has_shape(const struct matrix *matrix, size_t row_count, size_t column_count);

/**
 * Tell whether two states have their values and a size.
 *
 * @param const struct lstm_states *states
 *   The states. Each of the two pointers may be NULL.
 * @param size_t states_size
 *   How many numbers each has to have.
 *
 * @return bool
 *   True when both have them.
 */
bool lstm_internal_has_size(const struct lstm_states *states, size_t states_size);

/**
 * Tell whether all numbers of a matrix are finite.
 *
 * @param const struct matrix *matrix
 *   The matrix, which has its values.
 *
 * @return bool
 *   True when they are.
 */
bool lstm_internal_is_finite(const struct matrix *matrix);

/**
 * Tell whether all numbers of two states are finite.
 *
 * @param const struct lstm_states *states
 *   The states, which have their values.
 *
 * @return bool
 *   True when they are.
 */
bool lstm_internal_has_finite_states(const struct lstm_states *states);

/**
 * Check a sequence that goes into a cell.
 *
 * @param const struct matrix *input
 *   The sequence, or NULL.
 * @param size_t input_size
 *   How many numbers each step has to have.
 *
 * @return enum lstm_status
 *   LSTM_OK, LSTM_BAD_ARGUMENT, or LSTM_NOT_FINITE.
 */
enum lstm_status lstm_internal_check_input(const struct matrix *input, size_t input_size);

#endif // CHECK_H
