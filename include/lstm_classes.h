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
 * @file lstm_classes.h
 * @brief Classes as a matrix, and back. A model or a pair reads and gives classes as rows with a
 *   number for each class, and a program has them as numbers from 0 on.
 */

#ifndef LSTM_CLASSES_H
#define LSTM_CLASSES_H

#include <stddef.h>
#include <matrixmath.h>
#include "lstm_status_codes.h"

/**
 * Turn classes into a matrix: a row for each step, with a 1 in the column of its class and zeros in
 * the others. It can be the input or the expected output of a struct lstm_example.
 *
 * @param size_t class_count
 *   How many classes there are, at least 1. It is the number of columns.
 * @param const size_t *classes
 *   The class of each step, each below class_count.
 * @param size_t step_count
 *   How many steps the array has, at least 1.
 * @param struct matrix **matrix_out
 *   Receives the matrix, which matrix_destroy() frees, or NULL after a refusal.
 *
 * @return enum lstm_status
 *   LSTM_OK, LSTM_BAD_ARGUMENT, also for a class that isn't below class_count, LSTM_TOO_LARGE for
 *   more steps or classes than an array can have, or LSTM_NO_MEMORY.
 */
enum lstm_status lstm_classes_to_matrix(size_t class_count, const size_t *classes, size_t step_count, struct matrix **matrix_out);

/**
 * Find the likeliest class of each step in what lstm_model_predict() or lstm_pair_predict() gave.
 *
 * Of equal numbers the first one counts. Two classes that are equally likely on paper can differ in
 * their last bit, and then the larger one counts.
 *
 * @param const struct matrix *matrix
 *   The matrix, with a row for each step and a finite number for each class.
 * @param size_t *classes_out
 *   Receives the class of each step. After a refusal it is as it was.
 * @param size_t step_count
 *   How many steps the array has room for: as many as the matrix has rows.
 *
 * @return enum lstm_status
 *   LSTM_OK, LSTM_BAD_ARGUMENT, also for another number of steps than the matrix has, or
 *   LSTM_NOT_FINITE.
 */
enum lstm_status lstm_matrix_to_classes(const struct matrix *matrix, size_t *classes_out, size_t step_count);

#endif // LSTM_CLASSES_H
