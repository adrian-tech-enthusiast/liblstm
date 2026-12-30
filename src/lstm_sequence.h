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
 * @file lstm_sequence.h
 * @brief A matrix as a sequence, with a row for each step: what both models check, run and write.
 */

#ifndef LSTM_SEQUENCE_H
#define LSTM_SEQUENCE_H

#include <stddef.h>
#include "../include/lstm.h"

/**
 * The sequences of one update.
 */
struct lstm_batch {

  /**
   * The input of each sequence.
   *
   * @var struct matrix *const *inputs.
   */
  struct matrix *const *inputs;

  /**
   * The expected output of each sequence.
   *
   * @var struct matrix *const *expected.
   */
  struct matrix *const *expected;

  /**
   * How many sequences there are.
   *
   * @var size_t count.
   */
  size_t count;
};

/**
 * Check that a training has sequences at all, and log the reason when it is refused.
 *
 * @param const struct lstm_batch *batch
 *   The sequences.
 *
 * @return int
 *   0 when there is at least one; otherwise 1.
 */
int lstm_internal_batch_check_lists(const struct lstm_batch *batch);

/**
 * Find how many rows the longest of some matrices has.
 *
 * @param struct matrix *const *matrices
 *   The matrices.
 * @param size_t count
 *   How many there are.
 *
 * @return int
 *   The number of rows.
 */
int lstm_internal_sequence_find_most_rows(struct matrix *const *matrices, size_t count);

/**
 * Give one row of a matrix.
 *
 * @param const struct matrix *matrix
 *   The matrix.
 * @param int row
 *   The row, counted from 0.
 *
 * @return const double*
 *   Its first number.
 */
const double* lstm_internal_sequence_row(const struct matrix *matrix, int row);

/**
 * Write one row of a matrix.
 *
 * @param struct matrix *matrix
 *   The matrix.
 * @param int row
 *   The row, counted from 0.
 * @param const struct vector *values
 *   The numbers, one for each column.
 */
void lstm_internal_sequence_write_row(struct matrix *matrix, int row, const struct vector *values);

/**
 * Check the input of a sequence, and log the reason when it is refused.
 *
 * @param const struct lstm_cell *cell
 *   The cell that reads it.
 * @param const struct matrix *input
 *   The input.
 *
 * @return int
 *   0 when the sequence can run; otherwise 1.
 */
int lstm_internal_sequence_check_input(const struct lstm_cell *cell, const struct matrix *input);

/**
 * Check the expected output of a sequence, and log the reason when it is refused.
 *
 * @param const struct lstm_cell *cell
 *   The cell that gives the output.
 * @param const struct matrix *expected
 *   The expected output.
 * @param int most_rows
 *   How many rows it may have.
 *
 * @return int
 *   0 when the cell can learn from it; otherwise 1.
 */
int lstm_internal_sequence_check_expected(const struct lstm_cell *cell, const struct matrix *expected, int most_rows);

/**
 * Run a sequence that is checked through a cell, which has room for it.
 *
 * @param struct lstm_cell *cell
 *   The cell.
 * @param const struct matrix *input
 *   The input.
 *
 * @return int
 *   0 on success; otherwise 1, when an output isn't a finite number.
 */
int lstm_internal_sequence_run(struct lstm_cell *cell, const struct matrix *input);

#endif // LSTM_SEQUENCE_H
