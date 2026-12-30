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
 * @file lstm_cell.h
 * @brief What the models ask of a cell's life beyond the public header: the rules for its options,
 *   a cell without weights, and room for a sequence.
 */

#ifndef LSTM_CELL_H
#define LSTM_CELL_H

#include "../include/lstm.h"

/**
 * Tell whether a cell isn't there. One that is only set to zero is missing too.
 *
 * @param const struct lstm_cell *cell
 *   The cell, or NULL.
 *
 * @return int
 *   1 when it is missing; otherwise 0.
 */
int lstm_internal_cell_is_missing(const struct lstm_cell *cell);

/**
 * Check the options of a new cell, and log the reason when they are refused.
 *
 * @param const struct lstm_cell_options *options
 *   The options, or NULL, which is refused.
 *
 * @return int
 *   0 when a cell can have them; otherwise 1.
 */
int lstm_internal_cell_check_options(const struct lstm_cell_options *options);

/**
 * Create a cell whose weights and biases are zero, for a caller that sets them all.
 *
 * @param const struct lstm_cell_options *options
 *   What it is like, or NULL, which is refused.
 *
 * @return struct lstm_cell*
 *   The cell, which lstm_cell_destroy() frees; otherwise NULL, as lstm_cell_create().
 */
struct lstm_cell* lstm_internal_cell_create_zeros(const struct lstm_cell_options *options);

/**
 * Make room for a sequence: create the steps that are missing.
 *
 * @param struct lstm_cell *cell
 *   The cell.
 * @param int step_count
 *   How many steps the sequence has.
 *
 * @return int
 *   0 on success; otherwise 1, when the memory is missing. The cell keeps the steps that it has.
 */
int lstm_internal_cell_reserve_steps(struct lstm_cell *cell, int step_count);

#endif // LSTM_CELL_H
