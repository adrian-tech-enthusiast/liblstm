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
 * @file lstm_cell_forward.h
 * @brief The forward pass: a whole sequence for lstm_cell_train(), and a single step for the
 *   models, whose sequences stand in matrices.
 */

#ifndef LSTM_CELL_FORWARD_H
#define LSTM_CELL_FORWARD_H

#include "../include/lstm.h"

/**
 * Check what a sequence is run with, and log the reason when it is refused.
 *
 * @param const struct lstm_cell *cell
 *   The cell.
 * @param struct vector *const *inputs
 *   The input of each step.
 * @param int step_count
 *   How many steps there are.
 *
 * @return int
 *   0 when the sequence can run; otherwise 1.
 */
int lstm_internal_cell_check_inputs(const struct lstm_cell *cell, struct vector *const *inputs, int step_count);

/**
 * Run a sequence whose inputs are checked.
 *
 * @param struct lstm_cell *cell
 *   The cell.
 * @param struct vector *const *inputs
 *   The input of each step.
 * @param int step_count
 *   How many steps there are.
 *
 * @return int
 *   0 on success; otherwise 1, and the cell holds no sequence.
 */
int lstm_internal_cell_run(struct lstm_cell *cell, struct vector *const *inputs, int step_count);

/**
 * Copy the input of one step into the cell.
 *
 * @param struct lstm_cell *cell
 *   The cell, with room for the step.
 * @param int index
 *   The step, counted from 0.
 * @param const double *input
 *   The step's input: input_size finite numbers.
 */
void lstm_internal_cell_take_input(struct lstm_cell *cell, int index, const double *input);

/**
 * Run one step, after the one before it.
 *
 * @param struct lstm_cell *cell
 *   The cell, which has taken the step's input.
 * @param int index
 *   The step, counted from 0. The first one starts from its own states before the step, which are
 *   finite, and each later one from what the step before it gave.
 *
 * @return int
 *   0 on success; otherwise 1, when the output isn't a finite number, and the reason is logged.
 */
int lstm_internal_cell_run_step(struct lstm_cell *cell, int index);

/**
 * Run all steps of a sequence. When all of them work, the cell holds it.
 *
 * @param struct lstm_cell *cell
 *   The cell, which has taken the input of each step.
 * @param int step_count
 *   How many steps there are.
 *
 * @return int
 *   0 on success; otherwise 1, and the cell's step_count stays as it was.
 */
int lstm_internal_cell_run_steps(struct lstm_cell *cell, int step_count);

#endif // LSTM_CELL_FORWARD_H
