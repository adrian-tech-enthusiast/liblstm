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
 * @file lstm_cell_backward.h
 * @brief The backward pass in two halves, the comparison with the expected outputs and the way
 *   back: for the one sequence of a cell, and for the models, which add up the gradients of several
 *   sequences.
 */

#ifndef LSTM_CELL_BACKWARD_H
#define LSTM_CELL_BACKWARD_H

#include "../include/lstm.h"

/**
 * Check the expected outputs of a sequence, and log the reason when they are refused.
 *
 * @param const struct lstm_cell *cell
 *   The cell.
 * @param struct vector *const *outputs
 *   The expected output of each step, NULL where there is none.
 * @param int step_count
 *   How many steps there are.
 *
 * @return int
 *   0 when the cell can learn from them; otherwise 1.
 */
int lstm_internal_cell_check_outputs(const struct lstm_cell *cell, struct vector *const *outputs, int step_count);

/**
 * Compare each step of the last sequence with its expected output, and keep the errors for the way
 * back.
 *
 * @param struct lstm_cell *cell
 *   The cell.
 * @param struct vector *const *outputs
 *   The expected output of each step, NULL where there is none. They are checked.
 *
 * @return double
 *   The loss, the mean over the steps that have an expected output.
 */
double lstm_internal_cell_compare_steps(struct lstm_cell *cell, struct vector *const *outputs);

/**
 * Compute the gradient of the last sequence's loss.
 *
 * @param struct lstm_cell *cell
 *   The cell, after lstm_internal_cell_compare_steps(). Its gradients are written.
 */
void lstm_internal_cell_compute_gradient(struct lstm_cell *cell);

/**
 * Compare a step's output with the expected one, and keep the error for the way back.
 *
 * @param struct lstm_cell *cell
 *   The cell, after the step's forward pass.
 * @param int index
 *   The step, counted from 0.
 * @param const double *expected
 *   The expected output: output_size numbers that lstm_internal_output_is_allowed() allows. NULL
 *   when no answer is expected.
 *
 * @return double
 *   The step's loss, or 0 when no answer is expected.
 */
double lstm_internal_cell_compare_step(struct lstm_cell *cell, int index, const double *expected);

/**
 * Go back through the last sequence, and add the gradient of its loss to the cell's gradients.
 *
 * @param struct lstm_cell *cell
 *   The cell, whose step_count is set, after lstm_internal_cell_compare_step() for each step.
 * @param double scale
 *   What the loss is multiplied with. For the mean over the steps, it is 1 divided by the number of
 *   answers.
 */
void lstm_internal_cell_add_gradients(struct lstm_cell *cell, double scale);

/**
 * Go back through a sequence that went on in another cell, and add the gradient of that one's loss
 * to the cell's gradients.
 *
 * @param struct lstm_cell *cell
 *   The cell, whose step_count is set. Its own outputs have no part in the loss.
 * @param const struct lstm_cell *next
 *   The cell that started from this one's last states, with as many states, after
 *   lstm_internal_cell_add_gradients().
 */
void lstm_internal_cell_add_gradients_before(struct lstm_cell *cell, const struct lstm_cell *next);

#endif // LSTM_CELL_BACKWARD_H
