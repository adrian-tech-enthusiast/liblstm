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
 * @file lstm_cell_step.h
 * @brief The memory of one step of a sequence. A cell makes its steps here, and frees them.
 */

#ifndef LSTM_CELL_STEP_H
#define LSTM_CELL_STEP_H

#include "../include/lstm.h"

/**
 * Create a step of a cell's sizes, all of its numbers zero.
 *
 * @param const struct lstm_cell *cell
 *   The cell, whose sizes are set.
 *
 * @return struct lstm_cell_step*
 *   The step, which lstm_internal_cell_step_destroy() frees; otherwise NULL, when the memory is
 *   missing.
 */
struct lstm_cell_step* lstm_internal_cell_step_create(const struct lstm_cell *cell);

/**
 * Free a step, also when only a part of it was created.
 *
 * @param struct lstm_cell_step *step
 *   The step.
 */
void lstm_internal_cell_step_destroy(struct lstm_cell_step *step);

#endif // LSTM_CELL_STEP_H
