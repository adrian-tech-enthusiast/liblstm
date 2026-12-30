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
 * @file lstm_cell_update.h
 * @brief The two halves of an update: the check and the change. A training checks each of its cells
 *   before the first one changes.
 */

#ifndef LSTM_CELL_UPDATE_H
#define LSTM_CELL_UPDATE_H

#include "../include/lstm.h"

/**
 * Check an update before any weight changes, and log the reason when it is refused.
 *
 * @param const struct lstm_cell *cell
 *   The cell.
 * @param const struct lstm_cell_trainable_params *gradients
 *   The gradient, from a cell of the same sizes.
 *
 * @return int
 *   0 when the learning rate is allowed and every new weight is finite; otherwise 1.
 */
int lstm_internal_cell_check_update(const struct lstm_cell *cell, const struct lstm_cell_trainable_params *gradients);

/**
 * Subtract the gradient times the learning rate from every weight and bias. The cell holds no
 * sequence then.
 *
 * @param struct lstm_cell *cell
 *   The cell.
 * @param const struct lstm_cell_trainable_params *gradients
 *   The gradient, which lstm_internal_cell_check_update() allows.
 */
void lstm_internal_cell_subtract_gradients(struct lstm_cell *cell, const struct lstm_cell_trainable_params *gradients);

#endif // LSTM_CELL_UPDATE_H
