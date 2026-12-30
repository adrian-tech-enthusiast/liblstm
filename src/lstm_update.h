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
 * @file lstm_update.h
 * @brief The end of every training: from the loss and the gradients of the cells that learn
 *   together to their new weights.
 */

#ifndef LSTM_UPDATE_H
#define LSTM_UPDATE_H

#include <stddef.h>
#include "../include/lstm.h"

/**
 * What a training has computed, and the cells that it changes.
 */
struct lstm_update {

  /**
   * The cells, each with its gradient: one for a model, and two for a pair.
   *
   * @var struct lstm_cell *const *cells.
   */
  struct lstm_cell *const *cells;

  /**
   * How many cells there are.
   *
   * @var size_t cell_count.
   */
  size_t cell_count;

  /**
   * The longest gradient of all cells together, or 0 for no limit.
   *
   * @var double gradient_limit.
   */
  double gradient_limit;

  /**
   * The mean loss of the sequences, before the update.
   *
   * @var double loss.
   */
  double loss;
};

/**
 * Take one step of gradient descent with all cells, or with none.
 *
 * Each training goes through its sequences itself, because a pair runs two cells for each of them:
 * one loop for all would need a function pointer, and be longer than the two that it replaces.
 *
 * @param const struct lstm_update *update
 *   The cells, with what the training has computed. Their gradients are shortened to the limit.
 * @param double *loss_out
 *   Where the loss is written, on success only, or NULL.
 *
 * @return int
 *   0 on success; otherwise 1, when the loss, the gradient or a new weight isn't finite, or when a
 *   learning rate isn't allowed, and the reason is logged. Every weight is then as it was.
 */
int lstm_internal_update_run(const struct lstm_update *update, double *loss_out);

#endif // LSTM_UPDATE_H
