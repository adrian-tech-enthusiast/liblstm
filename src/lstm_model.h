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
 * @file lstm_model.h
 * @brief What a model holds, and what the pair and the files ask of it.
 */

#ifndef LSTM_MODEL_H
#define LSTM_MODEL_H

#include "../include/lstm.h"

/**
 * A model: the cell that does the work, and what the cell doesn't know.
 */
struct lstm_model {

  /**
   * The cell, with the model's weights. Its gradients hold the sum over the sequences of one
   * update.
   *
   * @var struct lstm_cell *cell.
   */
  struct lstm_cell *cell;

  /**
   * The longest gradient of one update, or 0 for no limit.
   *
   * @var double gradient_limit.
   */
  double gradient_limit;
};

/**
 * Check the options of a new model, and log the reason when they are refused.
 *
 * @param const struct lstm_model_options *options
 *   The options, or NULL, which is refused.
 *
 * @return int
 *   0 when a model can have them; otherwise 1.
 */
int lstm_internal_model_check_options(const struct lstm_model_options *options);

/**
 * Create a model whose weights and biases are zero, for a caller that sets them all.
 *
 * @param const struct lstm_model_options *options
 *   What it is like.
 *
 * @return struct lstm_model*
 *   The model, which lstm_model_destroy() frees; otherwise NULL, as lstm_model_create().
 */
struct lstm_model* lstm_internal_model_create_zeros(const struct lstm_model_options *options);

#endif // LSTM_MODEL_H
