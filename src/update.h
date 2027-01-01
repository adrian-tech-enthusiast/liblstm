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
 * @file update.h
 * @brief The end of every simple training: the limit of the gradient, and one step against it.
 */

#ifndef UPDATE_H
#define UPDATE_H

#include <stdbool.h>
#include <stddef.h>
#include <parameter.h>
#include "../include/lstm_status_codes.h"

/**
 * Tell whether a step gives only finite weights.
 *
 * @param double learning_rate
 *   How far the step follows the gradient.
 * @param const struct parameter_block *blocks
 *   The weights and the biases, each with its gradient.
 * @param size_t block_count
 *   How many blocks there are.
 *
 * @return bool
 *   True when it does.
 */
bool lstm_internal_update_is_finite(double learning_rate, const struct parameter_block *blocks, size_t block_count);

/**
 * Move each weight and each bias against its gradient.
 *
 * @param double learning_rate
 *   How far the step follows the gradient.
 * @param const struct parameter_block *blocks
 *   The weights and the biases, which are written, each with its gradient.
 * @param size_t block_count
 *   How many blocks there are.
 */
void lstm_internal_update_run(double learning_rate, const struct parameter_block *blocks, size_t block_count);

/**
 * Look at the loss and the gradient of a training, and make the gradient shorter when it is above
 * its limit.
 *
 * @param double loss
 *   The loss.
 * @param double gradient_limit
 *   The largest length of the gradient over all blocks, above 0.
 * @param const struct parameter_block *blocks
 *   The blocks, whose gradient can change.
 * @param size_t block_count
 *   How many blocks there are.
 *
 * @return enum lstm_status
 *   LSTM_OK, or LSTM_RESULT_NOT_FINITE.
 */
enum lstm_status lstm_internal_update_prepare(double loss, double gradient_limit, const struct parameter_block *blocks, size_t block_count);

#endif // UPDATE_H
