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
 * @file update.c
 * @brief The end of every simple training: it refuses a loss or a gradient that isn't finite,
 *   limits the gradient, and moves every weight against it.
 */

#include <stdbool.h>
#include <num.h>
#include "update.h"

/** {@inheritdoc} */
bool lstm_internal_update_is_finite(double learning_rate, const struct parameter_block *blocks, size_t block_count) {
  for (size_t i = 0; i < block_count; i++) {
    for (size_t j = 0; j < blocks[i].count; j++) {
      double change = learning_rate * blocks[i].gradient[j];
      if (!num_is_finite(blocks[i].values[j] - change)) {
        return false;
      }
    }
  }
  return true;
}

/** {@inheritdoc} */
void lstm_internal_update_run(double learning_rate, const struct parameter_block *blocks, size_t block_count) {
  for (size_t i = 0; i < block_count; i++) {
    num_add_multiple(-learning_rate, blocks[i].gradient, blocks[i].values, blocks[i].count);
  }
}

/** {@inheritdoc} */
enum lstm_status lstm_internal_update_prepare(double loss, double gradient_limit, const struct parameter_block *blocks, size_t block_count) {
  if (!num_is_finite(loss)) {
    return LSTM_RESULT_NOT_FINITE;
  }
  enum parameter_status status = parameter_limit_gradient(blocks, block_count, gradient_limit, NULL);
  return (status == PARAMETER_OK) ? LSTM_OK : LSTM_RESULT_NOT_FINITE;
}
