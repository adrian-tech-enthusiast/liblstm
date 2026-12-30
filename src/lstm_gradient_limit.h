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
 * @file lstm_gradient_limit.h
 * @brief The limit of a gradient's length, which stands between the backward pass and the change of
 *   the weights.
 */

#ifndef LSTM_GRADIENT_LIMIT_H
#define LSTM_GRADIENT_LIMIT_H

#include <stddef.h>
#include "../include/lstm.h"

/**
 * Shorten a gradient that is longer than a limit to the limit's length. Its direction stays.
 *
 * @param struct lstm_cell *const *cells
 *   The cells, whose gradients are finite. The length is that of all of them together.
 * @param size_t cell_count
 *   How many cells there are.
 * @param double limit
 *   The limit, or 0 for none.
 */
void lstm_internal_gradient_limit(struct lstm_cell *const *cells, size_t cell_count, double limit);

#endif // LSTM_GRADIENT_LIMIT_H
