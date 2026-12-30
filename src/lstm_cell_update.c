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
 * @file lstm_cell_update.c
 * @brief The update, one step of gradient descent: every weight and bias of a cell moves against
 *   its gradient, or none does.
 */

#include <math.h>
#include <num.h>
#include "lstm_cell.h"
#include "lstm_cell_parameters.h"
#include "lstm_cell_update.h"
#include "lstm_log.h"

/**
 * Tell whether two groups of parameters belong to cells of the same sizes. A bias has as many
 * numbers as its weights have rows, so the counts also tell the columns.
 *
 * @param const struct lstm_cell_trainable_params *first
 *   The first group.
 * @param const struct lstm_cell_trainable_params *second
 *   The second one.
 *
 * @return int
 *   1 when each weight of the one has its partner in the other; otherwise 0.
 */
static int have_same_sizes(const struct lstm_cell_trainable_params *first, const struct lstm_cell_trainable_params *second) {
  for (int index = 0; index < LSTM_LIST_COUNT; index++) {
    struct lstm_number_list first_list = lstm_internal_parameters_list(first, index);
    struct lstm_number_list second_list = lstm_internal_parameters_list(second, index);
    if (first_list.count != second_list.count) {
      return 0;
    }
  }
  return 1;
}

/**
 * Tell whether an update would give finite weights only.
 *
 * @param const struct lstm_cell *cell
 *   The cell.
 * @param const struct lstm_cell_trainable_params *gradients
 *   The gradient, from a cell of the same sizes.
 *
 * @return int
 *   1 when it would; otherwise 0.
 */
static int is_update_finite(const struct lstm_cell *cell, const struct lstm_cell_trainable_params *gradients) {
  for (int index = 0; index < LSTM_LIST_COUNT; index++) {
    struct lstm_number_list weights = lstm_internal_parameters_list(cell->params, index);
    struct lstm_number_list gradient = lstm_internal_parameters_list(gradients, index);
    for (size_t i = 0; i < weights.count; i++) {
      double change = cell->learning_rate * gradient.values[i];
      if (!isfinite(weights.values[i] - change)) {
        return 0;
      }
    }
  }
  return 1;
}

/** {@inheritdoc} */
int lstm_internal_cell_check_update(const struct lstm_cell *cell, const struct lstm_cell_trainable_params *gradients) {
  if (!num_is_finite_non_negative(cell->learning_rate)) {
    return lstm_internal_refuse(LSTM_LEARNING_RATE_REASON);
  }
  if (!is_update_finite(cell, gradients)) {
    return lstm_internal_refuse("An update would make a weight that isn't a finite number. The learning rate may be too high.");
  }
  return 0;
}

/** {@inheritdoc} */
void lstm_internal_cell_subtract_gradients(struct lstm_cell *cell, const struct lstm_cell_trainable_params *gradients) {
  for (int index = 0; index < LSTM_LIST_COUNT; index++) {
    struct lstm_number_list weights = lstm_internal_parameters_list(cell->params, index);
    struct lstm_number_list gradient = lstm_internal_parameters_list(gradients, index);
    num_add_multiple(-cell->learning_rate, gradient.values, weights.values, weights.count);
  }

  // The steps belong to the weights before, and the backward pass would mix the two.
  cell->step_count = 0;
}

/** {@inheritdoc} */
int lstm_cell_update_trainable_params(struct lstm_cell *cell, const struct lstm_cell_trainable_params *gradients) {
  if (lstm_internal_cell_is_missing(cell) || !lstm_internal_parameters_are_complete(gradients)) {
    return lstm_internal_refuse("An update needs a cell and a gradient.");
  }
  if (!have_same_sizes(cell->params, gradients)) {
    return lstm_internal_refuse("The gradient comes from a cell of other sizes.");
  }

  // All new weights are looked at first, so that a refusal leaves no weight changed.
  if (lstm_internal_cell_check_update(cell, gradients) != 0) {
    return 1;
  }
  lstm_internal_cell_subtract_gradients(cell, gradients);
  return 0;
}
