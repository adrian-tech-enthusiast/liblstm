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
 * @file lstm_update.c
 * @brief The end of every training: it refuses a loss or a gradient that isn't finite, limits the
 *   gradient, and changes the weights of all cells or of none.
 */

#include <math.h>
#include "lstm_cell_parameters.h"
#include "lstm_cell_update.h"
#include "lstm_gradient_limit.h"
#include "lstm_log.h"
#include "lstm_update.h"

/**
 * Check what a training has computed, and log the reason when no update can come of it.
 *
 * @param const struct lstm_update *update
 *   The loss, and the cells with their gradients.
 *
 * @return int
 *   0 when all of it is finite; otherwise 1.
 */
static int check_results(const struct lstm_update *update) {
  if (!isfinite(update->loss)) {
    return lstm_internal_refuse("The loss of a training isn't a finite number.");
  }
  for (size_t i = 0; i < update->cell_count; i++) {
    if (!lstm_internal_parameters_are_finite(update->cells[i]->gradients)) {
      return lstm_internal_refuse(LSTM_GRADIENT_REASON);
    }
  }
  return 0;
}

/**
 * Check the new weights of every cell, and log the reason when one is refused.
 *
 * @param const struct lstm_update *update
 *   The cells, with their gradients.
 *
 * @return int
 *   0 when all cells can change; otherwise 1.
 */
static int check_cells(const struct lstm_update *update) {
  for (size_t i = 0; i < update->cell_count; i++) {
    const struct lstm_cell *cell = update->cells[i];
    if (lstm_internal_cell_check_update(cell, cell->gradients) != 0) {
      return 1;
    }
  }
  return 0;
}

/** {@inheritdoc} */
int lstm_internal_update_run(const struct lstm_update *update, double *loss_out) {
  if (check_results(update) != 0) {
    return 1;
  }
  lstm_internal_gradient_limit(update->cells, update->cell_count, update->gradient_limit);

  // All cells are looked at before the first one changes.
  if (check_cells(update) != 0) {
    return 1;
  }
  for (size_t i = 0; i < update->cell_count; i++) {
    struct lstm_cell *cell = update->cells[i];
    lstm_internal_cell_subtract_gradients(cell, cell->gradients);
  }
  if (loss_out != NULL) {
    *loss_out = update->loss;
  }
  return 0;
}
