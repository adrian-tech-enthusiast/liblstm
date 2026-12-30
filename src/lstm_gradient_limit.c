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
 * @file lstm_gradient_limit.c
 * @brief The limit of a gradient's length: one unlucky sequence can't undo a training. A model has
 *   one gradient, and a pair has two, whose length is taken together.
 *
 * Every number is divided by the largest one before it is squared, so that no square overflows.
 */

#include <math.h>
#include "lstm_cell_parameters.h"
#include "lstm_gradient_limit.h"

/**
 * Give one list of numbers of the gradient of several cells.
 *
 * @param struct lstm_cell *const *cells
 *   The cells.
 * @param size_t index
 *   Which list, counted from 0 through all cells.
 *
 * @return struct lstm_number_list
 *   The list.
 */
static struct lstm_number_list get_list(struct lstm_cell *const *cells, size_t index) {
  const struct lstm_cell *cell = cells[index / LSTM_LIST_COUNT];
  return lstm_internal_parameters_list(cell->gradients, (int)(index % LSTM_LIST_COUNT));
}

/**
 * Find how far the number that is the furthest from zero is away from it.
 *
 * @param struct lstm_cell *const *cells
 *   The cells, with their gradients.
 * @param size_t list_count
 *   How many lists of numbers they have together.
 *
 * @return double
 *   The largest size of a number.
 */
static double find_largest_size(struct lstm_cell *const *cells, size_t list_count) {
  double largest = 0.0;
  for (size_t index = 0; index < list_count; index++) {
    struct lstm_number_list list = get_list(cells, index);
    for (size_t i = 0; i < list.count; i++) {
      double size = fabs(list.values[i]);
      largest = fmax(largest, size);
    }
  }
  return largest;
}

/**
 * Compute the length of a gradient, in units of its largest number.
 *
 * @param struct lstm_cell *const *cells
 *   The cells, with their gradients.
 * @param size_t list_count
 *   How many lists of numbers they have together.
 * @param double largest
 *   The largest size of a number, not 0.
 *
 * @return double
 *   The length.
 */
static double compute_relative_length(struct lstm_cell *const *cells, size_t list_count, double largest) {
  double square_sum = 0.0;
  for (size_t index = 0; index < list_count; index++) {
    struct lstm_number_list list = get_list(cells, index);
    for (size_t i = 0; i < list.count; i++) {
      double share = list.values[i] / largest;
      square_sum += share * share;
    }
  }
  return sqrt(square_sum);
}

/** {@inheritdoc} */
void lstm_internal_gradient_limit(struct lstm_cell *const *cells, size_t cell_count, double limit) {
  if (limit == 0.0) {
    return;
  }
  size_t list_count = cell_count * LSTM_LIST_COUNT;
  double largest = find_largest_size(cells, list_count);
  if (largest == 0.0) {
    return;
  }
  double length = compute_relative_length(cells, list_count, largest);
  int is_too_long = (largest * length > limit);
  if (is_too_long == 0) {
    return;
  }
  for (size_t index = 0; index < list_count; index++) {
    struct lstm_number_list list = get_list(cells, index);
    for (size_t i = 0; i < list.count; i++) {
      double share = list.values[i] / largest;
      list.values[i] = share * (limit / length);
    }
  }
}
