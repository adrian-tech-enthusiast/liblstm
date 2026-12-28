/**
 * @file lstm_gradient_limit.c
 * @brief The limit of a gradient's length: one unlucky sequence can't undo a training. A model has one
 *   gradient, and a pair has two, whose length is taken together.
 *
 * Every number is divided by the largest one before it is squared, so that no square overflows.
 */

#include <math.h>
#include "lstm_cell_parameters.h"
#include "lstm_gradient_limit.h"

/**
 * Give one list of numbers of a gradient that has several parts.
 *
 * @param struct lstm_cell_trainable_params *const *parts
 *   The parts.
 * @param size_t index
 *   Which list, counted from 0 through all parts.
 *
 * @return struct lstm_number_list
 *   The list.
 */
static struct lstm_number_list get_list(struct lstm_cell_trainable_params *const *parts, size_t index) {
  const struct lstm_cell_trainable_params *part = parts[index / LSTM_LIST_COUNT];
  return lstm_internal_parameters_list(part, (int)(index % LSTM_LIST_COUNT));
}

/**
 * Find how far the number that is the furthest from zero is away from it.
 *
 * @param struct lstm_cell_trainable_params *const *parts
 *   The parts of the gradient.
 * @param size_t list_count
 *   How many lists of numbers they have together.
 *
 * @return double
 *   The largest size of a number. A NaN is left out.
 */
static double find_largest_size(struct lstm_cell_trainable_params *const *parts, size_t list_count) {
  double largest = 0.0;
  for (size_t index = 0; index < list_count; index++) {
    struct lstm_number_list list = get_list(parts, index);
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
 * @param struct lstm_cell_trainable_params *const *parts
 *   The parts of the gradient.
 * @param size_t list_count
 *   How many lists of numbers they have together.
 * @param double largest
 *   The largest size of a number, not 0.
 *
 * @return double
 *   The length. It is NaN when the gradient isn't finite.
 */
static double compute_relative_length(struct lstm_cell_trainable_params *const *parts, size_t list_count, double largest) {
  double square_sum = 0.0;
  for (size_t index = 0; index < list_count; index++) {
    struct lstm_number_list list = get_list(parts, index);
    for (size_t i = 0; i < list.count; i++) {
      double share = list.values[i] / largest;
      square_sum += share * share;
    }
  }
  return sqrt(square_sum);
}

/** {@inheritdoc} */
void lstm_internal_gradient_limit(struct lstm_cell_trainable_params *const *parts, size_t part_count, double limit) {
  if (limit == 0.0) {
    return;
  }
  size_t list_count = part_count * LSTM_LIST_COUNT;
  double largest = find_largest_size(parts, list_count);
  if (largest == 0.0) {
    return;
  }

  // The length is NaN for a gradient that isn't finite, and then it isn't above the limit either.
  double length = compute_relative_length(parts, list_count, largest);
  int is_too_long = (largest * length > limit);
  if (is_too_long == 0) {
    return;
  }
  for (size_t index = 0; index < list_count; index++) {
    struct lstm_number_list list = get_list(parts, index);
    for (size_t i = 0; i < list.count; i++) {
      double share = list.values[i] / largest;
      list.values[i] = share * (limit / length);
    }
  }
}
