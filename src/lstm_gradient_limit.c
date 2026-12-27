#include <math.h>
#include "lstm_cell_parameters.h"
#include "lstm_gradient_limit.h"

/**
 * Give one block of a gradient that has several parts.
 *
 * @param struct lstm_cell_trainable_params *const *parts
 *   The parts.
 * @param size_t index
 *   Which block, counted from 0 through all parts.
 *
 * @return struct lstm_number_list
 *   The block.
 */
static struct lstm_number_list get_block(struct lstm_cell_trainable_params *const *parts, size_t index) {
  const struct lstm_cell_trainable_params *part = parts[index / LSTM_LIST_COUNT];
  return lstm_internal_parameters_list(part, (int)(index % LSTM_LIST_COUNT));
}

/** {@inheritdoc} */
void lstm_internal_gradient_limit(struct lstm_cell_trainable_params *const *parts, size_t part_count, double limit) {
  if (limit == 0.0) {
    return;
  }

  // Every number is divided by the largest one first, so that no square overflows.
  size_t block_count = part_count * LSTM_LIST_COUNT;
  double largest = 0.0;
  for (size_t index = 0; index < block_count; index++) {
    struct lstm_number_list block = get_block(parts, index);
    for (size_t i = 0; i < block.count; i++) {
      double size = fabs(block.values[i]);
      largest = fmax(largest, size);
    }
  }
  if (largest == 0.0) {
    return;
  }

  // The length, in units of the largest number.
  double square_sum = 0.0;
  for (size_t index = 0; index < block_count; index++) {
    struct lstm_number_list block = get_block(parts, index);
    for (size_t i = 0; i < block.count; i++) {
      double part = block.values[i] / largest;
      square_sum += part * part;
    }
  }
  double length = sqrt(square_sum);
  if (!(largest * length > limit)) {
    return;
  }
  for (size_t index = 0; index < block_count; index++) {
    struct lstm_number_list block = get_block(parts, index);
    for (size_t i = 0; i < block.count; i++) {
      double part = block.values[i] / largest;
      block.values[i] = part * (limit / length);
    }
  }
}
