/**
 * @file lstm_gradient_limit.h
 * @brief The limit of a gradient's length, which both models ask for between the backward pass and the
 *   update.
 */

#ifndef LSTM_GRADIENT_LIMIT_H
#define LSTM_GRADIENT_LIMIT_H

#include <stddef.h>
#include "../include/lstm.h"

/**
 * Shorten a gradient that is longer than a limit to the limit's length. Its direction stays.
 *
 * A gradient that isn't finite stays as it is, and the update refuses it.
 *
 * @param struct lstm_cell_trainable_params *const *parts
 *   The gradient, one part for each cell. Its length is that of all parts together.
 * @param size_t part_count
 *   How many parts there are.
 * @param double limit
 *   The limit, or 0 for none.
 */
void lstm_internal_gradient_limit(struct lstm_cell_trainable_params *const *parts, size_t part_count, double limit);

#endif // LSTM_GRADIENT_LIMIT_H
