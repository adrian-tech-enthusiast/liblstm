/**
 * @file lstm_gradient_limit.h
 * @brief The limit of a gradient's length, which stands between the backward pass and the change of the
 *   weights.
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
