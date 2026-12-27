/**
 * @file lstm_cell_update.h
 * @brief What a pair asks before it updates two cells, so that both change or none.
 */
#ifndef LSTM_CELL_UPDATE_H
#define LSTM_CELL_UPDATE_H

#include "../include/lstm.h"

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
int lstm_internal_cell_is_update_finite(const struct lstm_cell *cell, const struct lstm_cell_trainable_params *gradients);

#endif // LSTM_CELL_UPDATE_H
