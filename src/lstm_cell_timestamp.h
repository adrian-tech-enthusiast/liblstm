#ifndef LSTM_CELL_TIMESTAMP_H
#define LSTM_CELL_TIMESTAMP_H

#include "../include/lstm.h"

/**
 * Create one step with all its vectors, which hold zeros.
 *
 * @param const struct lstm_cell *cell
 *   The cell, whose sizes are set.
 *
 * @return struct lstm_cell_timestamp*
 *   The step, which lstm_cell_timestamp_destroy() frees; otherwise NULL, when the memory is missing.
 */
struct lstm_cell_timestamp *lstm_cell_timestamp_create(const struct lstm_cell *cell);

/**
 * Free a step, also when only a part of it was created.
 *
 * @param struct lstm_cell_timestamp *timestamp
 *   The step.
 */
void lstm_cell_timestamp_destroy(struct lstm_cell_timestamp *timestamp);

#endif // LSTM_CELL_TIMESTAMP_H
