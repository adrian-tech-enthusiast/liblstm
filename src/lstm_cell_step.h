/**
 * @file lstm_cell_step.h
 * @brief The memory of one step of a sequence. A cell makes its steps here, and frees them.
 */
#ifndef LSTM_CELL_STEP_H
#define LSTM_CELL_STEP_H

#include "../include/lstm.h"

/**
 * Create a step of a cell's sizes, all of its numbers zero.
 *
 * @param const struct lstm_cell *cell
 *   The cell, whose sizes are set.
 *
 * @return struct lstm_cell_timestamp*
 *   The step, which lstm_internal_cell_step_destroy() frees; otherwise NULL, when the memory is
 *   missing.
 */
struct lstm_cell_timestamp *lstm_internal_cell_step_create(const struct lstm_cell *cell);

/**
 * Free a step, also when only a part of it was created.
 *
 * @param struct lstm_cell_timestamp *step
 *   The step.
 */
void lstm_internal_cell_step_destroy(struct lstm_cell_timestamp *step);

#endif // LSTM_CELL_STEP_H
